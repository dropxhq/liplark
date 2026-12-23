> **已取消的实验方向（2026-12-22 15:10）**：用户明确音频部分仍用 Qwen3-ASR。本文件仅保留原生 CNVSRC 音频架构预检记录，不执行此训练方案。实际计划见 [CNVSRC→Qwen3-ASR 对齐](cnvsrc-av-alignment-plan.md)。

# E-CNV-AV：CNVSRC 内部音视频语义对齐（2026-12-22）

## 核心假设与权重核验

相较于将视觉特征强制映射到 Qwen-ASR 896 维声学隐态，同一 CNVSRC 架构、相同字符空间和时间分辨率更适合学习口型到语义；这是待验证假设，不是假定两个独立训练的 encoder 隐空间天然一致。

官方 [CNVSRC2025 VSR](https://github.com/liu12366262626/CNVSRC2025/tree/main/VSR) 配置有 audio backbone（Conv1D-ResNet）和 visual backbone（Conv3D-ResNet），均输出 768 维、12 层 Conformer。发布表仅列视觉预训练及VSR权重；没有核实到可直接用于中文识别的官方同源 audio checkpoint。不要将视觉 checkpoint 的随机初始化 audio frontend 当成训练好的教师。上游 [Auto-AVSR](https://github.com/mpc001/auto_avsr) 发布英语音频模型，不等于同源中文 checkpoint。

VTS 分支另有 mel-ASR guidance 训练代码，但官方 VTS README 列的是需要训练后生成的 ASR checkpoint，不能直接冒充 VSR audio backbone。

本机 preflight（已完成）：
- 视觉 checkpoint 850 个张量，确认 Conv3D 输入；迁移相同形状且非 frontend 的 730 个张量到 CNVSRC 原生 conv1d 路径（严格检查其余缺失仅 frontend）。
- 音频前端新初始化 3,848,576 参数、100 个状态张量；词表 4470；共用原视觉字表和初始化的 Conformer/CTC/attention。
- 16 kHz mono 2s 32000 个样本，经 conv1d audio encoder 得到 [1,50,768]，MPS 成功，有限值，无全模型 CPU fallback。25Hz 与原视觉帧率相同。
- 这只是架构/权重兼容性检查，不是有效中文 ASR 教师，更没有完成音视频对齐训练。

## 架构

训练阶段一（若找到可信同源中文 audio checkpoint 则改为加载、核验并冻结）：
audio 16kHz → Conv1D-ResNet (NEW) → CNVSRC 12×Conformer (从视觉迁移) → native CTC + attention → 中文文本。
先冻结 Conformer/解码器，仅训练 audio frontend；可在相同预设门槛未满足时逐步开放 audio 后2层及原生 CTC，保持 visual 原始 checkpoint 不变。
在训练集内部独立校验后，仅通过开发评估门槛才允许作为 teacher。

训练阶段二：
audio → frozen CNVSRC audio encoder → A [Ta,768] (stop gradient)
video → CNVSRC visual encoder (末2层可训练) → V [Tv,768] → native CTC + attention → 中文文本
A ↔ V : 按时间戳对齐；遮罩 padding、排除声画错误/无效帧，仅有效有声口型帧计算对齐。
两路均以实际 25Hz 时间轴为准；如数据存在起点/末尾差异，应核验 timestamps 后裁切公共范围，不能把整段任意插值当作精准帧标签。

最终推理仅 video → visual encoder → native CTC/attention；不需要 audio 或 Qwen，Qwen 候选重排独立评估。

## 损失与受控实验

C0：原生纯视觉、同初始 checkpoint，更新末2层，原生字符损失（CTC + attention；原配置 mtlalpha/mtlbeta；核查原 forward 权重和 reverse decoder，保持一致）。
C1：C0 + 0.1 × 有效帧余弦距离（先对特征归一化，冻结 teacher）；不要求逐点匹配所有声学信息。
C2：C0 + 0.1 × 配对 InfoNCE（同片段同时间窗口为正，其他说话内容/片段为负，排除同音假负例），在 C1 之后独立对照。
C3：C0 + 语义后验 KL（相同字符词表的 CTC posterior，teacher 停梯度；检查 CTC blank 主导，采用非 blank 区域/置信度过滤）。作为候选，不与 C1/C2 同时叠加做首轮比较。

保持每组相同 1024 正样本、64静止样本、1088更新、同种子/优化器/LR/解冻层、同原生解码方法和 beam，确保唯一变量为对齐项。静止样本只计算无输出监督（CTC blank/EOS按原生decoder适配），不参与音频对齐。若使用音频教师不同的训练集，报告并控制训练数据的额外监督，不与原Qwen结果混淆。

## 执行顺序与门槛

1. 音频教师先验：短小训练（256、1024步），冻结主干，显式测独立33/66 CER；初步教师门槛 CER ≤20%，并优于纯视觉而且打乱音频显著恶化（不是通用性能保证）。若不满足，先优化或找中文音频权重，禁止假设随机/低质量教师有效。若需从头扩大教师训练，先评估资源。
2. 合格音频 teacher 后，对配对训练样本计算并缓存 A 特征（避免双塔共驻训练），核对16kHz/25fps、clip ID、帧数、遮罩；仅训练集参与学习。
3. C0/C1 同批 1024+64、同初始化做小规模受控对照；C2/C3 只有资源与第一轮结果支持才做。对比 matched/shuffled 视音频特征相似度以及纯视频 CER，不能仅靠 cosine 决定成功。
4. 评估旧33、新66、两组11段时序破坏、64静止误输出和整句准确率。新66同 native CTC/attention 相对 C0 降≥5pp、旧33不恶化、静止不退化才扩到2k/4k/10k。既有67.86%是原native CTC头微调联合解码的参考，并非本实验 C0；旧开发集已重复使用，最终另留盲测。
5. 记录推理延迟、峰值资源、每步损失、训练/数据许可。真正静音短句需要另外验证。
6. 家里 M3 Pro 36GB，MPS，AC、无热告警、可用内存≥25%、swap=0、可用磁盘>20GiB，单任务、低优先级、每批最多256更新/20分钟、可恢复检查点；CTC如需CPU内核显式保留梯度，不将全模型回退CPU；不改原权重/应用，不上传数据。

## 可复现入口

```sh
PYTORCH_ENABLE_MPS_FALLBACK=0 OMP_NUM_THREADS=2 .venv/bin/python -m training.experiments.cnvsrc_av_preflight --dataset ~/workspace/datasets/Chinese-LiPS
```

当前状态：架构和权重 preflight 通过；待训练/验证同源中文 audio teacher，再执行对齐消融，尚无新的 CER。

# E-CNV-QASR：CNVSRC 视觉与 Qwen3-ASR 音频特征对齐

2026-12-22 15:10 用户明确：音频部分仍使用 Qwen3-ASR，视觉部分使用 CNVSRC。此前规划的 CNVSRC 原生音频教师路线撤销，不需要单独训练 CNVSRC audio frontend。此前架构预检仅作为历史记录。

## 目标与区别

现有 10k 声学对齐实验冻结 CNVSRC，只训练时序桥；cosine 从0.434提高至0.486，但新66 CER恶化到121.96%。此次要验证的是**直接更新 CNVSRC 视觉编码器**，让它通过时序桥学习 Qwen3-ASR 音频特征，而不仅仅训练桥接层。保留 Qwen 原生音频路径与文本解码器，不重训音频。

## 架构

```text
训练时：
Audio (16 kHz) → Qwen3-ASR-0.6B Audio Encoder [Ta,896] ──┐
                          冻结 / stop-gradient           │
                                                        ↓
Video (25 fps) → CNVSRC2025 Visual Encoder [Tv,768] → Temporal Bridge [Ta,896]
                       ↑部分解冻                         │ 特征对齐（同一时序）
                       └──── CTC head (4470字符词表) │
                                                        ↓
                           Qwen3-ASR 原生 projector [Ta,1024]
                                                        ↓
                           Qwen3-ASR 冻结 decoder → 文本
```

原始 Qwen3-ASR 音频塔 18层、896维；CNVSRC视觉塔12层、768维；视频25Hz，音频塔按100 mel帧一块，步幅8，每个满块13个特征槽。时序桥调整帧数与维度，按配对时长、实际音频特征长度与时间边界近似对齐。不能把两个不同维度的原生特征直接做逐元素 MSE。桥用现有 AlignBridge（768→512→896，局部时序注意力），保持 Qwen ASR 原生896→1024 projector 的权重、特殊 audio token 及 decoder 不变。
推理时仅 video→CNVSRC→bridge→Qwen projector→decoder；无音频。原始 audio→Qwen 路径独立，输出必须与已验证基线33/33一致。

CTC辅助项直接接在原生CNVSRC输出768维、未进行下采样之前，使用已有4470字符词表的冻结CTC head，只在有效正样本上计算。它不代表 Qwen 内部增加了 CTC。

## 分阶段训练（15:17 用户确认，参考 Qwen3-Omni）

[Qwen3-Omni Technical Report §3](https://arxiv.org/html/2509.17765v1#S3) 的 Encoder Alignment Stage 在冻结 LLM 下，各模态先训练 adapter 再训练 encoder，避免同时训练导致感知能力下降。原文没有明确说明子阶段2 adapter 是否完全冻结；本文提出两种受控分支，不把我们的冻结策略冒充官方细节。Omni 正式后续 General Stage 是全参数训练，此项目不采用（需要保持已很强的音频识别能力）。

- **Stage 1（adapter-only）**：固定 Qwen3-ASR 音频塔、原生 projector、LM、CNVSRC 全部权重；现有最优2k声学桥 warm-start（原权重保留），只训练 3.286M 的 adapter，CE + 0.5×alignment。冻结的 native CTC 仅评估，不能提供 adapter 梯度。采用同一1024正+64静止共1088次更新。
- **Stage 2A（encoder-only，优先）**：加载同一 Stage 1 最终 checkpoint；固定 adapter、Qwen3-ASR全部，解冻 CNVSRC 后两层（约28.4M）。CE + 0.3 CTC + 0.5 alignment，验证视觉梯度直接优化，而非让 adapter 补偿。
- **Stage 2B（低LR联合对照）**：从完全相同 Stage 1 检查点重新开始，不是从 Stage 2A 接着训。CNVSRC末两层 LR 2e-5，adapter LR 1e-5；其它条件与2A完全相同，保留原生CTC head冻结。验证是否有必要继续调整 adapter。
- Stage 2C（可选）：如果 A/B 有可信改善，再固定相同参数和初始化去掉 alignment 做损失消融。暂不扩量。

Stage 1 的 alignment 沿用已有联合训练公式（normalized MSE + 0.5 cosine distance + 0.2 temporal NMSE + projector NMSE），0.5权重；Stages 2A/B 同样，正样本加0.3 CTC。静止样本只用 0.5×CE(EOS)，不参与声学 alignment/CTC。训练样本已有缓存Qwen 896维目标、真实同播音频和25fps ROI；桥按视频时长产生槽数量，再将目标按长度插值（仅近似帧对齐，已有配对最大时长差≤0.2s，并非精确音素时间轴）。

同数据、同训练顺序（1024正+64静止）、相同1088次更新每阶段；先 Stage1、再两个 Stage2 分支串行，不同时占用 GPU。Stage2A/B 参数组、冻结状态、实际梯度及权重变化均检查，原始 Qwen 不更新。纯视频开发旧33、新66、两组11段帧乱序、64静止、33独立原音频缓存回归，记录主CER、原生CTC greedy诊断、cosine、整句正确和耗时。验收以新66相对Stage1和历史最佳82.96%为准、旧33不退化、匹配比乱序好、静止无误输出、音频输出一致；结果不达门槛不盲目扩量。这些是反复使用的开发集，不是独立盲测。

资源：M3 Pro 36GB，MPS，AC、无热告警、可用内存≥25%、swap0、磁盘>20GiB，单进程低优先级、批次≤256步、有断点，不允许全模型CPU fallback；显式CPU CTC内核允许梯度。仅非商业本机数据，无相机、上传、部署或原始权重变更。

## 执行进度

15:18 Stage1 8步冒烟已验证：Adapter 3,285,888可训练参数，视觉0、Qwen全部冻结；4.13秒，最低可用内存59%，swap 0。正式三组串行运行中（每组1088次更新，先stage1再stage2a、stage2b）。数据实验目录 `~/workspace/datasets/Chinese-LiPS/qwen-asr-vision/omni-staged-20261222/`；`staged.py`、`run_staged.sh`、`manifest.json`。每个分支单独checkpoint与评估JSONL；不修改既有权重。

15:46 三组阶段全部训练/评估完毕：新66 CER Stage1 79.49% → Stage2A 冻结adapter 74.68%，Stage2B 联合84.38%。选择Stage2A，保持原权重不变；见 [完整评测](omni-staged-alignment-results.md)。

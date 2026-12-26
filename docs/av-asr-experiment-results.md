# Silence Speeker：Qwen-ASR 视频模态实验总结

2026-12-22，本机 Apple M3 Pro 36GB。**结论：本轮 S0–S3 与附加对照全部结束；所有 Qwen 视频模态方案均未满足 S4 扩量门槛，因此停止扩量。下一轮首选 CNVSRC2025 的原生视觉识别 + 拼音/文字候选重排，而非继续强行将视频隐状态接入 Qwen3-ASR 解码器。**

## 1. 目标与实测协议

目标：真正无音频时从口型输入普通话文本。音视频增强是辅助目标，不可以其干净音频成绩代替唇语成绩。

- Chinese-LiPS 音频(WAV 16kHz mono)、口部视频(25fps, 96×96 中心88×88)、中文文本按 ID 配对。数据为非商业研究许可；不上传音视频、衍生权重，不用于商业部署。
- S2/S3 三组对照均从同一个 S1 checkpoint 初始化，训练 1,024 个正样本（512 video-only / 307 同步加噪 AV / 205 同步干净 AV）及64个静止负样本，随机种子与样本顺序固定；训练说话人与验证说话人分离。
- 噪声为确定性合成白噪声，原始 WAV 0/5/10dB SNR，经冻结音频塔产生特征。此结果不代表真实街道噪声、无声说话或摄像头输入法。
- 两个固定开发集：旧33段（1,339字符）、新66段（2,682字符），同11位验证说话人，ID不重合。均未参与训练，但反复用于模型选择，不是独立最终测试集。旧33还用于同句音频及AV的比较。
- 指标 CER = (替换+删除+插入)/参考字符数，统一 NFKC 去标点和空白；允许超过100%。完整句匹配、静止误输出、帧打乱/错配均另行统计。
- 三组均冻结原生Qwen3-ASR 0.6B 音频塔、声学投影、语言模型及S1视觉条件LoRA；视频-only绝不经过原生音频分支。原生音频逐样本文字回归 33/33 一致。未进入生产默认路径。

## 2. 路线演变：纯视频识别 CER

| 模型/实验 | 旧33 | 新66 | 说明 |
|---|---:|---:|---|
| CNVSRC2023 | 100.5% | 未测 | 原型基线 |
| CNVSRC2025 原始 | 65.5% | 69.20% | 原生视觉识别；新66为本轮同数据直接基线 |
| CNVSRC2025 CTC头256步微调 | 64.90% | **67.86%** | 旧869/1339，新1820/2682；未动编码器 |
| Qwen2.5-VL 3B 4-bit LoRA24步 | 99.18% | 未测 | 静止3/3误输出；不可部署 |
| Qwen3-ASR 256组线性/时序桥 | 121.36% / 119.19% | 未测 | 冻结音频与视觉 |
| 声学对齐255组 | 138.16% | 未测 | 对齐cosine约0→0.434，仍严重插入 |
| 声学对齐10k组 | 102.54% | 121.96% | cosine0.486，纯视觉文字不随对齐改善 |
| 声学桥接联合255组 | 85.51% | 88.78% | CE + 对齐 + 静止EOS |
| 声学桥接联合2k组 | 85.44% | 82.96% | 此前最好的Qwen方案，仍不可用 |
| S1独立视频投影+视觉条件LoRA | 101.64% | 100.22% | 原生音频1.49%，静止0/14 |
| S2视觉投影及起止标记 | 103.06% | 100.86% | 无改善 |
| S3仅视觉编码器后2层 | 100.97% | **99.85%** | 三个新方案中最好，但远差于2k桥接与原生CNVSRC |
| S3视觉后2层+投影 | 111.73% | 105.22% | 无改善 |

本轮 S2/S3 开发集真实视频共99段，全部无整句完全正确、无96 token截断。CNVSRC原生及CTC微调的新66也均0/66完整句正确；它只是相对最好，不是可用输入法。

## 3. 三组对照：训练参数与资源

| 组 | 可训练参数 | 每组更新数 | 训练秒数（含加载/检查点） | 最低可用内存 | swap |
|---|---:|---:|---:|---:|---:|
| S2 projector | 3,353,600 | 1,088 | 261.78 | 55% | 0 |
| S3 encoder | 28,408,320 | 1,088 | 444.14 | 46% | 0 |
| S3 both | 31,761,920 | 1,088 | 448.81 | 48% | 0 |

三组实际采用 batch=1、每样本一次 optimizer 更新、AdamW foreach=false、gradient clip1；视觉投影LR1e-4、后两层LR2e-5。冻结其余参数且断言无梯度；视觉 encoder-only 与 both 从归档 MP4 重新前向而非缓存视觉特征。逐批 checkpoint/optimizer 保存，MPS 无自动CPU fallback。每个阶段资源守卫检查供电、温度、内存≥25%、无 swap、磁盘>20GiB；未触发停止阈值。训练期间仅单一模型进程。CNVSRC 同66基线使用 MPS encoder 与显式2线程 CPU beam search（沿用原基线配置，不是隐式回退）。

S2/S3 新66的缓存或已计算视觉特征到文字的推理中位数分别0.480、0.456、0.487秒；**不含视频采集/裁剪/视觉编码和输入法提交**，不是端到端延迟。

## 4. 音视频辅助与反事实控制

同一旧33段音频，SNR不同但各模型比较用相同波形。

| 输入 | 原生音频 | S2 AV | S3 encoder AV | S3 both AV |
|---|---:|---:|---:|---:|
| 干净 | 1.49% | 1.49% | 1.64% | 1.34% |
| 0dB | 7.99% | 8.44% | 7.92% | 8.59% |
| 5dB | 3.29% | 3.06% | 3.58% | 2.84% |
| 10dB | 2.54% | 2.17% | 2.24% | 2.24% |
| 0dB + 错配另一说话人视频 | 7.99% (音频独立) | 8.81% | 8.22% | 8.66% |

结论：5/10dB的改善幅度小，在0dB基本不改善甚至恶化；错配视频与正确视频结果相近，不能据此宣称真正学会唇语或有效融合。音频路径主导预测。样本仅33、未做多随机种子显著性检验。

| 控制 | S2 | S3 encoder | S3 both |
|---|---:|---:|---:|
| 静止原14+额外50（误输出） | 0/64 | 0/64 | 0/64 |
| 新集匹配11条，真视频 CER | 104.78% | 99.77% | 113.67% |
| 同11条帧随机打乱 CER | 100.68% | 99.54% | 97.72% |

共同静止训练确实降低了静止幻觉，**但动嘴不等于正确识别词**。帧打乱并没有稳定恶化，表明当前系统尚未建立可靠的视觉时序与文字对应关系。静止片段是合成重复帧，不能替代真实停顿、眨眼、无脸、遮挡等实测。

## 5. 失败诊断与下一轮选择

1. 已知：原生 CNVSRC 在同一新66上67.86%，三种直接Qwen融合99.85–105.22%，至少相差31.99pp。说明替换语言解码器/接口比保留原解码器更难。冻结音频塔不影响视频能否学习独立语义；干净/低噪音频极其准确，模型可以忽略视频。
2. 已知：单纯声学MSE对齐从255到10k改善 cosine，却恶化纯视频 CER。平均特征相似性不是可用的语言可辨识性目标。口型本身无法确定许多发音，强制匹配全部音频隐态还可能引入不可观测信息。
3. 推测但尚未证实：Chinese-LiPS 与 CNVSRC 的原生训练域、预处理、标签/段长或说话方式不一致，使预训练底座本身CER偏高；独立视觉 token 对共享 Qwen 解码器仍为分布外输入。需要通过真实逐帧音画样本、短句子集、视觉时序破坏与字符级输出定位原因。
4. 下一轮 P0：保留 CNVSRC2025 预训练视觉编码器及其原生 CTC/attention 解码器；先做同集数据预处理核验（ROI尺寸、25fps、声画延迟、转写边界、标点/数字/同音字）；按长度和头姿切分 CER，检查真实口型 vs 静态/打乱。先试字符CTC + 保留原attention decoder的多任务训练，逐步解冻末两层，小规模1k、2k逐级对照，使用已有CTC head为初始/基线而不是 Qwen S3 权重。
5. 下一轮 P1：使用原生解码器 N-best 候选与拼音/音素中间监督建立真正可辨认的口型序列；语言模型仅做中文上下文/候选重排，不自由复述视频；评估 top-k oracle CER、重排后CER、语言模型是否产生不在候选中的内容。对比有/无拼音辅助；注意口型不能单独区分同形音，拼音也不应被视为完备监督。
6. 下一轮 P2：只有纯视频 CER 显著降低、正确帧优于打乱、静止/无脸错误控制有效，再尝试 LLM 直接接入：对比视觉自监督或音素/CTC辅助与文本损失，或从已学会视觉识别的序列投影做跨模态；明确 modality dropout 且以纯视频绝对CER为优化和扩大门槛。不要继续扩充本轮失败的独立视频投影至30k。
7. 真机场景：用户主动提供的实际无声口型短句（例如10–30条）独立验证，严禁自动打开摄像头。将真实发声视频的无音频回放与真正静音开口分开，测试首字P50/P95、修订/提交延迟、实际FPS；日用目标CER≤10%未实现。待新方案有可信改进，再做规模训练和输入法集成。

S4 门槛：新66相对既有2k Qwen 82.96%至少改善5个百分点、旧33无明显退化、原生音频逐样本一致、静止正常、视觉有可靠贡献。最优 S3 encoder 新66为99.85%，未通过。**S4 2k/4k/10k 扩量因此停止；S5 尚无条件启动。** 这不是未完成当前计划，而是按预先设定的实验停止标准作出的决策。

## 6. 可复现材料（本机非商业研究）

- 数据实验目录：`~/workspace/datasets/Chinese-LiPS/qwen-asr-vision/mixed-20261222/`
- `manifest.json`；`mixed.py`；`controls.py`；`cnvsrc_fresh66.py`。
- `projector_final.pt`、`encoder_final.pt`、`both_final.pt` 和对应 `*_latest.pt`（优化器）；S1原权重未改。
- 各 `*_eval.jsonl`：399条主评估记录（含真实、打乱、静止及音频AV多个条件）；`*_controls.jsonl`各83条额外控制；`cnvsrc_fresh66.jsonl`。
- 训练、评估及资源日志全部保留。源代码和权重未上传、未更换默认推理。

## 7. 视觉 CTC 辅助消融（14:47完成）

见 [CTC 辅助损失实验](ctc-auxiliary-experiment.md)。相对 S3 both，CE+0.3CTC 同样1088步使新66主输出 CER 105.22%→100.00%，旧33 111.73%→101.34%；独立原生CTC greedy 新66 65.40%，新11正确/打乱口型 67.20%/97.72%，但 Qwen 主输出仍无可靠视觉依赖。音频回归33/33一致，主输出静止0/64误输出。当前结论仍是保留原生CTC/attention、优先修复视觉到文字通路，不扩大当前融合训练。

## 8. Omni 式分阶段声学对齐

[完整实验报告](omni-staged-alignment-results.md)。同1024+64样本：adapter-only 79.49% → 冻结adapter/解冻CNVSRC末2层74.68%；同起点低LR联合adapter反而84.38%。三组原音频33/33一致、静止0/64误输出；优先冻结Adapter的Stage2A，暂不自动扩量。仍不及原生联合beam67.86%，需独立保留集。

## 9. Stage2A 后续优化

[Stage2A 后续优化计划](2a-optimization-plan.md)：增加此前未用于该模型的1024配对正样本，冻结Adapter对照末2层、末4层和移除alignment损失；新锁定66开发片段评估泛化。[完整结果](2a-optimization-results.md)：原2A 73.23%、last2 73.87%、last4 74.69%、noalign 74.99%；静止0/64、音频33/33一致。四层CTC greedy有小幅收益而Qwen主输出退化，建议保留2A，先检验视觉候选约束解码及时间对齐，不盲目扩大。

## 10. 2A Adapter通道扩宽
[宽度消融报告](2a-width-results.md)：扩宽改善随机初始化控制，但未超历史2A。原视觉CTC预测231/231一致，音频逐样本一致、静止0/64；未进入第二阶段，先解决扩宽初始化与对齐。

## 11. Omni 式时序 Merger
[完整结果](2a-omni-merger-results.md)：统一LM-space对齐、2112步/组，新66原2A 68.55%、原Adapter续训75.45%、直接Merger104.65%、残差Merger128.17%；297段CTC预测逐条相同，音频33/33一致，静止0/64。C新增大量插入和截断，真实时序优势丢失。保留2A，三组均不进入下一阶段；优先原生视觉CTC/attention候选约束重排和独立开发集对齐诊断。

## 12. 原2A函数保持式1536维拓宽
[完整实验报告](2a-wide1536-results.md)：新66原2A 72.24%、匹配512续训79.67%、1536续训73.52%；总体363分别72.30%、74.72%、73.82%。1536比匹配续训减少插入错误，但仍未超过原2A；音频33/33一致、视觉CTC363/363一致、静止0/64，保留原2A，不进入下一阶段。

## 13. 2A Alignment Loss ablation
[Complete report](2a-alignment-weight-results.md): original/0/0.1/0.3/0.5 new66 CER 71.43/66.31/74.12/72.63/76.51%; all429 72.16/73.82/74.52/74.25/75.00%. No joint gate pass. Frozen CTC429/429 and audio33/33 identical, static0/64. Retain original 2A; recommend CTC N-best oracle diagnostic.


## 14. 从随机 Adapter 开始的 Alignment / CTC 消融
[完整结果](fresh-alignment-ctc-results.md)：7组02:00完成。第一阶段无对齐165段103.51% vs 有对齐108.65%；第二阶段固定β=.3全程无对齐107.24% vs 有对齐105.39%；CTC β=0/.1/.3/.5主输出101.95/105.44/105.39/105.84%，视觉CTC75.47/63.37/62.86/62.84%。保留历史2A并先做CTC N-best oracle。


## 15. CTC N-best oracle
[完整结果](ctc-oracle-results.md)：02:36两组完整583条/组。495真实视频原2A/a2c05 greedy 63.81/62.84%，beam top1 63.78/62.70%，oracle@20 61.54/60.55%，完全正确均0。先验证原生CTC+Attention候选覆盖，再决定视觉训练方向；暂不做Qwen候选重排。


## 16. Qwen3-VL 冻结视觉编码器
[完整结果](qwen3vl-ctc-probe-results.md)：两组3轮1632步、495真/88打乱/64静态，Qwen3-VL CER100%且495段全部空输出，CNVSRC随机probe74.86%/真视频495段非空。两组静态0/64，特征前向1.014s vs0.112s。确认Qwen CTC blank collapse；保留原模型，不接入Qwen-ASR或扩大训练。


## 17. 拼音辅助 CTC
[完整结果](pinyin-multitask-results.md)：5组全部完成；官方基线66.50%，λ0/.1/.3/.5 主CER62.84/62.93/63.10/62.99%，SER64.80/63.93/63.61/63.20%，新66λ.3=61.86%但旧429退化。保留原2A及纯汉字控制；先验证原生CTC+Attention，再扩大视觉文字监督。

- [纯汉字 CTC 扩大数据与原生 Attention 诊断结果](ctc-scale-attention-results.md)

- [统一 Qwen3-ASR 输出的视觉编码器与离散单元对比](encoder-qwen-asr-comparison-plan.md)

- [六组统一 Qwen3-ASR 视觉编码器与离散单元消融结果](encoder-qwen-asr-comparison-results.md)

- [原2A复用视觉增强与输出蒸馏计划](warm2a-logit-kd-plan.md)

- [CER<30% 持续研究目标：横向探索与纵向挖掘](research-goal-cer30.md)

- [下一轮 ViSpeR 后层微调与输出蒸馏（待当前轮完成）](visper-finetune-distill-plan.md)

- [原2A视觉增强与输出蒸馏实测：KD.3 CER 69.77%](warm2a-logit-kd-results.md)

- [ViSpeR原生647段诊断结果](visper-native-results.md)

- [零初始化门控时序Cross-Attention对照计划（ViSpeR之后）](gated-temporal-crossattention-plan.md)

- [ViSpeR后层微调结果：最佳99.84%，未超越69.77%](visper-finetune-distill-results.md)

- [门控时序对照：最佳69.52%，关闭残差后略优](gated-temporal-crossattention-results.md)

- [下一轮：等步数512 vs 2048说话人均衡训练](balanced-scale-2048-plan.md)

- [512 vs 2048 扩容对照：新最佳68.80%](balanced-scale-2048-results.md)
- [下一轮2048 vs 8192等步数扩容](balanced-scale-8192-plan.md)

- [2048扩容模型语义抽检：33段](semantic-audit-20261223.md)

- [2048 vs 8192 等步扩容实测：Control 67.07%，Expanded 68.23%](balanced-scale-8192-results.md)

- [CTC 拒答风险覆盖诊断：约10%覆盖时接受CER24.43%，语义仍不可靠](ctc-veto-risk-coverage-20261223.md)

- [同495真实音频原生Qwen CER1.28% vs 纯视频67.07%](native-audio-matched495-results.md)

- [消融24：最佳桥接基础上的视觉末层适配](late-vision-kd-plan.md)

- [消融24结果：末层适配67.44%，相对等步68.27%小幅收益，仍不及67.07%](late-vision-kd-results.md)

- [消融25：同说话人错配对比训练计划](same-speaker-contrast-plan.md)

- [消融25结果：同说话人错配监督67.77%，等步对照68.27%，未超越67.07%](same-speaker-contrast-results.md)

- [横向比较：CMLR中文原生模型固定开发集评估，先33段97.94%](cmlr-native-plan.md)

- [结论26：CMLR原生全量CER97.05%，未泛化至Chinese-LiPS](cmlr-native-results.md)

- [P0 同骨干视觉/Qwen错误归因](error-attribution-20261223.md)

- [P2 真实静默口型独立留出测试协议](silent-speech-holdout-protocol.md)

- [消融28：P1 匹配视觉CTC监督，末2层仅微弱收益，未超过67.07%](paired-visual-ctc-results.md)

- [消融29：CTC前缀评分辅助Qwen逐步解码计划](ctc-prefix-fusion-plan.md)


## 消融29 ✅ CTC Prefix Fusion：57.6584% 新研究最佳
同beam β0 65.3168%，β.1 59.6401%，β.3 57.6584%；历史Qwen 67.0705%，不新增训练，静态0/64。有效但乱序未EOS多、解码慢，下一轮先KV与终止校验。详见 [完整报告](ctc-prefix-fusion-results.md)。

## 消融30 ✅ KV缓存与活跃Beam批处理：精度不变，解码2.45倍提速
固定647段×3β共1941输出全部匹配29，β.3真实495段CER57.6584%，中位9.494→3.871s，P95 20.448→7.453s（历史对照）；同阶段15段冒烟总体2.45倍。静态0/64、真实EOS495/495、乱序未EOS82/88未改善；全程Swap0，未新增训练、未部署。详见 [全量验证](prefix-fusion-speed-eos-plan.md)。

- [实验32：独立视觉Projector消融最终验收（冻结 vs 训练）](projector-copy-and-soft-alignment-plan.md#2026-12-25-1630-最终验收实验32)

- [实验33：同32 checkpoint的fit/dev分层桥接诊断](projector-copy-and-soft-alignment-plan.md#实验33欠拟合诊断结果1637)

### 结论34：历史最佳上复制单独微调Projector无显著收益
| 方案 | 结构/训练数据 | Qwen融合CER | 贪心CER | 静态误发/真实未EOS |
|---|---|---:|---:|---:|
| A | 原增强CNVSRC+历史768→512→896 Adapter+冻结896→896→1024 Projector+Qwen0.6B，历史checkpoint | 57.6584% | 67.0705% | 0/64、0/495 |
| B | 同A，仅Projector副本，原2048真实+32静态重复4次，2176步 CE+.3KD | 57.6077% | 68.1602% | 0/64、2/495 |
同495真视频19730字+88乱序+64静态，全量验收。差0.0507pp（10字），未达2pp门槛，保留A；不晋级。详细见 historical-projector-ablation-plan.md。

### 结论35：按clip级视觉置信度动态选择CTC权重仅微小收益
| 方案 | 模型结构/数据 | 真495 CER | 静态误发/真实未EOS |
|---|---|---:|---:|
| A | 同历史模型，固定β.1 | 59.6401% | 0/64、0/495 |
| B | 同历史模型，固定β.3 | 57.6584% | 0/64、0/495 |
| C | 同历史模型，LOSO置信度选择β.1/.3，无新增训练 | 57.5418% | 0/64、0/495 |
仅0.1166pp改善，未达门槛。乱序未EOS82→72/88，仍不佳；复用历史候选，不是新推理或独立泛化证明。见 ctc-confidence-selector-plan.md。

### 结论36：近似音素/视素双辅助仅微小收益
| 方案 | 模型结构及数据 | 视觉字符CTC CER | 静态误发 |
|---|---|---:|---:|
| A | 31-A视觉末2层+字符CTC，Chinese-LiPS 2048真32静态续训2080步 | 63.4610% | 0/32 |
| B | 同A，额外0.1 phone＋0.1 viseme CTC，同样本/步数 | 63.3114% | 0/32 |
固定独立说话人dev300真13372字，20个编辑、0.1496pp收益，不晋级；非最终Qwen CER。见 articulatory-ctc-plan.md。

### 结论37：固定步数扩大视觉数据有轻微收益，未达到晋级门槛
| 方案 | 模型结构、训练集、步数 | 视觉CTC CER | 静态误发 |
|---|---|---:|---:|
| A 控制 | 36-A视觉末2层+字符CTC；Chinese-LiPS 2048真重复、32静态，4160步 | 62.6533% | 0/32 |
| B 扩量 | 同公共权重与optimizer，新增2048匹配真，共4096唯一真实、同静态和4160步 | 62.3093% | 0/32 |
固定300真13372字，少46编辑、0.3440pp；100/74/126改善/变差/相同，未晋级。非最终Qwen CER。见 visual-scale-4096-plan.md。

### 2026-12-25 21:00 — Full-face dataset pilot (preparation, not CER)
Bounded partial download of official Chinese-LiPS train FACE volumes: 117 verified 720p/30 fps clips from 16 fit speakers, 12 speakers with eight clips, 21.4 minutes, 93.5 MiB retained from 512 MiB response payload. All matched processed-train IDs, transcript hashes, SHA/CRC and fixed fit split; no validation/dev/locked overlap. See `docs/full-face-visual-plan.md`. Next controlled test: paired re-crop parity followed by a trainable lower-face motion branch. Historical end-to-end CER unchanged at 57.6584%.

### Exp38 — Runtime mouth re-crop vs official mouth crop (2026-12-25 21:34)
CPU tracker 2414/2421 valid frames (99.71%); 10/11 clips fully tracked. Frozen enhanced CNVSRC + native CTC, equal overlap, 11 speakers/405 chars, original 254/405=62.7160% vs re-crop 236/405=58.2716% (4.4444pp improvement, 6/2/3 better/worse/tie), static both 0/3. Full official 252/405=62.2222%. 39/39 records independently verified. Positive preliminary visual diagnostic, not final Qwen CER, no promotion; larger fixed paired Qwen validation required. See docs/full-face-visual-plan.md.

### Exp39 — ✅ Full matched runtime re-crop / unchanged Qwen3-ASR (2026-12-25 23:01)
495/19,730 chars, 11 speakers, fixed647; 15 official smoke exact; 647 independent output checks. Frozen historical enhanced CNVSRC, native CTC and Qwen3-ASR bridge/LM, β=.3 beam4/topK16/96, Exp30 batched KV. Official vs recrop final CER **57.6584→53.5986%**, 801 edits fewer, −4.0598pp, all11 speakers better (macro57.9976→53.7734), 282/148/65 better/worse/tie; visual CTC61.9919→58.7734%. Real all495 EOS, exact1→3, static0/64 both (3 recrop first-frame failures produce zeros, not fully tracked negatives); shuffle CER115.70→116.35, noEOS82→80; median decoding3.871→3.673s. New research development best, clears gate; independent holdout and no automatic deployment. See full-face-visual-plan.md and qwen-verified-summary.json.

### Exp40 — added lower-face motion (2026-12-26 00:01)
Same 90 real+12 static training clips, 204 steps per A/B, frozen original visual/CTC/Qwen, component-dev 27/1117 chars +4 still. Qwen Base65.0850%, A64.5479%, B64.8165% (+0.2686pp vs A); CTC66.6070→66.3384/66.3384, static0/4 all, real EOS27/27. 1 better/1 worse/25 same; no promotion. Tiny component validation (backbone prior speaker overlap possible), historical53.5986% unchanged. See full-face-visual-plan.md.

### Exp41 final (2026-12-26 00:30)
Fixed-budget CTC activity time warp verified 49/49. True 33 clips/1262 chars, uniform51.8225→warped51.3471% (654→648 edits), only0.4754pp; 12 better/15 worse/6 tie, static0/8 both, EOS33/33 both, shuffled112.23→112.84% and both8/8 truncated. No full run or promotion, full495 research best53.5986%. See ctc-guided-temporal-warp-plan.md.

### Exp42 final (2026-12-26 01:00)
CTC exact prefix-supported addition up to8 Qwen singleton candidates (top16 unchanged) independently verified on fixed49, 33 true/1262 chars. A51.8225→B52.2979% (654→660 edits), 0 improved/2 worse/31 same; static0/8 true EOS33/33; 55,224 additional proposals/6903 calls; shuffled CER112.2324 unchanged, both8/8 noEOS. No full run; historical best53.5986%.

### Exp43 final (2026-12-26 02:00)
Learned fixed-length time density head, 512 fit real/144 speakers +16 static, 1088 updates; 49 verified pilot, 33 true CER51.8225→51.1094% (654→645), gain0.7132pp, 5 better/9 worse/19 tie. Static0/8, EOS33/33, shuffled112.23%, 8/8 noEOS both. No full run/promotion. Historical best53.5986%. See learned-time-density-plan.md.

## 结论44：小样本匹配裁剪域训练的收益没有泛化

冻结 CNVSRC 视觉编码器、原生 CTC、Projector、Qwen3-ASR、音频塔；仅微调原桥，CE+EOT2，静态0.5 CE。117真实+16静态、16位fit说话人，各266步；均使用实验39重裁的同一固定647验证样本（495真实、88乱序、64静态），与训练说话人不重叠。

| 方案 | 模型结构/Loss | 训练数据集/预算 | 评估指标 |
| --- | --- | --- | --- |
| Base ✅ | 实验39冻结原桥，重裁88×88 | 无额外训练 | 495 CER53.5986%（10575/19730），真实未EOS 0，静态0/64 |
| A | 官方crop输入，仅训桥 | 117真实+16静态，266步 | pilot33 CER50.2377%；全量53.3502%（10526/19730），真实未EOS2，静态0/64 |
| B | 与推理一致的raw重裁输入，仅训桥 | 相同117+16、266步 | pilot33 CER48.3360%；全量53.5783%（10571/19730），真实未EOS1，静态0/64 |

B 在33条相对历史基线改善3.49pp，达到全量门槛；但495条仅改善0.0203pp，且不及A（B较A差0.2281pp，151好170坏174同）。A仅改善0.2484pp，真实EOS退化；两组均未晋级。乱序CER基线116.346%、A116.516%、B117.845%，真实解码中位3.673/3.425/3.421秒。无独立未接触测试集结论，不部署。保持实验39 53.5986%。

## 结论45：小幅时空与光照增强未改善当前视觉CTC泛化

Exp37-B同一起点，末一层Conformer+字符CTC头可训，冻结其余层；同512真实+16静态、145位fit说话人、各528步，测试固定300真实/32静态、15位dev说话人。

| 方案 | 模型结构/Loss | 训练数据集/预算 | 评估指标 |
| --- | --- | --- | --- |
| Exp37-B | 起点模型（历史） | 4096真实，4160步 | CTC CER62.3093% |
| A | 中心裁剪，字符CTC/static blank0.5 | 512真实+16静态，528步 | 62.4738%（8354/13372），宏62.7922%，静态0/32 |
| B | 同A，75%真实训练段加整段一致轻微位移、光照与单调时序warp | 相同数据和更新次数 | 62.5411%（8363/13372），宏62.8740%，静态0/32 |

B较A差0.0673pp（41好、50坏、209平），均0/300整句正确；不晋级，不继续同类增强扫参。两组比原起点也略差。逐条重算664条输出与训练数据文本SHA核验通过。该CTC验证集非最终公平独立测试；历史Qwen全量53.5986%不变。

## 结论46：变长视觉CIF式积分减少视觉token，但CER收益不足

所有历史视觉、原桥、Qwen Projector/LM/音频冻结；最终Qwen β=.3。相同512真实+16静态，144位fit说话人；1088步，仅训练50817参数正质量头。固定33真实1262字、8乱序、8静态。

| 方案 | 模型结构/Loss | 训练数据集/预算 | 评估指标 |
| --- | --- | --- | --- |
| A | 实验39原uniform固定时序长度 | 无额外训练 | 51.8225%（654/1262），静态0/8，真实EOS33/33 |
| 历史43 | 固定长度学习密度单调插值 | 同数据1088步；CE+.3KD+.02正则 | 51.1094%（645/1262），静态0/8 |
| B | 变长CIF式质量积分、预测count；增加.2数量loss | 同数据1088步；其余冻结 | 50.9509%（643/1262），静态0/8，真实EOS33/33；真实输入token中位为原83.87% |

B较A下降0.8716pp（10好/11坏/12平），较43仅少2次编辑；真实解码中位3.870→3.547s，乱序CER112.2324→112.8440%、均8/8未EOS。B仅训练时用参考文本估算quantity target，推理count来自视频；本实验组合改变积分、数量loss与长度，非精确复现CIF论文。未达2pp门槛、不扩全量、不晋级；历史495最佳53.5986%。

## 结论47：官方test独立说话人抽样的冻结模型CER为54.03%

原1959验证视频已出现在历史预测日志，495用于反复调参。此次官方test 3908条、21位说话人，与本地train/val无交集。预注册取每人2条42样本，剩3866封存；42 ID未在过去10248个本地文本日志中命中；无法保证外部预训练无重叠。冻结Exp39纯视频模型，仅原始脸部视频，重裁嘴部88×88、CNVSRC增强模型、原桥、Qwen/原生CTC融合。

| 方案 | 模型结构/Loss | 训练数据集/预算 | 评估指标 |
| --- | --- | --- | --- |
| 历史Exp39 | 重裁+原桥+Qwen最终输出 | 无新训练；反复使用495验证样本 | CER53.5986%（10575/19730） |
| 审计CTC | 同冻结视觉编码器，原字符CTC | 无新训练；42官方test (21人) | CER61.2403%（1027/1677） |
| 审计Qwen | 同Exp39固定β=.3 beam4 K16；Qwen最终输出 | 同42，无调参、无训练 | CER54.0250%（906/1677），宏53.9744%，真实EOS42/42 |

42全匹配，10249帧零跟踪缺失，解码中位4.156s；说话人CER 9.09%–90.14%（每人仅两条，不能可靠排名）。此次不是同集比较，不能将53.60→54.03解释为退步；42抽样与原验证相近，但统计样本较小。以官方确切测试集另行保留3866条作为未来最终验收，不用于调参与训练。网络只取选中FACE范围30,682,175 bytes，无音频/幻灯片下载。

## 结论48：扩展Beam有局部收益，但候选覆盖不足以仅靠排序达到目标

固定Exp39权重、重裁特征、原生CTC/Qwen输出及β=.3/K16/max96，无新训练。预注册99真实视频（11位验证说话人，每人9条，3940字）和8乱序/8静态。w4与历史结果逐条一致。

| 方案 | 模型结构/Loss | 训练数据集/预算 | 评估指标 |
| --- | --- | --- | --- |
| A | 原Beam4 | 无训练；同99真实 | CER54.4670%（2146/3940），中位4.112s |
| B ✅ | Beam12，其他相同 | 无训练；同99真实 | CER52.2589%（2059/3940），中位8.057s |
| Oracle（仅诊断） | 从Beam12完成候选及top1按真实答案选最佳 | 无训练；不可部署 | CER49.9492%（1968/3940） |

B改善2.2081pp，真实EOS99/99和静态0/8均保持；乱序8/8双方未EOS。参考答案oracle相比A仅4.5178pp，未达8pp排序研究门槛；更强视觉表示优先。B达局部2pp门槛，转固定647全量验证，历史495最佳仍53.5986%，不直接晋级。

## 结论48（全量）：Beam12改善1.28pp但未达到晋级门槛

固定Exp39模型、β=.3/K16/max96，115条已验证pilot与532条新增，固定647全量，真实495/19730字、88乱序、64静态；历史w4结果严格逐项复核。无训练或官方test调参。

| 方案 | 模型结构/Loss | 训练数据集/预算 | 评估指标 |
| --- | --- | --- | --- |
| A ✅ | Exp39 Beam4，原视觉CTC+Qwen最终输出 | 无训练；固定495 | 53.5986%（10575/19730），真EOS495/495，静态0/64 |
| B | 同模型 Beam12 | 无训练；同495 | 52.3163%（10322/19730），真EOS493/495，静态0/64 |
| Oracle（诊断） | Beam12使用参考答案事后选择 | 不可部署 | 49.7922% |

B少253 edits（1.2823pp，168好97坏230持平），10/11说话人改善；静态均零误输出，乱序CER116.3462→112.9242%、未EOS80→83。解码中位3.734→7.982秒（A由历史和pilot混合复用，非同时间性能比较）。不足2pp且真EOS有退化，不晋级；历史受控研究最优53.5986%。Oracle差3.8064pp，排序不是足以达标的主要杠杆。优先视觉表示与训练数据。

## 结论49：离散音频单元辅助CTC仅改善0.16pp

从缓存Qwen音频编码器896维特征聚类64种声学单元，连续重复合并后作为辅助CTC序列，无精确帧时间对齐。512条fit（144位说话人）标签逐条复核，16静态；两臂同Exp37B初始化、最后视觉层和字符头、528步；Qwen和音频塔不动。评估300独立组件dev（15人，13372字）、32静态。非最终Qwen CER。

| 方案 | 模型结构/Loss | 训练数据集/预算 | 评估指标 |
| --- | --- | --- | --- |
| A | 视觉字符CTC | 同512+16，528步 | CER62.3691%（8340/13372），静态0/32 |
| B | 字符CTC + 0.1声学unit CTC，768→65头 | 同数据/步数 | CER62.2121%（8319/13372），静态0/32 |

B少21 edits（0.1570pp，49好34坏217持平），宏平均62.6746→62.5254%，整句均0/300。未达2pp，不晋级，不直接推断最终Qwen收益。历史495受控最优53.5986%。下一步测试更广的训练数据和更多有效更新，不继续重复小损失权重扫参。

# Exp54 — frozen CNVSRC layer-wise character CTC probes (2026-12-26)

Exp51–53 show neither new visual last-block features, matched raw-crop fine-tuning, nor small complementary lower-face residual reliably improves the historical best final Qwen CER 53.5986%. Test representation depth before committing to a new bridge. From the exact Exp39 enhanced 12-layer CNVSRC, one frozen forward yields layer4/8 hook activations and final layer12 postnorm. Each gets independent, identically initialized non-affine LayerNorm + random 768→character-vocabulary linear CTC probe. Same seed, optimizer, LR5e-4, 2 epochs, 2628 updates per head, matched 1282 raw recrop fit clips/110 speakers +32 static (blank CE .5); one shared encoder forward and serial head gradients, not three large model processes. No audio/LM training, no change to existing input method. Fixed manifest dea2c5b83dbf05ba38893a70c0705e474b83527659d73a42106797bf0d50087a; dev495/19730 chars/11 speakers +58 real still controls; exact historical native CTC replay. Same validation samples, speaker-cluster bootstrap CIs, macro CER, static false positives, paired improvements. Linear accessibility is not intrinsic information or end-to-end Qwen performance; shared random initialization avoids favoring the pretrained final layer. Candidate middle layer must improve ≥2pp vs matched L12, CI lower bound >0, and still not worse. If a useful layer is found, separately test cross-layer conditioning or a bridge that maps full frame memory onto Qwen (do not replace final head). If none, compare native CNVSRC on same domain with stronger specialist pretraining, or plan a targeted teacher-confidence/sparse-query bridge study. No training on held-out data; no final promotion until end-to-end same-data and independent holdout gate. Guard AC, swap≤256MiB, memory free>=35% start/>=25% running, disk>20GiB, thermal; single job only.
## 结论54：冻结CNVSRC的等预算汉字CTC探针中，最后层明显优于中间层

Exp39增强CNVSRC 12层全部冻结，读取第4、8及最终12层（最终后归一化）；每组同一初始随机Linear、非仿射LayerNorm、3,437,430参数；1282条重裁fit/110人+32静态，两轮2628步，AdamW 5e-4，字符CTC+静态blank监督。495开发/19730字及58有效静态，原生CTC逐条重现。只比较低成本线性可读性，不代表中层不存在互补信息。

| 方案 | 模型结构/Loss | 训练数据集/预算 | 评估指标 |
| --- | --- | --- | --- |
| 历史基线 | 原CNVSRC最后层+预训练CTC头 | 无新增 | 58.7734%（11596/19730），静态0/58 |
| A | 第4层+随机线性CTC探针 | 1282+32，2628步 | 95.5499%（18852/19730），静态0/58 |
| B | 第8层+相同探针 | 同A | 90.1571%（17788/19730），静态0/58 |
| C | 第12层+相同探针 | 同A | 64.2930%（12685/19730），静态0/58 |

A、B相对C分别差31.2570和25.8642pp，说话人聚类95%区间均明确为负，且各仅3/4条改善。没有中层候选；从随机探针甚至不能超过已有原生头，说明当前预训练最后层最便于字符读出，不能据此否定中层非线性融合或重新预训练。无需逐层扫参或直接替换最后层，不晋级。最终Qwen CER仍53.5986%。

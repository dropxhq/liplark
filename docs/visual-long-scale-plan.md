# Exp50: fresh-fit data and longer training learning curve

After repeated near-zero auxiliary-loss and adapter gains, directly test whether the visual backbone is undertrained on Chinese-LiPS. Use 4096 **new relative to Exp37B's known fine-tuning set** (not guaranteed new to external CNVSRC pretraining), balanced across the same145 fit-only speakers; exclude all 4096 Exp37 training clips and its static IDs, independent dev/locked/official validation/test, and confirm video hashes and official metadata. No new data download. Current free disk ~21.18 GiB, strict >20 guard, last visual block+head only to bound checkpoints. Stage A: 2048 new real+32 fit static, 2080 updates from Exp37B. Stage B: continue stage A with optimizer state, 2048 additional new real+same32 still, 2080 updates only if A doesn't regress substantially (>2pp or static emission). Existing 37B visual CTC62.3093% on same component dev 300/13372 chars,32 static, compare to A and B after each stage. This is a continuation learning curve, not an architecture or data-vs-steps controlled ablation. Same deterministic 88x88 crops, native char CTC LR2e-5 for head /5e-6 last visual block, clip1, AdamW WD.01. Final Qwen native LM/projector unchanged, no official test tuning. If visual CTC improves ≥2pp over starting point and static remains0, qualify for separately matched frozen bridge/Qwen end-to-end check; otherwise no promotion. Avoid repeated scaled variants without signal.

08:55 Stage A completed and independently verified: 8315/13372 =62.1822% vs start8332/13372=62.3093% (0.1271pp); macro62.4869%, static0/32 and exact0/300. Checkpoint a814d7ad5b061a3c52bfcea3520f0e4608957c4b7a32973fb378ac1bf50e8e48. Continue-stage condition passed; no promotion. Stage B launched with original A optimizer and second 2048 clips. Disk now ~40 GiB without agent cleanup; normal guard.

## 结论50：增量4096条视觉训练样本仅改善0.32pp

从Exp37B出发，固定新fit 4096条/145人（未进入Exp37B已知本地训练集），32静态，两阶段分别2048真实+32静态2080步，B继承A优化器与模型。视觉最后block及字符CTC头训练、其他不动。评估固定300组件dev/13372字/15人及32静态；仅视觉CTC学习曲线，非数据和训练步数独立消融、非最终Qwen CER。

| 方案 | 模型结构/Loss | 训练数据集/预算 | 评估指标 |
| --- | --- | --- | --- |
| 起点 | Exp37B | 历史4160步 | CER62.3093%（8332/13372） |
| A | 同模型视觉最后层及CTC头 | 新2048条，2080步 | 62.1822%（8315/13372），静态0/32 |
| B | 续训A | 另2048条，累计4160新步 | 61.9877%（8289/13372），静态0/32 |

B比起点少43 edits（0.3216pp），较A再少26；宏62.3168%、exact0/300。未达2pp门槛；不晋级，不再重复同类扩量。按Astra方案，Exp51使用B候选的配套视觉和CTC后验与Exp39交叉诊断，验证视觉变化能否传导至最终Qwen，不改变晋级标准。

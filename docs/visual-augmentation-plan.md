# Exp45: visual encoder robustness via clip-consistent augmentation
Exp44 pilot gain failed on 495; avoid further crop or bridge sweeps. Test if fine-tuning the visual temporal encoder with small clip-consistent nuisance transformations improves CTC recognition, as an intermediate screen only. Same Exp37-B checkpoint (62.3093% CTC on dev), last Conformer block (14.2M) and character CTC head trainable, other visual layers frozen. Both arms 512 speaker-balanced existing fit-only clips across 145 speakers +16 first-frame static, 528 updates; deterministic order seed450026, head LR2e-5, visual LR5e-6, AdamW .01 clip1, character CTC/static blank0.5. A clean 96→88 center crop; B 75% real clips with consistent shift ±3px, gain .85–1.15, offset ±12, mild fixed-length monotone temporal warp ±.08; unchanged static clips. A/B train and evaluate serially, same 300 real/32 static dev, 15 speakers disjoint from fit. Dev has guided previous experiments; not a locked independent test. B must reach ≥2pp paired CTC gain and static0/32 before matched Qwen integration and final CER evaluation; retain current Exp39 baseline until verified final Qwen gain. No new media/weight download. Standard guards, AC, swap≤256MiB, free35/25%, disk>20GiB, nice15, ≤2 CPU threads, no implicit MPS fallback, explicit differentiable CPU CTC. No deployment.

## 结论45：小幅时空与光照增强未改善当前视觉CTC泛化

Exp37-B同一起点，末一层Conformer+字符CTC头可训，冻结其余层；同512真实+16静态、145位fit说话人、各528步，测试固定300真实/32静态、15位dev说话人。

| 方案 | 模型结构/Loss | 训练数据集/预算 | 评估指标 |
| --- | --- | --- | --- |
| Exp37-B | 起点模型（历史） | 4096真实，4160步 | CTC CER62.3093% |
| A | 中心裁剪，字符CTC/static blank0.5 | 512真实+16静态，528步 | 62.4738%（8354/13372），宏62.7922%，静态0/32 |
| B | 同A，75%真实训练段加整段一致轻微位移、光照与单调时序warp | 相同数据和更新次数 | 62.5411%（8363/13372），宏62.8740%，静态0/32 |

B较A差0.0673pp（41好、50坏、209平），均0/300整句正确；不晋级，不继续同类增强扫参。两组比原起点也略差。逐条重算664条输出与训练数据文本SHA核验通过。该CTC验证集非最终公平独立测试；历史Qwen全量53.5986%不变。

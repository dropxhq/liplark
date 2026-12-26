# Exp48 diagnose candidate coverage vs ranking
Official test audit verified current CER about54%; avoid more blind bridge/warp tweaks and do not tune on official test. Hypothesis: final Qwen+CTC decoder might suppress better alternative paths; prior CTC proposals and fixedβ search gave no major gain. Pre-register 99 genuine fixed-validation clips (9 per each 11 speakers; seed482026) and 8 prior shuffled/8 static controls. Frozen Exp39 raw recrop features, native CTC, original bridge, Qwen3-ASR final; same β=.3, Qwen full vocabulary logP, max96, top16 per prefix. Baseline w4 must match original Exp39 outputs/log stats exactly, compare w12 with final surviving beam candidates (no extra CTC proposal or score tuning). Measure actual top1, EOS/static, distinct complete candidate count, and reference-oracle CER over top1 plus finished valid candidates, explicitly non-deployable. If w12 oracle vs current w4 top1 gap≥8pp, ranking/sequence-risk training may be worth trying; if small, prioritize visual representation/large-data changes; even strong oracle not evidence a realizable reranker solves it. No official test involvement, no training/download/weight modifications; w12 can cost more, resource guards unchanged. Any top1 gain alone must be verified in full validation before adopting.

## 结论48：扩展Beam有局部收益，但候选覆盖不足以仅靠排序达到目标

固定Exp39权重、重裁特征、原生CTC/Qwen输出及β=.3/K16/max96，无新训练。预注册99真实视频（11位验证说话人，每人9条，3940字）和8乱序/8静态。w4与历史结果逐条一致。

| 方案 | 模型结构/Loss | 训练数据集/预算 | 评估指标 |
| --- | --- | --- | --- |
| A | 原Beam4 | 无训练；同99真实 | CER54.4670%（2146/3940），中位4.112s |
| B ✅ | Beam12，其他相同 | 无训练；同99真实 | CER52.2589%（2059/3940），中位8.057s |
| Oracle（仅诊断） | 从Beam12完成候选及top1按真实答案选最佳 | 无训练；不可部署 | CER49.9492%（1968/3940） |

B改善2.2081pp，真实EOS99/99和静态0/8均保持；乱序8/8双方未EOS。参考答案oracle相比A仅4.5178pp，未达8pp排序研究门槛；更强视觉表示优先。B达局部2pp门槛，转固定647全量验证，历史495最佳仍53.5986%，不直接晋级。

06:02 full 48 launched: 115 pilot records retained and independently rechecked, 532 remaining beam12 only, use historical exact validated w4; same647, no training. Full gate >=2pp, unchanged static/real EOS, assess doubled latency.

## 结论48（全量）：Beam12改善1.28pp但未达到晋级门槛

固定Exp39模型、β=.3/K16/max96，115条已验证pilot与532条新增，固定647全量，真实495/19730字、88乱序、64静态；历史w4结果严格逐项复核。无训练或官方test调参。

| 方案 | 模型结构/Loss | 训练数据集/预算 | 评估指标 |
| --- | --- | --- | --- |
| A ✅ | Exp39 Beam4，原视觉CTC+Qwen最终输出 | 无训练；固定495 | 53.5986%（10575/19730），真EOS495/495，静态0/64 |
| B | 同模型 Beam12 | 无训练；同495 | 52.3163%（10322/19730），真EOS493/495，静态0/64 |
| Oracle（诊断） | Beam12使用参考答案事后选择 | 不可部署 | 49.7922% |

B少253 edits（1.2823pp，168好97坏230持平），10/11说话人改善；静态均零误输出，乱序CER116.3462→112.9242%、未EOS80→83。解码中位3.734→7.982秒（A由历史和pilot混合复用，非同时间性能比较）。不足2pp且真EOS有退化，不晋级；历史受控研究最优53.5986%。Oracle差3.8064pp，排序不是足以达标的主要杠杆。优先视觉表示与训练数据。

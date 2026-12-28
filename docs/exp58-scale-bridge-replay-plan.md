# Exp58 — isolate existing bridge coverage under modern evaluation
Exp57 suggests a larger train-membership gap in final Qwen than in native CTC, with wide uncertainty. Do not repeat old 2048 vs 8192 same-budget training. Existing 8192-unique bridge checkpoint has never been compared under identical Exp39 calibrated raw crops and CTC prefix fusion (old greedy CER 68.23 vs control67.07). Both had same 8704 updates from common prior, control 2048×4, expanded8192×1, same static count. Evaluate frozen checkpoints without new training; only difference is these weights. Original final Qwen LM/head stays frozen; no audio at inference. Fixed33 real /1262 characters, 8 shuffled, 5 genuine still+3 placeholder, historical raw features and native CTC; exact historical replay. Compare paired CER, speaker bootstrap, EOS, static, latency. If >=2pp pilot improvement without real EOS or static regressions, extend on exact647. Otherwise no promotion and prioritize more actual exposure to diverse fit data (8192 repeated several epochs vs matched repeated smaller cohort, not merely one pass), held-out fit-dev/locked evaluation, quality and resource preflight. Don't use official test or diagnostic triplets for tuning. Existing historical model checkpoints predate new internal split; future training must use fit-only data. Larger balanced data and multiple epochs, not more tiny adapters. Consider external authorized specialist data/compute only if local budget insufficient; no automatic purchase, agreement, or upload.
## 结论58：✅ 扩大桥接训练样本覆盖显著降低CER，但需解决结束解码退化

仅替换既有桥接权重。两者相同架构 (768→512→896，3,285,888参数)、共同早期起点、8704更新；CNVSRC增强视觉、原生CTC、原Qwen projector/0.6B LM均冻结，统一Exp39全脸校正重裁输入、β=.3 CTC prefix fusion、beam4/top16/max96。固定647条（495真实/19730字、88乱序/3536字、64静态包含3占位），逐条复现历史对照；没有新增训练或官方test使用。

| 方案 | 模型结构/Loss | 训练数据集/预算 | 评估指标 |
| --- | --- | --- | --- |
| A Exp39对照 | 原桥接权重、同视觉CTC及Qwen | 2048唯一真实样本×4，同静态数，8704步 | Qwen53.5986%（10575/19730），真实未EOS0/495，静态0/64，中位3.658s |
| B ✅ 8192覆盖 | 同A，仅替换已有expanded桥接 | 8192唯一真实样本×1，同静态数，8704步 | Qwen50.7349%（10010/19730），真实未EOS2/495，静态0/64，中位3.652s |

减少565编辑，改善2.8637pp（95%说话人聚类bootstrap区间1.7375~3.8772pp），240好/154坏/101平，9/11说话人改善。乱序CER116.3462→115.8654%，未EOS80→82/88，仍未可靠抑制不匹配视觉。虽超过CER收益门槛，但真实2条未EOS，按预定规则B不直接晋级；正式最佳仍53.5986%，50.7349%是当前该固定dev集的新低（非未见测试集成绩）。先训练更多样本并多轮遍历，避免再扫小模块；优先诊断2条未EOS，不能通过参考长度或删样本修饰结果。历史权重早于内部训练划分，后续更新必须严格fit-only。

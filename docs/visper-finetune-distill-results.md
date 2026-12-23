# ViSpeR 后层微调与输出蒸馏：2026-12-23 14:53

三组 647 条评估完成，index 544–1190 与固定 manifest 的 validation 条目 ID、tag、condition 全部一致；495 真实视频共 19,730 参考字，88 打乱，64 静态。最终都从冻结 Qwen3-ASR-0.6B 原生 LM head 输出，纯视觉；真实音频仅供训练教师。继承 ViSpeR U00 checkpoint，512+32 静态 × 2，1088 步；B/C 解冻末一 Conformer（14.20M）和 Adapter（3.29M），A 仅 Adapter；视觉 LR5e-6、Adapter 2e-5；C 加 0.3 logit KD。

|组|真实 CER|旧429|新66|乱序 CER|整句正确|截断|编码/解码中位秒|
|---|---:|---:|---:|---:|---:|---:|---:|
|A 冻结 CE|100.85%|101.10%|99.15%|140.27%|0|4|0.109/0.569|
|B 末层+Adapter CE|99.84%|99.96%|99.07%|139.93%|0|1|0.111/0.536|
|C 同B + KD.3|105.22%|105.34%|104.46%|114.73%|0|1|0.110/0.608|

B 比 A 少198个编辑错误（约1.00pp），C 比 B 多1061个编辑错误（5.38pp）；B/C仍远差于当前最佳 CNVSRC warm2a KD.3 69.77%。原生ViSpeR同495 CTC 70.83%、attention greedy 76.22%，表明目前跨接 Qwen 的桥接/训练仍不匹配；不能从这次有限微调推断编码器无潜力，也不能断言蒸馏普遍有害。C的乱序与真实差距缩窄，提示输出分布/视觉利用需检查。保留全部checkpoint，不部署。实验前后未修改音频塔和LM；没有新音频回归验证。下一轮按Max批准的[零门控时序Cross-Attention](gated-temporal-crossattention-plan.md)从现有最佳CNVSRC继承，比较原Adapter续训、Concat和CrossAttention，并配对强制gate=0消融。优先验证能否利用时间信息，而非继续从弱ViSpeR桥接扩大参数。

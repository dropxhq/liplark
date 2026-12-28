# Exp59 — larger multi-epoch fit-only coverage (matched steps)
Exp58 full confirmed 2.86pp benefit from historical 8192 vs 2048 training coverage on 495 official dev examples, but 2 real unfinished decoder outputs prevent promotion. Both failures reached 96 tokens, indices 1006/1111, not evidence that higher token ceiling alone fixes recognition. Do not tune on those cases, use references at inference, drop them or claim they are valid finished outputs.
Age of existing expanded weights predates internal speaker partition. Keep starting point identical (expanded_final.pt c77482...); all NEW updates exclude internal dev/locked and official validation/test, exclude Exp57 A/B diagnostic IDs incl static sources. Do not describe internal dev as fully unseen by the historical initial checkpoint. Existing old cropped-mouth cache and paired teacher distributions: 6706 eligible real /144 speakers, 26 eligible still, no missing files from existence check. Audit 6144 nested real and 24 still for identity, metadata, frozen feature shapes/finite, teacher exact token IDs and distributions, SHA. Deterministic speaker round-robin; A first3072 and B all6144, both same144 speakers; A×4 vs B×2 epochs; static24×16 per arm; total12672 updates each. Same frozen LM/audio/visual/projector/CTC, uniform CE+0.3 KD (T2), EOS weight2, static .5CE, AdamW2e-5; same seed policy, no new parameter, same visual feature cache domain. Existing expanded vs new A/B fixed33 pilot, only promote after paired full495+88+64, >=2pp vs strong53.5986 and also assess against existing50.7349, all real EOS, static0. Do not touch official test. Measure speed, macro CER, output EOS, speaker bootstrap, shuffled errors. Avoid separate paid hardware/cloud or upload; serial low-priority MPS, strict guards. If no benefit, stop micro-sweeps and plan larger specialist visual training. Preflight is a separate read-only audit step; no training until manifest verified. Historical 8192 run took about 50 min for 8704 updates; this is roughly 1–1.5h/arm, plus decoding, estimated only.

## 2026-12-26 20:00：抽样独立核验（非最终结论）

两组各 12,672 更新均完成（退出码 0），固定 49 条清单中 33 条真实视频、8 条时序扰动、8 条静态（含 3 条占位）。历史 654/1262 = 51.8225%，Exp58 609/1262 = 48.2567%，A 589/1262 = 46.6719%，B 580/1262 = 45.9588%。B 相比 Exp58 改进 2.2979pp，说话人聚类 bootstrap 95% CI [1.3422, 3.2609]；B 相较 A 0.7132pp，CI [-0.6762, 2.0560]，尚不足以断言更多唯一数据优于更多 epoch。两组真实 EOS 33/33，静态误输出 0/8；扰动 EOS 全部失败（A 112.23%、B 114.68%）。真实中位解码 A 3.436s、B 3.349s。两组符合预定 pilot 扩展门槛，保留 pilot 结果，按顺序继续同一固定 647 条清单、无需重新训练；只补缺少的验证行。启动 Swap 0、空闲 66%、磁盘可用 71.7 GiB。暂不升级正式基线；不使用官方 test 调参。

## 结论59：✅ 同预算扩大唯一训练样本覆盖优于重复训练；尚未解决解码终止异常

统一Exp58 expanded起点，冻结CNVSRC/原生CTC/Qwen3-ASR音频Encoder、Projector和LM，仅训练768→512→896桥接（3,285,888参数）。A/B同144位fit说话人、同12672步（含384静态更新），CE+0.3 KD（T=2）、EOS权重2、静态0.5CE，LR 2e-5；固定647验证（495真实/19730字、88乱序、64静态含3占位），无官方test新增训练或调参。

| 方案 | 模型结构/Loss | 训练数据集/预算 | 评估指标 |
| --- | --- | --- | --- |
| Exp39稳定基线 | 原桥接，CTC融合β=.3 | 历史2048×4 | CER53.5986%，未EOS0/495，静态0/64，中位3.673s |
| Exp58 expanded | 同结构，仅历史权重差异 | 历史8192×1 | CER50.7349%，未EOS2/495，静态0/64，中位3.652s |
| A | expanded续训桥接 | 3072×4，同12672步 | CER52.0628%（10272/19730），未EOS2/495，静态0/64，中位3.537s |
| B ✅ | 同A，扩大唯一样本 | 6144×2，同12672步 | CER50.1977%（9904/19730），未EOS4/495，静态0/64，中位3.547s |

B对A降低1.8652pp（95%说话人聚类bootstrap CI 0.5597~2.9736pp；222好/161坏/112平）；对稳定基线降低3.4009pp（CI 2.0994~4.5794），但相对Exp58仅降低0.5373pp（CI -0.4713~1.5829，跨0）。真实未EOS增加至4，乱序114.8756%且82/88未EOS，依照预定门槛无候选晋级；50.1977%只为固定开发集新低，不是独立测试成绩。下一步停止桥接微扫，扩大唇语专用视觉编码器训练及终止稳定性诊断；音频和语言输出头仍冻结。

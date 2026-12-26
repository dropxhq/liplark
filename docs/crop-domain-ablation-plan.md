# Exp44: matched raw-recrop training vs official mouth crop
Exp39 demonstrated >4pp final Qwen CER gain from runtime-style landmark-aligned recrop without changing weights. Hypothesis: using matched runtime recrop for bridge training improves the domain match versus training only on official crops. Distinct from Exp40's jaw/cheek motion and Exp43's time warp.
- 117 paired original raw train clips across 16 Exp31 fit speakers; plus 16 first-frame static clips. All source IDs/NPZ SHA/metadata verified. The 4 previously used as Exp40 *component-dev* are in Exp31 fit, not its dev or locked; using them here means they cannot be called independent of this experiment. No official val/Exp31 dev/locked in training. Cache official crop features with precisely same frozen historical enhanced CNVSRC (no new media download), compare to verified existing raw fit cache. Same sample identities, but crop durations can differ by 2 frames; this is a preprocessing-domain experiment, not an isolated spatial transform.
- A warm-start original bridge (3,285,888 params), train on official crops. B identical initial bridge, raw runtime recrop. Same 133 rows, deterministic same order, 2 epochs/266 updates each, LR2e-5 AdamW WD.01 clip1; CE with EOT weight2, static .5 CE. No audio teacher cache for these IDs; no loss differences between arms. Freeze CNVSRC/native CTC/projector/Qwen LM and original audio. Actual gradient smoke each arm, reset afterwards. Checkpoint 32 steps.
- Both infer on same raw Exp39 fixed49: 33 real/1262 chars,8 shuffled,8 static; native final Qwen, same beta .3 beam4 K16 max96 batch KV. Historical baseline replay exact on A all49; both use same frozen raw eval cache and reference length only for metrics. Evaluate both on full647 only if at least one >=2pp against historical base with no observed static/true EOS deterioration; actual domain effect measured B vs A, not merely improvement vs base. Full results and independent held-out verification required for eventual goal; not deployment.
- Ordinary resource guard, no extra large weights/media; official feature cache and small bridge checkpoints only. Sequential cache, A train/pilot, B train/pilot. No repeat crop tune on failure.

## Pilot validation (2026-12-26 02:24 CST)
Verified 33 real clips/1262 chars: historical base 654 edits (51.8225%), A 634 (50.2377%), B 610 (48.3360%). B improves 3.4865pp vs base and 1.9017pp vs A (12 better/10 worse/11 tie). All true outputs terminate; static 0/8 for both. Shuffled base/A 112.2324%, B 112.8440%; 8/8 truncated for both. B passes pilot gate; A does not. Full paired 647-sample evaluation launched sequentially at 02:24; no promotion until independently verified. Resource guard unchanged: start free 65%, swap 0, disk 21.16GiB.

## 结论44：小样本匹配裁剪域训练的收益没有泛化

冻结 CNVSRC 视觉编码器、原生 CTC、Projector、Qwen3-ASR、音频塔；仅微调原桥，CE+EOT2，静态0.5 CE。117真实+16静态、16位fit说话人，各266步；均使用实验39重裁的同一固定647验证样本（495真实、88乱序、64静态），与训练说话人不重叠。

| 方案 | 模型结构/Loss | 训练数据集/预算 | 评估指标 |
| --- | --- | --- | --- |
| Base ✅ | 实验39冻结原桥，重裁88×88 | 无额外训练 | 495 CER53.5986%（10575/19730），真实未EOS 0，静态0/64 |
| A | 官方crop输入，仅训桥 | 117真实+16静态，266步 | pilot33 CER50.2377%；全量53.3502%（10526/19730），真实未EOS2，静态0/64 |
| B | 与推理一致的raw重裁输入，仅训桥 | 相同117+16、266步 | pilot33 CER48.3360%；全量53.5783%（10571/19730），真实未EOS1，静态0/64 |

B 在33条相对历史基线改善3.49pp，达到全量门槛；但495条仅改善0.0203pp，且不及A（B较A差0.2281pp，151好170坏174同）。A仅改善0.2484pp，真实EOS退化；两组均未晋级。乱序CER基线116.346%、A116.516%、B117.845%，真实解码中位3.673/3.425/3.421秒。无独立未接触测试集结论，不部署。保持实验39 53.5986%。

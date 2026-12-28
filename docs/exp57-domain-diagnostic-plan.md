# Exp57 — strongest checkpoint's train-seen versus train-unseen versus held-out diagnostics

Rationale: Exp39 improved CER 4.06pp with runtime crop alone. Exp51–56 tested visual block, raw-domain, extra pixels, depth, teacher confidence and resampling; most gains did not clear end-to-end promotion. Diagnose whether strong existing vision+bridge overfits particular training utterances or struggles on all (including train), before spending time on scale or new layers. Prior Exp33 evaluated weak/random bridge, not this strong historical checkpoint. No training in this experiment, no test/locked usage. Existing raw fit pool 1282/110, overlap with bridge training manifest 92 clips/67 speakers; 759 raw fit clips not in bridge train from those speakers. Distinguish **bridge** training membership from all earlier visual training (not guaranteed disjoint from visual training).

- A: one known historical bridge training utterance per speaker from fit pool.
- B: distinct utterance outside exact 2048 historical bridge training IDs, same speaker as A and matched character count and frame duration (both <=25% relative), no text-result selection.
- C: unique official development clip matched by length and duration across all 11 dev speakers, cap balanced; real raw recrop inputs (not official test).
- Fixed deterministic greedy matching before any feature/score access; report matching distances, coverage and dropped count. Target 44–55 triplets if feasible, no cherry-picking. Three groups use identical raw 88×88/25Hz preprocessing and exact Exp39 weights. Native frozen CTC and final Qwen beta.3 beam4/top16/max96; measure CER, macro/per-speaker, S/D/I, exact, EOS, speed, and paired same-speaker A/B. C results from verified Exp39 with source/feature hashes exact; recompute a deterministic sample to confirm. Train membership not randomized; matched comparison is diagnostic, not causal. Compare CTC vs end-to-end Qwen so split gap and decoding bottleneck can be separated. No promotion based on training CER.
- Stronger public Mandarin pretrained checkpoint search 2026-12-26: official CNVSRC2025 baseline https://github.com/liu12366262626/CNVSRC2025 (competition https://www.cnceleb.org/competition; >1600h all datasets, not necessarily the checkpoint training budget), multilingual ViSpeR https://github.com/YasserdahouML/visper (already tested), AutoAVSR multilingual https://github.com/AV-LLM/AVSR (already native CMLR test). Cascade-Free Mandarin VSR https://arxiv.org/abs/2603.21808 and CIF-query https://arxiv.org/abs/2611.32697 are promising but no usable public Chinese visual weights identified in this search. Avoid claiming never released or downloading unauthenticated files. AV-HuBERT https://arxiv.org/abs/2201.02184 offers transferable English pretraining but not a verified Mandarin VSR checkpoint. A new specialist model must have reproducible license and actual video-only checkpoint. Data scale route CN-CVS/CN-CVS3 requires authorization/space and cannot be downloaded blindly.

- 2026-12-26 14:34 pre-registered 55 unique fit speakers, matched55 A/B/C triples, 11 official development speakers x5, 25% duration/characters bounds, manifest 796f0f2e427a26dd0d93249069b21a3f2ccb685da0f4dd71e808e99114b485ce. Worker frozen features then Qwen, no training; C reuses verified Exp39 and replays one per speaker.

## 结论57：桥接存在训练片段泛化差距，视觉本身也仍有明显瓶颈

同一Exp39冻结模型、相同原始视频校正、CTC prefix fusion β=.3、55组匹配（时长/字数差≤25%），A/B同一55位fit说话人，C官方开发集11位说话人各5条。无训练、无官方test或locked数据。B仅表示不属于原桥接2048条训练ID，不保证早期视觉训练完全未见。

| 方案 | 模型结构/Loss | 训练数据集/预算 | 评估指标 |
| --- | --- | --- | --- |
| A | Exp39原视觉/CTC/Qwen桥接完全冻结 | 桥接训练成员55条，2232字 | CTC56.8100%，Qwen42.4731%，整句3，1未EOS |
| B | 同A | 同说话人、非2048训练成员55条，2277字 | CTC58.2345%，Qwen50.1098%，整句1，0未EOS |
| C | 同A | 未见说话人官方开发55条，2255字 | CTC59.9113%，Qwen53.0377%，整句0，0未EOS |

同人B−A差距：CTC 1.4245pp（95%配对说话人bootstrap CI −3.8592~6.5764），Qwen 7.6367pp（−0.2492~15.3454）；区间跨0，提示但不证明桥接泛化限制，已见训练片段也只有42.47%，不能将问题归因于过拟合或换说话人。非随机匹配不能作因果解释；C仅诊断子集，不是新的最优指标。原495验证最佳53.5986%。优先复用已有8192等步训练权重按现代统一解码评估，再评估扩大样本同时增加遍历次数的训练计划，不再做微小模块扫参。

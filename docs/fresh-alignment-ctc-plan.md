# Fresh-start alignment and CTC weight ablations (2026-12-22)

Goal: isolate whether audio alignment is necessary from the first training stage, and quantify CTC auxiliary weight effect in stage 2. This is a fresh visual-to-ASR Adapter initialization, not the prior audio-aligned scale_final or Stage2A checkpoint. Both first-stage arms load the same serialized random Adapter initialization (seed 20261222, 3,285,888 parameters). CNVSRC2025 visual encoder pretrained, Qwen3-ASR-0.6B audio tower, projector, LM and original visual CTC head fixed in Stage1. Stage2 freezes that arm's Adapter, trains CNVSRC last2 (28,408,320 params), freezes all other layers and native CTC head. Same original2A topology 768→512→896→1024.

| Variant | Parent | Stage | Alignment lambda | CTC beta |
|---|---|---|---:|---:|
| a1 | identical unaligned random Adapter | 1 | 0.5 | 0 |
| b1 | identical unaligned random Adapter | 1 | 0 | 0 |
| a2c03 | a1 | 2 | 0.5 | 0.3 |
| b2c03 | b1 | 2 | 0 | 0.3 |
| a2c0 | a1 | 2 | 0.5 | 0 |
| a2c01 | a1 | 2 | 0.5 | 0.1 |
| a2c05 | a1 | 2 | 0.5 | 0.5 |

Positive loss CE + lambda*(normalized 896 MSE + 0.5 cosine distance + 0.2 temporal NMSE + 1024 projector NMSE) + beta*CTC (native visual features before adapter). Negative static-mouth loss 0.5 EOS CE. Disabled losses logged detached, never backpropagated. CE, active alignment and CTC gradient checks. All 7 train on same 1024 positive + 64 static original stage manifest/order, 1088 updates per stage, AdamW Stage1 LR1.2e-4, Stage2 LR2e-5; batch1, EOS weight2, clip grad1. Same baseline data and init; stage2 CTC comparisons share a1 parent, independently train, and reuse a2c03 as CTC0.3 control.

Eval: new hold6 66 speaker-disjoint (training) clips, 11 speakers with short/medium/long bands, no earlier IDs (including hold1–5 and previously known early samples), lock before training. Stage1 compares 165 real (old99+new66), 33 same-ID shuffled, 64 static, 33 audio =295 each. Stage2 compares old429+new66=495 real, 88 shuffled, 64 static, 33 audio =680 each. Same IDs per stage and compare Stage1/2 on common subset. Pure visual and separate true audio bypass. Analyze primary CER and substitution/deletion/insertion, length/caps/exact, visual CTC CER, audio output equivalence, static false, real-vs-shuffled; alignment metrics diagnostic, never substitute for CER. No final blind claim. Neither scheme may replace original2A automatically. Report any benefit robust across previous and new cohorts; keep all weights. User-approved comparison only, no stage3, no further expansion, no deployment.

All groups serial: AC, no thermal warnings, free≥25%, swap0, disk>20GiB, nice15, MPS only except explicit differentiable CTC CPU op. 8-step smoke, bounded ≤256-step checkpoints. Stop on resource guards; never bypass or train concurrently. Chinese-LiPS noncommercial research only. Work directory: datasets/Chinese-LiPS/qwen-asr-vision/fresh-align-ctc-20261222.

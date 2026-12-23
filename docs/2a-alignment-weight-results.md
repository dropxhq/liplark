# 2A Alignment Loss Weight Ablation (2026-12-22)

Completed 22:44:56 CST. Original 2A adapter 768→512→896→1024, 3,285,888 trainable parameters. CNVSRC, CTC head, Qwen3-ASR audio tower, projector and LM frozen. Same initial 2A weights, same 2048 matched positives + 64 static samples, training order, 2112 updates, AdamW 2e-5. a05 exactly reuses prior control512 checkpoint and 526 evaluation rows, plus 77 new rows. Loss CE + lambda*(896 NMSE + 0.5 cosine distance + 0.2 temporal NMSE + 1024 projected NMSE); static 0.5 EOS CE. CTC evaluation only.

Each group has 603 unique identical keys: 429 real clips (363 previous + 66 new), 77 shuffled, 64 static, 33 audio. The new 66 cover 11 validation speakers, two clips per length band per speaker, excluding prior IDs. This is same-domain development, not a final blind test.

## CER (%)
|lambda|Previous363|New66|All429|Short22|Medium22|Long22|CTC429|
|---|---:|---:|---:|---:|---:|---:|---:|
|Original 2A|72.30|71.43|72.16|78.23|66.85|71.43|63.93|
|0|75.21|66.31|73.82|76.27|60.57|65.54|63.93|
|0.1|74.60|74.12|74.52|105.56|60.79|67.97|63.93|
|0.3|74.55|72.63|74.25|105.56|60.46|64.76|63.93|
|0.5|74.72|76.51|75.00|106.22|70.81|65.28|63.93|

## Errors and controls
|lambda|All429 substitutions/deletions/insertions|Truncated|Pred/ref length|Matched77/shuffled77 CER|Audio CER|Static false|
|---|---|---:|---:|---|---:|---:|
|Original 2A|10544/1196/636|2|0.967|73.35/222.68|1.49|0/64|
|0|10211/1214/1235|9|1.001|73.99/204.10|1.49|0/64|
|0.1|10253/1164/1364|12|1.012|74.57/210.33|1.49|0/64|
|0.3|10067/1275/1392|12|1.007|75.90/210.07|1.49|0/64|
|0.5|10297/1250/1315|11|1.004|74.93/210.04|1.49|0/64|

CTC 429/429 and audio 33/33 predictions identical to original. Exact sentences 0/429 in every run. Insertions increased on all429; lambda=0 reduced insertions on new66 (147 -> 74), but increased them on previous363 (489 -> 1161). Real/shuffled difference remains substantial.

## Old33 alignment metrics
|lambda|896 NMSE|896 cosine|896 temporal NMSE|1024 NMSE|1024 cosine|1024 temporal NMSE|
|---|---:|---:|---:|---:|---:|---:|
|Original 2A|0.8961|0.3855|1.0386|0.5053|0.7071|1.0077|
|0|0.9661|0.3594|1.0883|0.5514|0.6818|1.0637|
|0.1|0.9044|0.3777|1.0458|0.5133|0.6995|1.0143|
|0.3|0.8711|0.3933|1.0238|0.4928|0.7123|0.9898|
|0.5|0.8575|0.4014|1.0151|0.4838|0.7186|0.9800|

## Per-tag matched/shuffled CER
|lambda|old|fresh|hold|hold2|hold3|hold4|hold5|
|---|---|---|---|---|---|---|---|
|Original 2A|74.07/220.25|75.85/225.97|78.17/211.58|70.80/212.39|75.57/235.62|75.33/214.76|64.07/238.10|
|0|75.80/254.32|92.03/190.21|71.27/202.45|76.11/170.35|75.80/207.76|68.06/200.88|59.96/207.58|
|0.1|72.59/266.17|91.34/190.21|73.94/202.00|83.63/180.97|72.15/208.45|68.94/211.45|59.96/217.97|
|0.3|97.04/266.17|70.39/190.21|78.62/213.36|76.77/191.59|79.68/208.45|72.25/187.67|59.09/218.18|
|0.5|76.54/246.91|70.62/197.04|70.82/213.36|75.44/191.59|81.28/208.45|72.69/187.67|77.27/228.35|

## Resources
|lambda|Updates|Train seconds|Min free %|Max swap MiB|All429 median decode seconds|
|---|---:|---:|---:|---:|---:|
|0|2112|468.14|53|0.0|0.765|
|0.1|2112|476.13|53|0.0|0.764|
|0.3|2112|475.99|53|0.0|0.774|
|0.5|2112|475.80|53|0.0|0.747|

## Decision
Lambda=0 improves new66 by 5.12 percentage points (71.43 to 66.31), but previous363 deteriorates from 72.30 to 75.21 and all429 from 72.16 to 73.82. No candidate meets the joint gate. Higher alignment weights improve acoustic and LM similarity without improving aggregate text CER. This is evidence that alignment metrics alone are not reliable substitutes for transcription quality, not proof that alignment is always harmful. Retain original 2A and all research checkpoints; no deployment, unfreezing or scale-up.
Next recommended: measure native CNVSRC CTC/Attention N-best oracle CER, then evaluate Qwen candidate reranking with separate development and untouched final evaluation. Do not auto-start. Actual silent articulation needs separate testing.
Artifacts: evaluation_diagnostics.json, alignment_metrics.json, *_eval.jsonl; previous a05 checkpoint wide1536-2a-20261222/control512_final.pt.

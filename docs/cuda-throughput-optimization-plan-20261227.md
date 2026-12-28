# CUDA throughput optimization (Max request 2026-12-27 17:58)

Measured RTX2080Ti sm75 at current Exp63 FP32 singleton train: 5 samples GPU utilization 76,75,70,76,75% (74.4% mean); VRAM 3447–3687/11264MiB; GPU65.5–66.6C; power104–122W. Ten-second observed progress3888→3984 (~9.6 samples/s, quantized log every16 steps). Host available ~11GiB, no swap. There is memory headroom, but occupancy alone is not a performance target. Do not overclock or change power/thermal protections, and do not alter remaining Exp63 A/B mid-experiment.

After Exp63 A/B + controlled evaluation, before starting next train, run dedicated workstation throughput pilot on same pinned fit-only indices/features/teacher and starting checkpoint. Use same 20 warmup+100 timed real updates or equivalent fixed number of processed examples, duration-stratified incl long clips and static, no dev/test. Measure wall samples/sec (CUDA synchronize only at measurement boundary), actual optimizer steps, tokens/frame count, loss/grad finite, parameter movement, peak allocated/reserved driver VRAM, temperature/host RAM. No model promotion based on smoke alone. Separate timing/data overhead from arithmetic.

1. FP32 singleton control existing settings, vs same objective with verified in-memory bounded prefetch and less frequent empty_cache/checkpoint audit. Never bypass feature/teacher provenance: hash upfront all selected files, check stat or hash on read, and validate before evaluation. Measure speed, exact loss/update tolerance for FP32 changes.
2. Turing supports FP16 Tensor Cores but not native BF16; test mixed precision autocast FP16 for frozen LM/visual computation, FP32 numerically sensitive loss/log_softmax, FP32 optimizer/master trainable weights and GradScaler with actual finite nonzero gradient updates. Inference/eval original FP32 for comparable CER. Reject nonfinite, OOM, unstable losses, silently skipped steps.
3. Bucketing variable-length input by length, true masked batching B=2,4 (possibly B=8 only after safe), correct padding and label masks, per-sample CE+KD and static weighting equivalent. Compare samples/sec and max memory; changing effective batch affects optimizer trajectory, so for quality comparisons require matched effective batch (e.g. singleton gradient accumulation control for batch2/4, equivalent numbers of samples and steps), do not compare raw steps per sec between batch sizes.
4. Aim peak allocated ~8–9 GiB, >=768MiB actual free, temperature below existing82C, no host swap or OOM; retain existing host RAM/disk guards, single GPU job. Best throughput stable configuration, not highest occupied VRAM. Use only matched next-experiment arms; keep precision as explicit config and evaluate actual final CER/true EOS/static. If batched training needs API changes, validate padding-mask isolation and equivalence with one batch vs independently computed examples before use.

Workstation download of raw training data may run simultaneously; log whether active for each timed comparison to avoid I/O confounding.

## Additional user-requested gradient accumulation + CER ablation (18:06)
Max explicitly requested performance **and recognition quality** comparison for gradient accumulation. Created separate `training/experiments/cuda_cif_query_accum_train.py` (does not modify running Exp63 worker/checkpoints) with configurable micro-batch=1 and `--grad-accum-steps 1|2|4|8`, sample-mean loss divided by actual group size (including incomplete tail), zero grad only at group start, clip/step once at boundary, checkpoint only complete groups with actual optimizer update count. FP32 baseline, optional Qwen-only mixed FP16 with GradScaler; CIF/count remain FP32. 3 CPU tests actually passed on workstation, including accumulated microbatch gradient/AdamW update equivalence to true batch, short tail handling and checkpoint boundaries. Full CUDA bench not yet run to avoid interrupting Exp63.

### Performance pilot
After Exp63 full validation, on isolated sibling run directory `$D/raw-face-20261225/cuda-accum-bench-20261227` run frozen same source/count/checkpoint, arm A or B selected before timing, `--phase bench --grad-accum-steps 1,2,4 --precision fp32` sequentially (20 warmup +100 timed, same 116 real/4 still order, 100/50/25 measured updates). Then compare Qwen-only FP16 with same accumulation; reject nonfinite/skipped steps or resource guards. Bench sample/s vs optimizer updates/s distinct, same 100 samples. This is not a CER experiment. Full masked true batch2/4 against microbatch1 accumulation2/4 of equal effective batch after correctness tests.

### Recognition quality ablation
Select strongest valid architecture following Exp63 evidence, not a losing run solely for benchmarking convenience; if no CIF gain, adapt accumulator to incumbent Exp61 B conventional bridge. Warm all arms from same checkpoint and same trainable parameters. Use identical 6336 processed samples (3072 fit real ×2 +192 still), same data order/objective/learning rate/precision/decoder; microbatch1, K=1,2,4: actual updates6336/3168/1584. Initial comparison isolates **effective batch/optimizer-step schedule as an intended joint effect**; not a pure effect of averaging separate from number of updates. If promising, supplement matched-update comparison with explicitly budgeted additional examples/epochs and equal effective batch genuine batched control. Verify final checkpoints/update count and run same-device fixed internal dev300+32+30, no test tuning or promotion on pilot. Report CER, speaker paired confidence intervals, actual EOS/static, throughput, peak VRAM, wall time, and retained candidate criterion (>=1pp gain with paired CI lower>0, static0, EOS non-worse, further fixed647 only after preregistered gate).

### 18:30–18:33 workstation update
Exp63 A/B each completed all 6336 updates, independently checked by evaluation supervisor. CUDA evaluation still running (97/362 at 18:32). No model result yet. Extended the isolated accumulation trainer to accept conventional Exp61 fixed interpolation architecture (strict historical checkpoint state dict, 3,285,888 trainable params, actual CPU finite forward/backward on workstation passed), preserving CIF arms separately. Exact 116 real+4 static benchmark selection now explicitly filters real rows. All new compute still on RTX2080Ti. Conditional benchmark supervisor PID8955 waits for verified Exp63 results, starts no GPU work during evaluation. If CIF gate passes, defer until its full confirmation; otherwise sequential conventional FP32 and Qwen-FP16 K1/K2/K4, 100 timed samples each after 20 warmup, no concurrent CUDA work. Record failures, no silent precision substitution, and raw download status. Quality comparison still required after timing, same exact 6336 samples/initial weights and actual optimizer step counts.

### 19:04 queued quality study
Added isolated quality supervisor and same-device evaluator/independent verifier. It waits for completed bench and verified negative CIF gate, then serial FP32 conventional warm-start K1/K2/K4 training with 6336 examples per arm, validates checkpoint hashes, identical non-K config and initial weights and exact update count, decodes all fixed 362 internal rows, independently recomputes normalized edits, static/EOS, paired speaker CIs and incumbent comparison. CPU validation of exact internal manifest (300 real/32 static/30 shuffled) passed on workstation. No new GPU jobs while Exp63 evaluates; if benchmark errors or CIF gate passes, supervisor defers/stops for review. Quality uses FP32 so precision changes cannot explain CER.

### 梯度累计性能预检（同一模型、同一100条计时样本，20条热身）

| 精度 | 微批×累计 | 样本/秒 | 100条耗时 | 峰值实际显存MiB | 计时更新步数 |
|---|---|---:|---:|---:|---:|
| FP32 | 1×1 | 11.29 | 8.86s | 3843 | 100 |
| FP32 | 1×2 | 11.20 | 8.93s | 3857 | 50 |
| FP32 | 1×4 | 11.33 | 8.83s | 3867 | 25 |
| Qwen-only FP16 autocast | 1×1 | 9.47 | 10.56s | 4733 | 100 |
| Qwen-only FP16 autocast | 1×2 | 9.62 | 10.40s | 4747 | 50 |
| Qwen-only FP16 autocast | 1×4 | 9.77 | 10.24s | 4775 | 25 |

六组初始SHA相同、所有有效更新及有限梯度核验。仅一次短样本实测，FP32累计对吞吐影响<1%；当前FP32原权重+autocast FP16方案比FP32慢约14–16%，实际显存反而增加，不能泛化为Turing原生FP16无收益。保持FP32进行6,336处理样本/组的CER消融（实际更新6,336/3,168/1,584）；识别效果尚未得出。

### Matched-effective-batch correctness gate
Current actual accumulation implementation deliberately averages **per-clip** CE and KD (EOS weight 2, real CE+0.3KD, still 0.5CE), not global token mean. Fixed clip exposure comparison intentionally confounds update frequency (K4 has one quarter the K1 optimizer steps); report both. Once current quality eval completes, use actual Qwen variable-length fit clips to compare true padded/masked batch4×accum1 against singleton×accum4 at equal effective batch. Length buckets; pre/post visual embedding sequences, labels and masks correctly aligned, EOS/static weights and per-clip mean unchanged. Disable dropout, compare unpadded logits, weighted CE/KD, gradients before clipping and one AdamW update with explicit tolerance; include mixed long/short and static plus partial tail. Only benchmark genuine batch1/2/4 if actual equivalence and memory guards pass, report both samples/sec and frames/target tokens/sec, peak driver and allocated/reserved. No general claim that FP16 is slower on Turing or that GPU validation utilization implies training utilization.

20:03: Gradient quality all K1/K2/K4 training complete, verified checkpoint metadata; internal evaluation running. Implemented batched visual bridge with per-clip length-dependent interpolation before padding, local-band+valid-key attention masks, safe padded query rows; Qwen right-padded context explicit masks/position IDs, only packed real target hidden states projected to vocab. Two actual CPU tests passed (mixed lengths singleton/batch outputs and gradients, label/logit position gathering). Isolated GPU true-batch probe queued after verified quality result. It compares real mixed-length three real + one still fit samples, exact loss/logits/gradient/AdamW update vs singleton accumulation before six true/accum K1/2/4 timing runs. Strict finite/VRAM/temperature and no other compute process, FP32 only; if score gate passes first defer for candidate confirmation. No actual CUDA batch results yet.

21:02: workstation stable uptime >25 min, CUDA supervisor resumed existing three trained arms' evaluation from 180/362 persisted records; true-batch supervisor waits for independently verified result. Swap 0, host available >70%, only one CUDA compute job. No retraining after reboot.

## 结论63补充：梯度累计未改善最终CER；真实Batch=4等价性通过

固定 FP32 RTX 2080 Ti，3072真实片段×2轮+192静态，共6336样本/组；同初始权重、CE+0.3KD、学习率2e-5、相同顺序及解码参数。开发集300真实/15说话人、13372字，另32静态、30乱序。与同设备原始候选51.57%比较；不同优化器更新次数是固定曝光量对照的变量，不是等更新次数实验。

| 方案 | 模型结构/Loss | 训练数据集/预算 | 评估指标 |
|---|---|---|---|
| A：K=1 | CNVSRC末4层已训练，冻结视觉及Qwen，仅常规桥 CE+0.3KD | 6336样本/6336次更新 | CER 52.9165%，7076错误，静态0/32，未EOS2/300 |
| B：K=2 | 同A，逐样本梯度累计2 | 同6336样本/3168次更新 | CER 53.2456%，7120错误；相对A恶化0.329pp，95%说话人配对CI跨0；未EOS1/300 |
| C：K=4 | 同A，逐样本梯度累计4 | 同6336样本/1584次更新 | CER 53.5971%，7167错误；相对A恶化0.681pp，CI跨0；未EOS2/300 |
| CUDA实际Batch4探针 | 4条不同长度（42/248/375/75帧）显式mask与位置、真实target token压缩；同单样本累计 | 仅一次真实梯度与AdamW更新 | ✅ 相对梯度误差0.00187%，更新误差0.1284%；最大logit误差0.000163，peak reserved5.41GiB |

结论：三组均未胜过同设备历史候选51.57%，不晋级。梯度累积在相同样本曝光预算下没有收益，不意味着所有学习率/更新预算下都无效。真实Batch4数学等价性验证通过，不能等同速度收益；测速第一组因温度84.19°C触发82°C保护而停止，待充分冷却后仅在原阈值内复测。不改变最高正式候选47.9017%与稳定基线53.5986%。

# Silence Speeker 长期研究目标：CER < 30%
2026-12-23 Max 定义“横向探索 / 纵向挖掘”的持续实验闭环。

## 目标及验收标准
- 纯视觉中文连续唇语识别；推理时不依赖麦克风、原始音频或真实文本；最终文本由 Qwen-ASR 的原生 LM head 自回归生成，不能把 CTC 辅助头结果当作最终结果。
- 主要开发集：现有固定495段真实视频（19730参考字），统一CER、整句准确、88乱序、64静态、截断、推理耗时；同一批数据上的消融严格控制变量。近期原2A复测 CER 72.07%，旧429 CER72.16%，静态0/64，12-23 13:00 已核验。
- 目标达成：纯视觉最终CER严格小于30%，并在预先锁定、从未用于训练或模型选择的额外中文验证片段上独立复验，报告不同说话人和句长表现；若不能得到更广泛的独立说话人或真实静音摄像头样本，不宣称已达到真实产品可用性。防止反复在固定开发集上调参造成误判。静态和乱序对照、生成截断、原音频识别回归单独报告。
- 计算环境：家中普通M3 Pro 36GB，优先本机可复现，AC、内存空闲≥25%、swap≤256MiB、磁盘可用>20GiB、无热警告；nice15、CPU线程≤2、串行、MPS无静默CPU回退；运行中不杀用户其它进程。超出本机预算、付费计算、需申请或限制数据授权、会破坏现有模型或需明显扩大权限的动作先告知。保存全部已有可恢复checkpoint、不自动替换实际输入法。

## 迭代循环
每完成一个具有可比性的新实验结果：
1. **归因**：验证完整样本ID和评价口径，比较历史最佳、配对控制组、不同数据子集；分解替换/删除/插入错误、输出截断、静态误报、乱序差异，判断视觉信息、时序匹配、adapter、训练目标还是Qwen解码瓶颈；不因小样本波动下结论。
2. **纵向挖掘**：在有可靠收益的路线保留基础模型与最小变量，做消融、增加有效样本、学习率/冻结策略、对齐与蒸馏目标、避免输出崩溃的训练或诊断。优先继承最佳checkpoint，不盲目随机重训；滚动记录负结果以避免重复。
3. **横向探索**：如纵向收益停滞或归因提示结构瓶颈，检索近期原始论文、官方代码与模型权重，重点中文连续VSR、视觉时序编码、音频教师蒸馏及多模态LM；核对发布日期、权重许可、数据语言、纯视觉能力、可迁移性、本机MPS与实际资源，区分论文指标与本机实测。不把非商业数据用于商业交付。
4. **下一轮训练计划**：写到项目docs，包含假设、结构、保留/冻结层、可训练参数、输入输出与loss、训练清单、超参、控制组、评价指标、停止条件与资源预算。选择最值得验证的1-3个变量，先小样本真实梯度和推理冒烟，再执行资源内的匹配对照。必要时安排下一轮独立实验。
5. **持续跟踪**：报告阶段性有意义的结果及下一轮计划，未变化不打扰；明确阻塞与可行替代方案。每轮完成在docs主结果中链接报告、记录实验状态与当前最优。目标被独立复验确认或用户明确停止时结束，若资源/许可等硬阻塞则暂停训练并报告，不捏造结果或无限重复不奏效方案。

当前实验：warm2a-logit-kd-20261223：原2A、增强视觉直接替换、CE、CE+0.1KD、CE+0.3KD，详见 [warm2a-logit-kd-plan.md](warm2a-logit-kd-plan.md)。

- [Chinese-LiPS 数据质量初检与扩大样本建议](dataset-quality-check-20261223.md)

- [下一轮 ViSpeR 后层微调与输出蒸馏（待当前轮完成）](visper-finetune-distill-plan.md)

- [原2A视觉增强与输出蒸馏实测：KD.3 CER 69.77%](warm2a-logit-kd-results.md)

- [零初始化门控时序Cross-Attention对照计划（ViSpeR之后）](gated-temporal-crossattention-plan.md)

- [ViSpeR后层微调结果：最佳99.84%，未超越69.77%](visper-finetune-distill-results.md)

- [门控时序对照：最佳69.52%，关闭残差后略优](gated-temporal-crossattention-results.md)

- [下一轮：等步数512 vs 2048说话人均衡训练](balanced-scale-2048-plan.md)

- [512 vs 2048 扩容对照：新最佳68.80%](balanced-scale-2048-results.md)
- [下一轮2048 vs 8192等步数扩容](balanced-scale-8192-plan.md)

- [2048 vs 8192 等步扩容实测：Control 67.07%，Expanded 68.23%](balanced-scale-8192-results.md)

- [CTC 拒答风险覆盖诊断：约10%覆盖时接受CER24.43%，语义仍不可靠](ctc-veto-risk-coverage-20261223.md)

- [同495真实音频原生Qwen CER1.28% vs 纯视频67.07%](native-audio-matched495-results.md)

- [消融24：最佳桥接基础上的视觉末层适配](late-vision-kd-plan.md)

- [消融24结果：末层适配67.44%，相对等步68.27%小幅收益，仍不及67.07%](late-vision-kd-results.md)

- [消融25：同说话人错配对比训练计划](same-speaker-contrast-plan.md)

- [消融25结果：同说话人错配监督67.77%，等步对照68.27%，未超越67.07%](same-speaker-contrast-results.md)

- [横向比较：CMLR中文原生模型固定开发集评估，先33段97.94%](cmlr-native-plan.md)

- [结论26：CMLR原生全量CER97.05%，未泛化至Chinese-LiPS](cmlr-native-results.md)

- [P0 同骨干视觉/Qwen错误归因](error-attribution-20261223.md)

- [P2 真实静默口型独立留出测试协议](silent-speech-holdout-protocol.md)

- [消融28：P1 匹配视觉CTC监督，末2层仅微弱收益，未超过67.07%](paired-visual-ctc-results.md)

- [消融29：CTC前缀评分辅助Qwen逐步解码计划](ctc-prefix-fusion-plan.md)

- [消融29结果 ✅：CTC Prefix Fusion 将纯视觉Qwen CER降至57.66%，新研究最佳](ctc-prefix-fusion-results.md)

- [消融30计划：KV缓存等价、beam批处理、终止质量控制](prefix-fusion-speed-eos-plan.md)

- 候选消融31（尚未启动）：[说话人不变视觉语音表示](speaker-invariant-visual-plan.md)，参考SIFLip，帧级有监督语义和说话人对抗是两项独立变量。

- [消融30结果 ✅：全量1941输出无差异，解码2.45倍提速，CER保持57.66%](prefix-fusion-speed-eos-plan.md)。后续优先消融31视觉表征的说话人泛化，默认资源守卫；不继承30单次放宽许可。

- [下一轮：复制音频Projector、独立视觉微调与软对齐/动态融合计划](projector-copy-and-soft-alignment-plan.md)

- [实验31结果：GRL无收益，视觉CTC A64.0144% vs C64.0891%，静态均0/32，锁定集未打开](speaker-invariant-visual-plan.md)

- [实验32最终：Projector可训练副本贪心109.20%→98.95%，但固定融合98.89%→99.90%，无净收益；下一轮诊断桥欠拟合](projector-copy-and-soft-alignment-plan.md)

- [实验33：桥接诊断，训练样本贪心也超过100%，欠拟合优先；下一轮直接从历史最佳隔离Projector](projector-copy-and-soft-alignment-plan.md#实验33欠拟合诊断结果1637)

- [实验34：直接从历史最优57.66%检查点隔离视觉Projector](historical-projector-ablation-plan.md)

### 2026-12-25 18:00 实验34
历史最佳原权重直接隔离独立Projector微调：固定495真实，A57.6584%→B57.6077%（少10错误、0.0507pp），贪心67.0705→68.1602%，真实未EOS 0→2，static均0/64。无实质收益、不晋级，基线仍57.6584%。下一步按冻结最佳做动态CTC/EOS对照；不继续Projector单独扫参。详细见 historical-projector-ablation-plan.md。

### 2026-12-25 18:03 实验35
固定冻结历史权重，视觉CTC置信度选择β=.1/.3，11说话人留一对照，57.6584→57.5418%，少23个编辑；静态0/64，真实EOS全，乱序未EOS82→72但CER更差。未经新独立验证、未达2pp，不晋级；简单clip级融合搜索不是CER<30的主突破口。候选oracle仍55.14%。下一轮应转向时序表示与可视发音单元监督。

### 2026-12-25 19:00 实验36
同31-A起点延续2080步，视觉字符CTC 63.4610%→63.3114%（300真13372字、32静态；少20编辑），微小收益，未晋级，不触发Qwen桥重训。近似音素/视素错误率78.99/65.22%，保留最终57.6584%，下一步扩大视觉训练样本量（相同步数2048重复vs4096独立样本）。

### 2026-12-25 19:51 实验37
视觉CTC固定4160步，2048真重复62.6533% vs 4096真62.3093%，少46编辑/0.3440pp，静态均0/32；未晋级，最终57.6584%不变。下一步优先预测长度自适应时序压缩，保留固定Qwen输出与资源守卫。

### 2026-12-25 20:10 全脸零样本预检（非最终Qwen模型）
同11人/405字、3静态，冻结Qwen2.5-VL纯视频嘴部与全脸CER均100%，全脸7/11返回“演讲者”，静态误发2/3；不能证明全脸训练无效。已实证HTTP206局部读取官方train.z01成员（fit speaker104，CRC和SHA核验），无需将68GB整包下载；下一步做配对重裁嘴预检、小规模合法fit全脸抽取、独立下半脸分支消融，最终仍Qwen3-ASR。详见 full-face-visual-plan.md。

### 2026-12-25 21:00: full-face pilot extraction
Verified 117 matching training FACE clips across 16 fit speakers (12 at cap eight), 21.4 minutes / 93.5 MiB retained, from 64 bounded 8 MiB HTTP Range windows. Zero dev/locked/validation overlap. See [full-face visual plan](full-face-visual-plan.md). No new end-to-end CER; best remains 57.6584%. Raw→mouth preprocessing parity is the next diagnostic; avoid starting heavy work while the user's Xcode archive export is active.

### Exp38 (21:34)
Runtime raw-to-mouth re-crop parity completed. 99.71% tracking; matched frozen historical visual CTC 62.7160%→58.2716%, static0/3 both. Preliminary 11-speaker/405-char diagnostic; global final CER remains 57.6584%. Next prioritize paired raw-vs-official crop on fixed 495 with unchanged historical Qwen/CTC fusion and same controls; start bounded subset or feature-cache parity to limit resources, then true face+mouth fusion train-only pilot if justified.

### Exp39 (21:34, started)
Fixed historical647 source manifest, all495 real FACE IDs pair; all non-synthetic controls share these sources, three synthetic static fixtures unchanged. CPU crop parity running under launchd; validate coverage and arrays, then frozen enhanced features/CTC+original Qwen3-ASR decoder β=.3, no training or ref-dependent alignment. See full-face-visual-plan.md.

22:00 Exp39 495/495 crop parity verified; 99.6913% tracking, 460 fully tracked. Frozen CNVSRC official-smoke features exact 15/15, starts raw feature cache, then independent CPU verification and Qwen β=.3 decoding. No new final CER yet.

22:05 Exp39 647 visual feature pairs verification passed, official control15 exact. CTC 61.9919→58.7734% on fixed495, static0/64 both, 3 recrop static missing first frames. Final Qwen frozen β=.3 decoding started; historical 57.6584% remains the best until verified.

### Exp39 final (23:01)
✅ New historical fixed495 pure-visual Qwen final CER **53.5986%** (10,575/19,730), previously57.6584%, −4.0598pp, 11/11 speakers improve; static0/64, trueEOS495/495. Current gap to <30 is 23.5986pp; independent holdout still required, no deployment. Recrop changes input only, not network or output weights. Use this preprocessing path as research candidate for next matched work. See full-face-visual-plan.md for controls and limitations.

23:33 Exp40 begun, all117 fit motion clips 100% valid (32119 frames); fixed 90 real+12 still fit /27+4 component-dev by speaker, 133 feature caches verified. Frozen original Qwen pipeline, zero-init visual residual, A mouth-only vs B +64dim causal jaw/cheek motion, identical two-epoch budget and CE+CTC. A real gradient smoke passed, serial B and training. Component-dev not independent historical backbone; final Qwen best still53.5986%.

### 2026-12-26 00:01 Exp40 final
No motion-specific benefit: 27 component-dev clips 1117 chars; Base65.0850, mouth-only A64.5479, additional lower-face B64.8165%; +0.2686pp vs A with same training. Static0/4 all. Research best historical495 unchanged53.5986%. Next CTC-guided monotonic time resampling at fixed bridge length (CIF inspiration) against same recrop input and unchanged Qwen final output; not true CIF training and no target length/reference use.

00:03 Exp41 started, fixed49 pilot CTC nonblank-guided .35 density mix vs uniform temporal resampling at identical historical length, frozen Exp39 recrop and native Qwen output, no training or reference-length use. Pilot qualification only ≥2pp + static/EOS non-regression, then full647. See ctc-guided-temporal-warp-plan.md.

00:30 Exp41 FINAL, fixed49 verified. Matched33 true CER51.8225→51.3471%, only0.4754pp; static0/8, EOS33/33 both. No promotion or full sweep. Historical fixed495 research best53.5986%. Next check whether Qwen top16 candidate pruning limits visual evidence: add a small number of exact CTC-prefix-supported single-character Qwen tokens using their true Qwen log probabilities, keep unchanged final Qwen token output and other decoder settings. This is distinct from beta sweeps or length warp.

00:33 Exp42 launched: original Qwen top16 + up to8 exact CTC-prefix-supported single-character Qwen token proposals, same real Qwen logP and fusion β=.3/beam4; no training, fixed49 pilot with exact original output replay, full only if >=2pp/no static or EOS regression. Mathematical DP mass test and prior CTC/beam tests passed. See ctc-proposal-expansion-plan.md.

01:00 Exp42 FINAL: top16+CTC-proposed8 worsens fixed33 CER51.8225→52.2979%, 0 improved/2 worse/31 same, extra55,224 proposals; no full run/promotion. Current full495 best53.5986%. Move from hand-designed decoding to learnable bounded monotonic latent time redistribution with reference-free inference, warm-start historical bridge.

01:03 Exp43 prepared learnable bounded density head with exact zero-init uniform control. Fit-only historical caches:512 real/144 speakers,16 static,2 epochs1088 updates, CE+.3KD+.02 density regularizer; frozen historical bridge and Qwen, fixed time token length, same49 pilot, no target length input. See learned-time-density-plan.md.

02:00 Exp43 FINAL, learned fixed-length density did not reach 2pp (51.8225→51.1094%, 33 true matched). Next isolate training/inference crop distribution mismatch: same fit-only paired raw re-crop vs official mouth crops, warm-start historical bridge, same CE/steps/seed, final Qwen output, evaluate raw recrop pilot; no training on official val. Exp39 strong input-preprocessing gain motivates matched domain adaptation instead of more fixed-length warps.

02:03 Exp44: same fit-only 117 paired raw mouth vs official crop clips,16 static; warm-start historical bridge A/B CE same266 updates, frozen CNVSRC/CTC/Qwen, runtime-recrop pilot49 both. This isolates training domain from previous inference recrop gain. All16 are Exp31 fit, Exp40 component-dev reused only as part of this fit pool; don't claim independent component-dev. See crop-domain-ablation-plan.md.

- 2026-12-26 02:24: Exp44 pilot verified A50.2377%, B48.3360% vs base51.8225% (33 paired real, 1262 chars); B qualifies. Full paired 647 evaluation underway, A then B; historical best 53.5986% remains unchanged pending full verification.

- 04:00 Exp44 full verified: base53.5986%, A53.3502%, B53.5783%; neither promoted, true EOS regressions 2/1. Stop crop sweep.

- Exp45 planned: controlled visual augmentation vs clean CTC, last block+head on 512 fit-only+16 static, 528 steps each; 300+32 dev. Qwen final unchanged until verified.

- 04:30 Exp45 verified A62.4738% vs B62.5411% visual CTC, negative; no promotion. Historical final Qwen 53.5986% unchanged.

- 04:32 Exp46 variable-length CIF-style visual integration planned: 50,817 params, same Exp43 fit-only budget, predicted token count and quantity supervision; strict pilot/full gates.

- 05:00 Exp46 pilot verified 51.8225%→50.9509%, token median ratio .8387; no promotion/full. Stop temporal compression sweeps. Historical 495 CER53.5986%.

- 05:03 Exp47 official test audit: 42 raw face clips (2 per each 21 test speakers), 3866 reserved; frozen Exp39, exact bounded download. All original validation IDs used in historical pilot, thus not untouched.

- 05:30 Exp47 official test42 frozen audit CTC61.2403% Qwen54.0250%; 21 speakers disjoint from train/val, 3866 reserved. No tuning on test. Historical495 best53.5986%.

- 05:32 Exp48 diagnosis: same frozen Exp39, top1 and nondeployable N-best oracle w4 vs w12, 99 paired validation+16 controls. Prioritize ranking only if ≥8pp oracle headroom. No official test tuning.

- 06:00 Exp48 verified pilot: w4 54.4670%, w12 52.2589% on 99 real (2.2081pp gain), oracle49.9492% (4.5178pp gap vs w4, below 8pp). Median 4.112→8.057s, true EOS99/99 and static0/8 both. Full fixed647 w12 vs verified Exp39 w4 required before promotion, no test tuning. Skip additional ranking training for now.

- 08:00 Exp48 full verified: w4 53.5986→w12 52.3163% (1.2823pp), 2 real non-EOS, med3.734→7.982s; oracle49.7922%. Not promoted. Stop beam/ranking sweeps.

- 08:03 Exp49 plan: discrete audio-native units CTC auxiliary from existing fit-only paired audio feature caches; avoid hard frame alignment and repeated beam sweeps. 512 fit and 16 static, 528 steps/arm. See audio-unit-ctc-plan.md.

- 08:04 Exp49 512/512 audio unit label verification passed, all64 clusters, 144 fit speakers. A/B true gradient smoke passed, serial training launched.

- 08:30 Exp49 verified units CTC auxiliary 62.3691→62.2121% (0.1570pp) visual CTC, both static0/32, not promoted. No further loss sweeps.

- 08:32 Exp50: 4096 fresh fit-only clips relative to Exp37B known training, balanced across145 speakers; staged 2080+2080 fresh steps with independent300 dev checks. Strict guard and last-block training. See visual-long-scale-plan.md.

- 08:55 Exp50 A verified 62.1822% vs62.3093% (+0.1271pp), static0/32. B continuation started; no new final Qwen result.

- 09:02 Astra 6.2 全实验复盘：优先Exp50B后做Exp39/候选视觉+配套CTC四格诊断；规模化同ID原始重裁视觉端训练；真像素下半脸双路。完整计划 docs/astra-research-review-20261226.md。

- 09:05 Max approved Exp51–53. Execution manifest fixed for Exp51 before seeing B result; feature, crossed decoder and independent verification scripts compiled. Exp52/53 bounded acquisition and fairness plans saved in docs/exp51-53-execution-plan.md.

- 09:10 Exp50B final verified: 61.9877% vs62.3093% starting point, 0.3216pp, static0/32; no promotion. Exp51 four-way diagnostic begun.

- 09:30 Exp51 four-way verified A51.8225 B50.0792 C53.0903 D51.9017%. B only +1.7433pp, CI crosses zero; no promotion. Exp52 bounded raw fit range collection launched.

2026-12-26 10:31 Exp52 source pool verified: 512/512 8MiB network windows (4GiB cap), 1,165 new clips / 106 fit speakers; combined with prior 117 = 1,282 distinct clips / 110 fit speakers, 978,395,238 bytes retained. Independently verified all file SHA/CRC, ffprobe and official training metadata/text/processed IDs, no dev/locked/val overlap. Combined manifest SHA 1ffab30888dce2277bda3a77e2e4f63f32579adebd816a8fa2c29eaf7ce04f73. Raw range worker exited 0 and archived. CPU guarded scale_fit_recrop started; verify_scale_fit_recrop.py checks complete paired cache, masks, causal grid, duration delta, and shared eligibility (>=98% tracking, absolute duration delta <=150ms), before any model inference or training. Both arms will use identical eligible sample IDs. No new CER yet.

2026-12-26 11:03 Exp52 paired recrop verification finished: 1,282 clips/110 fit speakers, 329432/329433 tracked frames, 1,281 fully tracked clips; all 1,282 eligible at the preregistered >=98% and <=150ms thresholds. Raw-minus-official duration range -86.7 to -53.3ms. Matched training manifest 1a15854718ac57cb6d8776db79509f9bb8ffcea4a6ec392ae50bb0c94aed0a3f; same 1282 real+32 first-frame still, 1314 steps per arm, same seed and min(raw,official) frame grid for training only, no CTC-infeasible exclusions. Start from exact Exp39 enhanced CNVSRC and native CTC; last block and CTC head trainable (5e-6/2e-5, AdamW, clip1, explicit CPU CTC), frozen remaining encoder & Qwen, no alignment or audio. Both use the same 495 raw-recrops (19730 chars) and 58 verified real-pixel still controls; 6 still controls without suitable tracked first frames omitted from both component evaluations, not counted as negatives; preserve the full historical 64 for eventual end-to-end comparison with placeholders explicitly labeled. Serial guarded runner local.liplark.scale-recrop-ctc launched, A real/still gradient smoke passed. CTC paired verification with speaker bootstrap CIs; no promotion solely on intermediate CER. If B >=2pp vs A and static0, proceed to fixed end-to-end Qwen A/B pilot, full495 only if justified with no static/EOS regression; original audio/LM unchanged.

## 结论52：重裁域扩大训练仅有小幅视觉收益，不晋级

固定Exp39增强视觉编码器和原生字符CTC头作为共同起点；1282条/110位fit说话人，同源全脸与官方口型配对，329432/329433跟踪帧通过，训练1282真实+32静态，1314步/组、最后1层14.2M及CTC头、LR5e-6/2e-5，原音频/Qwen未动。两组相同495重裁开发片段19730字、58真实有效静态（6条不具备可靠首帧同排除）。这是中间视觉CTC，不是最终Qwen CER。

| 方案 | 模型结构/Loss | 训练数据集/预算 | 评估指标 |
| --- | --- | --- | --- |
| Exp39历史视觉基线 | 增强CNVSRC+原生字符CTC | 既有权重，不新增训练 | 58.7734% CTC（11596/19730） |
| A 原官方裁剪 | 相同视觉最后一层+CTC微调 | 1282+32，1314步，同时间网格 | 58.5960%（11561/19730），宏58.7388%，静态0/58 |
| B 全脸校正后重裁 | 同A，只改变训练视频裁剪 | 同A | 58.3933%（11521/19730），宏58.5268%，静态0/58 |

B相对A少40编辑、改善0.2027pp（说话人聚类bootstrap 95%区间0.0670–0.3450pp），97条改善、61条退化、337条持平，两组整句正确均0。相对历史CTC改善0.3801pp，远小于预定2pp门槛，不晋级或宣称最终CER下降。现有53.5986%最终Qwen基线保持。扩大重裁域已覆盖110位说话人，下一轮测试真正全脸下半脸像素时序，而非再次调整裁剪或小损失。

2026-12-26 11:32 Exp53 bounded complementary lower-face pixel cache launched (local.liplark.lower-face-pixels). 1282 fit + 495 unique historical dev clips; never train on dev/locked/test. Fixed 6 eye/nose affine (no lip/chin stabilization) on canonical 150px square x55/y81, output 96x96. Constant mask x20:76 y32:72, all lip landmarks must lie inside with 2px margin; failed observations stored as zero with explicit validity, no model-dependent selection. Match existing raw25Hz source time and mouth cache; verify_lower_face_pixels independently validates SHA, CRC, mask, grids, provenance, coverage. Training eligibility only >=98% second-stream tracking; evaluation keeps all fixed495, including missing validation tracking (zero residual when unavailable). Use same fit IDs and 32 still controls when possible. Main Exp39 mouth encoder/native CTC/bridge frozen initially. Capacity-matched auxiliary pixel temporal branch: A downsample/resize same mouth to96 and compute adjacent-frame differences; B same spatial/temporal CNN on masked lower-face pixels; common valid-mask and same seed, steps, losses. Both project to 768-dimensional zero-initialized residual added to unchanged mouth sequence (initially exact baseline); signed frame differences rather than appearance to reduce static identity, zero out invalid pair deltas, no residual for static or invalid. Evaluate aligned B vs zero/shuffled B to determine synchronous visual contribution; keep original mouth features for static/shuffle control and Qwen output. Train char CTC through frozen native head, actual branch gradients and update checks, no audio/LM updates. Independent dev495 CTC and 58 genuine still controls, paired speaker bootstrap and eventual Qwen pilot/full with original bridge/head only if useful. If second-stream coverage much lower than expected, diagnose geometry using fixed masks/quality before training; do not loosen gates using score.

2026-12-26 12:31 Exp53 pixel caches independently verified: 1282 fit (329340/329433 valid frames, 99.9718%), 495 dev (119174/119551, 99.6847%), no dev filtering, 1277 fit clips/110 speakers at >=98% tracking, 5 rejected equally; fixed cache summary SHA c3b931848eb81928cd669a5487205b3be974fa02cb891cb6b6dbc0781f7e2aaf, eligible SHA d534f61e3289adf3e0cde289d15bf77c6c3e7d158768b041f9a206b4a6cf835d. Training manifest 0cb84270f621bfd029d342ab971db2106aa8ad8e50ea1c0f16fa6961a0c23bdc, 1277 updates+32 strict static zero-residual checks per arm. Both same 278752 trainable auxiliary parameters, frozen Exp39 vision/native CTC, AdamW3e-4 and 0.02 residual L2, no audio/Qwen training. A resized mouth delta vs B masked lower-face delta, matched valid-frame gating; zero-init residual ensures unchanged baseline. A smoke projection and CNN update passed; serial local.liplark.lower-face-pixel-ctc launched. Evaluate paired 495/19730 and 58 real still, exact zero-baseline reproduction, B temporal shuffle vs aligned. No final CER yet.

- 2026-12-26 13:01 Exp53 verified: native CTC zero58.7734, mouth residual58.8951, masked lower-face residual58.9255, shuffled58.9255, static0/58; no promotion. Historical Qwen53.5986 unchanged.

- 2026-12-26 13:03 Exp54 plan: frozen CNVSRC layer4/8/12 matched CTC probes, identical randomly initialized normalized linear heads, 1282 fit +32 static x2 epochs, 2628 head updates, shared backbone forward, dev495+58; see docs/exp54-layer-probe-plan.md.

- 2026-12-26 13:31 Exp54 verified matched linear probes L4 95.5499%, L8 90.1571%, L12 64.2930%, native58.7734%, static0/58; no middle-layer candidate. End-to-end53.5986% unchanged.

- 2026-12-26 13:33 Exp55 teacher confidence audit 512 fit clips, 11356 nonEOS labels, top1 reference85.64%, 12.44% p_ref lower bound<.2; matched uniform vs token-confidence KD warm bridge training launched. See docs/exp55-teacher-confidence-plan.md.

- 2026-12-26 14:01 Exp55 final pilot historical51.8225%, uniform50.8716%, confidence51.9017%; no gate, final495 best53.5986%.

- 2026-12-26 14:03 Exp56 query-resampler local/global started: matched 131072 added params, same 1088 uniform KD training as Exp55A, exact warm zero-correction anchor and actual gradients. docs/exp56-query-resampler-plan.md.

- 2026-12-26 14:33 Exp56 final pilot 51.8225 historical, 50.8716 A, 51.6640 L, 51.9017 G, disabled51.5848/51.5055. No candidate.

- 2026-12-26 14:34 Exp57 strong checkpoint fit-seen vs same-speaker unseen vs official dev 55 triplets, no training, feature extraction started. docs/exp57-domain-diagnostic-plan.md.

- 2026-12-26 15:01 Exp57 verified: A/B/C CTC56.81/58.23/59.91%, Qwen42.47/50.11/53.04%; paired B-A Qwen7.64pp CI[-.25,15.35], diagnostic no promotion.

- 2026-12-26 15:03 Exp58 existing 8192 vs 2048 frozen bridge weights, same raw-crop and prefix fusion; no training, fixed49 pilot, docs/exp58-scale-bridge-replay-plan.md.

- 2026-12-26 17:30 Exp58 full verified: 53.5986→50.7349% (2.8637pp CI[1.7375,3.8772]); 240 improved/154 worse/101 tie, 9/11 speakers. 2 real noEOS vs0; static0/64 both. No promotion; priority diverse fit-only multi-epoch bridge training. See docs/exp58-scale-bridge-replay-plan.md.

- 2026-12-26 17:34 Exp59: fit-only cached manifest independently audited 6144 real +24 still /144 speakers; 9d2f4ece090dd00bdf7c5ed251b23e9860c0262fe84910bea79f2d1d12b924e8. A 3072×4 vs B 6144×2, both 12672 updates incl 384 static, expanded warm common. A smoke passed on MPS, serial A train started, Swap0. See docs/exp59-bridge-multiepoch-plan.md.

- 2026-12-26 23:01 Exp59 full verified: Exp39 53.5986%, expanded 50.7349%, A52.0628%, B50.1977%. B vs A 1.8652pp CI[0.5597,2.9736], vs expanded .5373pp CI[-.4713,1.5829]; 4 real noEOS vs historical0, no promotion. See docs/exp59-bridge-multiepoch-plan.md; next deep specialist visual training with substantial data budget, no further micro bridge sweeps.

- 2026-12-26 23:22 Exp60 independently verified train inventory 20480/145/59.09h, manifest e8924d734951aff80b7cd55cc13e57d9792ab630a34ec21fee79cb3ff0855b6e. Astra6.2 audit and research roadmap docs/astra-research-review-20261226.md. Exp59B errors S8207 D1350 I347 (only535 same guessed syllable,7543 different); prioritize native visual representation. Next bounded smoke and matched deep vision train; no full train yet.

- 2026-12-26 23:34 Exp60 smoke verified (A/B100 steps, resume50, actual updates, peak2.90/3.89GiB, Swap0); full A train started, 41472 updates per arm, serial. docs/exp60-deep-visual-scale-plan.md.

2026-12-27 Exp60 B passed specialist visual gate: 55.7223% native visual CTC vs 58.7734% same recrop baseline, all 11 dev speakers improved; 4 blocks > 1 block. Next: matched adapter transfer and fixed647 Qwen result. Final Qwen stable baseline remains 53.5986%, best unqualified dev 50.1977%.

2026-12-27 15:30 Exp61 full verified: new vision + matched adapter 47.9017% vs matched old50.1977% (2.296pp CI[.823,3.729]), stable53.5986% (5.697pp CI[4.456,7.069]); three real noEOS, static0/64, no promotion. See exp61 plan/results.

2026-12-27 15:32 Exp62 plan registered: repetition-aware true EOS diagnostic on separate internal dev300+32; Exp63 matched genuine CIF-query bridge next. Exp62 preflight verified split and ZIP metadata before feature extraction. See docs/exp62-repetition-grounding-plan.md.

2026-12-27 17:01 Exp62 verified: 300 internal real CER51.5704→51.3760, repeated excess91→24, unfinished2→2, static0/32; EOS gate false, no official transfer. Exp63 genuine CIF-query next.

2026-12-27 17:04 Exp63 CIF-query registered; common fit-only count prior and A/B equal 6336-step training, serial. docs/exp63-cif-query-bridge-plan.md.

2026-12-27 17:19 Astra6.2 audit (6.3 unsupported): official crop for Exp60/61 fit vs full-face-derived mouth for dev is an unresolved domain issue; Exp64 paired cross-domain diagnosis then matched same-clip last4 training, FLARE masked-unit next. See docs/astra-research-review-20261227.md and docs/exp64-paired-crop-domain-plan.md. All new compute on user-authorized RTX2080Ti workstation; existing Exp63 A/B Mac matched training finishes there, evaluation/new jobs CUDA.

2026-12-27 17:51: Exp63 Mac resource guard stopped A4160/6336, swap929.62MiB; partial preserved; restart A/B both FP32 CUDA on workstation same initialization, exact fit/teacher bytes independently verified. All later compute CUDA; raw train volumes download started.

- 2026-12-27 19:30 Exp63 verified: same-device internal incumbent/A/B 51.5704/53.6569/53.7018%; B vs A −0.0449pp CI[−.7294,.6808], vs incumbent −2.1313pp; no gate. Gradient accumulation bench all six passed FP32 K1/2/4 11.29/11.20/11.33 samples/s, Qwen-only FP16 9.47/9.62/9.77; actual quality comparison FP32 K1/2/4 on workstation started, 6336 examples each. Raw train six volumes verified (48GiB).

### 2026-12-27 22:17 存储分离

已按 Max 指定的布局迁移 MBP 与工作站本地实验；`data/` 完整忽略，原始文件保持官方命名，训练权重与日志分离，旧实验的 SHA 和清单保留。最新路径及兼容入口见 [训练目录](../training/README.md)。工作站 NAS 共享迁移期间，使用本地 SSD 已校验副本与独立项目产物，未中止用户已有 NAS 复制；Q/T/Exp64 已恢复断点。外部模型 NAS 共享在原有复制结束且挂载稳定后再完成。

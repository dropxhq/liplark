# 候选消融31：说话人不变的视觉语音表示（2026-12-25 00:00）
状态：研究计划，未训练、未下载新权重，不影响实验29或30。最终输出仍由冻结 Qwen3-ASR 0.6B 生成，CTC prefix β=.3 仅辅助。现有研究最佳57.6584%。

## 证据与横向探索
- [SIFLip，Learning Speaker-Invariant Visual Features for Lipreading（2025-06）](https://arxiv.org/html/2506.07572v1)，§3、表2：中文CMLR已见/未见说话人CER分别为基线28.52/47.86%，帧级文本监督分支21.49/33.13%，说话人对抗分支26.22/39.02%，组合20.55/32.16%。它不是简单增大模型：利用音频-文本强制对齐生成训练用帧标签，以语义目标约束视觉特征，再通过梯度反转抑制与内容无关的说话人信息。原论文中文采用拼音到汉字的级联seq2seq，输入ROI与本项目不同，指标不能直接搬到Chinese-LiPS。未核验官方可下载权重和代码授权，不直接移植其代码或权重。
- [AVSRBench，2026-09](https://arxiv.org/html/2609.10366v1)，表VIII 对齐语句、时长与性别后Auto-AVSR纯视觉专业唇读者/普通志愿者 WER 26.22/43.15，Llama-AVSR 43.90/87.95；表VII中适度角度变化小于3pp，极端侧脸另论。说明说话方式、跨域比通用大模型更大更关键；英文WER不是中文CER。
- [Target speaker lipreading（2025）](https://arxiv.org/html/2502.05758) 表4–5：ChatCLR特定说话人方案的评估CER77.3%，视觉整脸与嘴区互补。适合未来个性化，但本任务P2真实静默录制仍暂停，现有Chinese-LiPS仅嘴区，暂缓个人适配和整脸模型。
- 对齐候选：[Qwen3-ForcedAligner-0.6B 官方HF模型页](https://huggingface.co/Qwen/Qwen3-ForcedAligner-0.6B-hf)、[上游接口文档](https://github.com/QwenLM/Qwen3-ASR)。支持中文字符/词的开始及结束时间，但[上游 issue #197](https://github.com/QwenLM/Qwen3-ASR/issues/197) 报告零时长问题；不是已证实本地故障，必须先测覆盖、单调、有效时长和音视频实际偏移。音频只在本地训练监督预处理阶段使用，不能在推理阶段要求麦克风；许可、权重和MPS接口需核验后再下载运行，未获得商用数据授权。

## 为什么值得区别于已跑实验
现有495真实片段三头共同错误44.76%，其中最差3人贡献40.86%。原8192等步只训练冻结视觉后的Adapter，反而较2048重复恶化1.16pp；原拼音辅助CTC把字符序列作为无时间标签的CTC辅助，降低SER未改善CER；此前同说话人错配对比只给Adapter句级监督，局部0.50pp且未超历史；28解冻视觉末2层无额外细粒度时间/说话人监督，收益仅0.13pp。31需直接验证视觉侧时刻定位及说话人不变性，而非重复旧对齐或同样训练方案。

## 预先定义 P0（先低成本且可解释）
1. 只使用现有Chinese-LiPS原始train 175人。独立实验内划分按说话人固定seed，开发/锁定说话人从不参与本轮任何训练/采样/早停选择。不能直接从已用全部训练说话人的增强CNVSRC权重开始后，把拆分的说话人称为未见。优先使用原始官方预训练视觉checkpoint，从相同起点重训本实验视觉CTC与桥；上游预训练是否重合未核验，标注为本轮微调说话人隔离而非全生命周期未见。若不能排除历史/官方数据泄漏，保留基于原val的独立锁定片段，但不将已反复使用495开发集称为测试集。
2. 用现有CNVSRC原生CTC和末2层冻结/解冻策略、相同顺序与记录。先以原始 train 内固定跨说话人的64个音频+文本对做本地对齐预检，仅评估时间标签完整性、文本一致、量化到25fps后的有效标签覆盖、零长度、时长异常、人工抽查同步（声画差≠同步误差），不产生新评测CER。参考长度极短、重叠、越界、零长度标签显式mask，不强行补时间。至少95%训练字符有效、有不少于90%样本通过必要条件，人工抽查否则转向MFA或带置信度的软标签，不做硬标注训练。避免多字符/重复字符的错误负例。
3. 用少量本轮训练集样本检查同一骨干下说话人线性探针与CTC任务的梯度；没有训练收益前不需要大规模模型。探针只预测数据集中的匿名说话人类别，训练诊断用，不保存识别个人的服务。必须评估内容/话题混杂；说话人准确率只作诊断，低准确率不保证内容保留。

## P1 单变量受控消融
共用同一个官方视觉起点、同一个实际样本集合（固定2048真实+32独立静态；均衡抽样固定，不根据495结果选择说话人）、同一更新步数/学习率/实际数据顺序、同静态blank权重与同一末2层+CTC head训练；只在视觉侧增加可去除的训练模块：
- A：字符CTC基线，CE/KD桥先不变。
- B：A+时序语义辅助（对本地对齐可靠的汉字或无声调音节做mask-aware帧级CE/多正样本对比；针对相同标签重复，不能把同类帧一概当负例）。先CE单独；对比作为后续变量，不能同时改损失。
- C：A+说话人对抗（对[T,768]有效帧做均值/方差池化 -> 768*2 -> 256 -> n_train_speakers；GRL仅反转encoder方向，classifier方向正常；从小λ渐进，明确固定单一λ，先对比A+C，监控CTC与梯度，不大范围扫系数）。
- D 仅B/C各自有明确收益才组合。若资源不支持多臂，先A/B，后C；所有阶段串行。P0不通过则B延期，优先A/C或继续对齐核验。
- 视觉CTC改善后用完全相同 CE+.3 audio logit KD（冻Qwen、冻audio）重新训练各臂Adapter，最后使用同Qwen beam/CTC prefix β=.3，不把原生CTC头作为最终输出。在统一内部开发集选择，使用从未被本轮调参使用的锁定说话人/片段一次验证；495真实/88乱序/64静态用于历史可比但不是独立验收。数据集不得上传或商用。

## 晋级门槛
native CTC和Qwen融合均比较A、以及历史57.6584；以开发集固定且配对评测、报告宏平均及最差四分位CER和三头共同错误、静态误出0/64、EOS行为、时延和各说话人差异；至少比同预算A减2pp、历史开发集不恶化，确认独立锁定集不退化后再考虑扩大训练。目标30%仍需真正静默独立测试（P2未授权恢复）。非因果差异不可作为按质量删除样本依据。
资源同前：AC、free≥25%、Swap≤256MiB、disk>20GiB、串行nice15、MPS no fallback，实验30优先。本轮00:00 Swap2956.69MiB/free61%，不运行模型。

## 00:30 数据清单及时间标签校验就绪（未运行模型）
- `training/datasets/speaker_invariant_manifest.py` 使用固定SHA256排序的seed，只读原训练/验证CSV和训练ZIP中央目录。训练源175人/30341条切分145 fit、15 dev、15 locked，原11位官方val全部不与其重合。从fit均衡选2048条（85726字）+32种静态来源，dev与locked各300条（13372/12790字）+各32独立静态来源；全部2744个ID唯一、音视频文件存在、source text hash保留。静态来源保留源文本哈希用于身份检查，生成静态时监督文本必须为空，不得使用源文本。对齐预检64条/64人来自fit子集。清单仅本机，重复生成字节一致，SHA256 d5d399406ceb02eff4dda11c3f87427084b03d5b571d3f4ee37903d2d2193f85，`qwen-asr-vision/speaker-invariant-20261225/manifest.json`。锁定集不读真实预测、不选阈值，等内部开发完成后一次性验收；已知上游预训练重叠未知。
- `training/datasets/alignment_labels.py` 输入训练 transcript、时间戳区间及真实视频帧数/fps、音频时长；仅对文本一致、单字符、有效正时长、无冲突、时间边界内、实际存在帧中心的区间赋标签，空静止区间/零时长/重叠/越界/多字符不确定区间一律mask，重复汉字按独立区间处理，不编造时间。5项纯CPU测试通过；真实64段对齐结果尚未产生，实际AV同步仍需单独核验。
- Swap2884.69MiB/free61%、AC、磁盘39GiB、无热警。未加载模型、未下载、未启动训练；实验30仍优先。

## 01:00 训练辅助损失的轻量梯度验证
- `training/experiments/speaker_invariant_losses.py` 实现训练专用GRL、mask-aware时序均值/标准差池化、匿名训练speaker分类器、可靠帧CE；真实有效帧参与speaker分支，静态/全padding不进入该分支；帧CE无有效标签时返回可微零，不扰动基础CTC。所有辅助头均不进入最终Qwen推理。
- `tests/test_speaker_invariant_losses.py` 4/4微型CPU合成测试通过（GRL核验encoder梯度反向×λ、分类头梯度保持正常；padding NaN屏蔽、空帧CE零梯度、正常帧CE），没有加载任何预训练模型，无GPU训练、无新CER。实际训练、真实音频对齐、端到端梯度和泛化收益仍未验证。
- 资源01:00 Swap2884.69MiB/free60%、AC、磁盘40GiB、无热警，实验30/31正式验证仍等待安全门槛。

## 2026-12-25 12:03 进入消融31准备
消融30已完成全量等价验证，CER保持57.6584%，最佳β.3解码中位3.871秒。回到视觉表征研究。确认官方HF模型页面Apache-2.0、固定revision c07281df297b9905d24a508279258cccf987a064，权重1,835,545,960字节，总下载约1.85GB；本机现有资源Swap0/free81%/disk44GiB/AC/无热告警。启动低优先级单worker官方权重下载，独立目录 `speaker-invariant-20261225/aligner-model` ，不传数据、不加载模型、不训练。下载后核对全部文件和官方权重SHA，验证本地transformers兼容性，严格默认资源守卫；先做64段训练说话人强制对齐预检。30受控Swap许可不继承。

12:09 下载exit0，7个文件严格核对固定revision及官方blob SHA/LFS SHA256（含1.835GB权重）；`aligner-verified.json`记录，专属launchd已卸载归档。使用项目.venv的Torch2.16.0与现有qwen25vl-verify库Transformers5.27.1（仅sys.path尾部追加，不改主依赖）离线加载config/processor成功，Qwen3ASRForTokenClassification、prepare_forced_aligner_inputs/decode_forced_alignment均存在、MPS available；尚未加载权重或执行对齐。Swap0/free78%/disk42GiB，下一步真实MPS单段→64段预检，做可靠时间标注。

## 12:31–12:33 真实对齐预检结果：B暂缓，优先A/C
- 固定fit的64人/64条、真实96×96/25fps逐帧解码，16kHz单声道wav；项目Torch2.16、Transformers5.27.1、官方固定revision、BF16 MPS，无自动CPU fallback。独立launchd exit0并卸载归档，全程Swap0、free80%、disk42GiB。
- 原始口径：2594/2802字有效（92.5767%）；52/64段≥95%可用（81.25%），低于95%字符且90%样本的预定门槛。136字因三条转写存在 U+200C（zero-width non-joiner）被断言整条不匹配，35零长/无效、28多字符区间、9越界；21字上游时间戳修复，保守mask。绝对音视频时长差中位0.101秒，49/64>0.08秒，仅1段>0.2秒（1.505秒，视频比音频短），不能判定为真实同步偏差。
- 仅诊断帧标签的 U+200C 非发音字符（11个）移除，不改变既有CER规范或清单：2719/2791=97.4203%；55/64=85.94%样本通过，仍不足90%。不伪造多字符拆分/时间、不降低预定门槛，不扩大硬标签训练。人工AV同步审核仍未完成。原始逐样本记录 `alignment-preflight/`、`alignment-preflight-summary.json`、`alignment-preflight-zwnj-diagnostic.json`。
- 下一步直接验证A（原始官方CNVSRC2025末2层+字符CTC）与C（完全相同，额外匿名speaker GRL）；冻结其余层，同fit145说话人/2048真实+32静态、同排序、每臂2080更新、原head LR2e-5、末2层5e-6、AdamW .01、clip1.0；C分类头LR2e-5、GRL λ从0.01线性到0.1（前10%步数），不参与静态；分类器CE权重1.0，GRL仅影响encoder梯度。初步真实MPS梯度冒烟后才正式训练，显式CPU CTC算子（沿用既有实现，非silent fallback），其余在MPS；保持相同官方起点，绝不加载历史见过所有train speakers的增强权重。只评估dev300/32静态决定是否进入下一轮桥接，locked保持隔离，报告CTC诊断后必须在相同预算重新训冻结Qwen桥并验证Qwen最终CER，不能把CTC成绩当达标。B等待更可靠时间标签方案。

## 12:34 A/C真实MPS冒烟通过，正式串行训练已启动
`training/experiments/speaker_invariant_ctc.py`、`run_speaker_invariant_ctc.py`：严格manifest/元数据SHA，原始官方checkpoint SHA记录，fit与dev不交叉、locked不访问；每臂相同初始模型，末2层28.41M+CTC head，C多匿名分类器GRL，冻结层无梯度、静态不训练speaker头。真实+静态各一步的两臂smoke通过（A/C首条原生CTC loss均5.4733，C speaker CE4.7385，梯度finite；参数更新断言通过）。两臂冒烟不保存训练状态，正式各2080步，按每32步保存独立checkpoint，A、C、A-dev、C-dev串行，dev每条原子JSON。普通资源guard、父5秒轮询、异常仅停止本实验子进程；MPS模型、显式CPU CTC算子（非自动fallback）。启动Swap0、free80%、disk42GiB，烟测结束Swap0/free71–72%；当前A-train。Launchd标签 `local.liplark.speaker31-visual-ac`、`visual-status.json`、`visual-ac.log`；未完成正式训练，未有CER。

### 2026-12-25 实验31验收（视觉CTC，仅独立dev）
A：8560/13372=64.0144%，macro64.4071%，最差四人79.5537%；C：8570/13372=64.0891%，macro64.4882%，最差四人79.7101%。C相对A增加10个错误（+0.0748pp），22段改善、32段变差、246相同；两臂静态0/32。固定manifest、每臂332唯一ID/参考字数/训练参数、checkpoint步数和来源SHA已核验。GRL未达2pp收益门槛，不继续C桥接，locked未打开。逐条文件仅记录评分而非预测正文，无法重新计算Levenshtein。下一轮选择A为相同起点，做[视觉独立Projector](projector-copy-and-soft-alignment-plan.md)。

# 消融29计划：CTC前缀概率辅助Qwen逐步解码
前提：P0同骨干两头互补，P1扩大视觉CTC监督未突破；不再换随机Adapter，也不重复CTC top-K事后重排。冻结历史最好67.0705%桥、增强CNVSRC及所有Qwen参数；同一视频同视觉特征。最终文本必须由Qwen自回归token生成，CTC只提供分数，禁止直接输出CTC候选。

## 数学定义
设 y 为Qwen token序列解码及文本规范化后的CTC字符前缀，p_ctc(y...)为所有折叠后以y开头的路径概率之和。普通扩展优先级为 logP_Qwen(tokens) + β logP_CTC(prefix)，EOS用完整CTC路径概率logP_CTC(y exactly)。全局累计分数替代每次重复加绝对前缀分数；固定beam大小、同一候选token预算、相同长度惩罚、最大长度和停止约束。不得用参考文本、训练teacher音频或音频推理。明确Qwen的多个汉字/字符拆分token处理和非中文字元映射、无法映射token的策略，两组一致且计数；无意义标点/空token不能绕过前缀、EOS和最大输出约束。CTC概率计算在log空间，blank/repeated label规则一致。

参考实现 `training/evaluation/ctc_prefix.py` 已通过 `tests/test_ctc_prefix.py` 的穷举 (3符号4帧，所有长度0–4的前缀)、重复字、空帧与无效label四项验证，非实际模型验证。下一步先验证真实同模型logit与greedy CTC预测一致，缓存按manifest+模型hash逐条验证，FP32并且先释放视觉；再独立加载冻结Qwen。优化前缀递推，避免重复计算大词表；Qwen top-K产生候选，CTC不得自行引入任何token。先学前缀词表映射及小样本实际输出（包含多字token、重复字、空静态），校验 β=0 路径与相同beam对照完全相同；不得把beam本身收益归入CTC。控制组β0，建议 β=.1/.3 两个小规模预定参数；只有有稳定正向才全647（若同一数据调参，不能当独立结果），并与历史greedy67.0705%比较。报告495真实CER、旧429/新66、各11说话人、88乱序、64静态、截断、输出长度、计算耗时、精确识别。若相对历史最好≥2pp且对照有净收益、静态0/64，候选晋级；仍需独立真实静默集（当前P2暂缓）才可最终验收。否则放弃此路线或定位视觉与声学粒度差异。此计划仅离线研究，不改产品。

资源：当前历史Swap约3GiB，后续新实验保持旧资源保护（AC、可用≥25%、Swap≤256MiB、磁盘>20GiB、无热告警、单进程、低优先级），等待恢复；不重复启动已经完成的P1，不关闭用户应用，不重置Swap。

12:00 初步 CPU 实现：新增 `IncrementalPrefixScorer` 复用每个beam前缀的逐帧空白/字符结束概率，扩展一个CTC字符由反复从头的O(T×前缀长度)降为O(T)；每个得分只使用一次绝对前缀质量，EOS使用完整质量。支持一token多个字符按序扩展、跨样本状态不可混用、β=0时避免0×负无穷产生NaN。新增3项测试（所有长度0–5短前缀与理论参考一致；EOS/β0含不可能路径；多字符扩展及状态隔离），7/7测试通过。此为算法正确性检查，并无真实视频CER结果。12:00 Mac swap2980.75 MiB、free51%，未达到新实验守卫，暂不运行模型。

12:31 新增纯CPU `training/evaluation/ctc_qwen_beam.py`：同一Qwen top-K provider、beam宽度、最大步数和相同可接受token规则；β0无CTC分数，β>0只改变排序，EOS换成exact CTC质量。使用实际Qwen本地BPE ByteLevel词表逐token还原UTF-8，保留跨token未完整字节，EOS不允许残缺字节；一个token多字依次扩展CTC，词表外字符映射原生<unk>；NFKC可能改变前缀时重建状态，连续无有效字符扩展受限，禁止无限标点。8个真实tokenizer文本往返一致（包括罕见字、多字token、全角数字及标点），合成测试4项新增、累计11/11通过。β0是同约束beam控制，并非旧greedy；两者应分别报告。不允许把合成样例当真实CER。下一步：采用相同冻结权重缓存CTC逐帧概率、核实预测；构建Qwen真实top-K后端（先保证无缓存重算基准正确，再验证KV分支隔离与复用），实际模型测试须资源守卫通过。12:31 Swap2980.75MiB/free52%/AC/disk49GiB/无热告警，仍无模型任务启动，P2暂缓。

13:01 完成真实评估清单预检（只读CPU哈希/文件及文本指标，不加载权重）：`training/evaluation/ctc_prefix_experiment.py --phase prepare` 在 Chinese-LiPS/qwen-asr-vision/ctc-prefix-fusion-20261224/ 生成不可变manifest，SHA256 83116ebac59e861f541af52df1623310ec5f8cf10a3358d19b42f081a7e72271。647条全部按(id,tag,condition)匹配（原Qwen与CTC index不同），逐条重算原CER、验证参考文本、495真实19730字、88乱序、64静态和11位说话人，持有全部647份增强视觉缓存SHA、原生/增强视觉/最优桥权重哈希及真实tokenizer哈希。预定15条smoke为每位首条+前2乱序+前2静态，不按得分筛样本。CTC缓存阶段仅从现有真实增强视觉特征计算官方原生线性头，历史CTC亦在CPU上完成该头推理；无需再加载CNVSRC encoder，减少资源消耗。每条FP32 log-prob归一性、清单/特征哈希和历史greedy预测完全一致才可缓存，任一不符立即停止；缓存阶段尚未执行。资源AC/free54%/Swap2956.69MiB/disk49GiB/无热告警；新实验默认守卫仍阻塞模型加载。下一步继续准备Qwen真实后端，再等资源通过做真实smoke。

13:40 新增真实Qwen冒烟入口 `training/evaluation/qwen_prefix_eval.py`，复用历史Qwen冻结模型与327万参数Adapter原结构/权重，不使用音频塔。先要求全部647条CTC缓存通过历史greedy一致性检查；再对15条预定smoke逐条确认原生Qwen greedy与历史预测一致。β0/.1/.3固定beam=4/topK=16/96步/无长度惩罚，分数取全词表归一化后的Qwen log P；每个beam独立全前缀重算以建立正确性参考，不共享可变KV缓存。输出经原Qwen tokenizer解码，记录EOS、截断、未完整UTF8、搜索耗时和候选计数；参考文本只在完成解码后计CER。原生greedy与同约束β0分别保留，逐样本原子记录。py_compile通过、既有11项数学/合成测试通过，真实模型链路尚未执行或验证，最终时延需优化后实测。不改变训练权重。资源Swap2916.62MiB/free52%，本轮无模型加载。下一次若普通守卫通过且无其他重任务，在repo中先用 `nice -n 15 .venv/bin/python -m training.evaluation.ctc_prefix_experiment --data "$D" --run "$R" --phase cache`（D=Chinese-LiPS根，R=$D/qwen-asr-vision/ctc-prefix-fusion-20261224），缓存全通过后串行 `nice -n 15 env PYTORCH_ENABLE_MPS_FALLBACK=0 .venv/bin/python -m training.evaluation.qwen_prefix_eval --data "$D" --run "$R"`；注意一步一步核验实际状态，非资源故障修复后可安全续跑。未批准扩宽资源阈值。

## 16:00 实际冒烟结果（非正式完整评估）
用户15:24授权本轮放宽动态Swap保护，启动固定历史Swap2812.62MiB、累计Swapouts基线3244.75MiB；整个消融29最多新增1024MiB、不重设基线。647条CTC缓存逐条匹配历史预测；15条预定冒烟全部完成，原生Qwen greedy逐条与历史匹配。11条真实视频495个字符，β0 303 edits/61.21%、β.1 266/53.74%、β.3 246/49.70%，三组真实均无截断，2条静态都为空；2条乱序β0 140/86、β.1/.3 94/86，β0一条截断、融合两条截断。真实样本每臂中位耗时约10秒，仅正确性参考（全前缀重算），不能当实时输入指标。β.3相较同样beam控制少57个编辑（11.52pp），只在11个预选样本观察到，严禁宣称完整CER改善。基于正向信号已启动同清单647完整对照（保留15条已校验记录，固定原beam、候选与β设置），预计数小时；结束后再核算495真实/88乱序/64静态与分组，确认是否有净收益及截断代价。最终输出仍为Qwen token。原模型权重不变。


## 全量结果
2026-12-24 21:42 完成647/647，β=.3 CER57.6584%，比历史最优下降9.41pp，比同beam控制下降7.66pp，静态0/64。详见 [结果](ctc-prefix-fusion-results.md)。

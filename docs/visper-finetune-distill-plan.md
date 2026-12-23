# ViSpeR 视觉后层微调与 Qwen-ASR 输出蒸馏（2026-12-23）
Max 语音交流提出作为下一轮实验。先完成 warm2a-logit-kd，本轮与当前训练串行，避免抢占 Mac MPS。

## 假设与既有数据
ViSpeR 中文官方自身识别 CER 51.3%（非本项目数据集，不直接比较）。此前冻结 ViSpeR+随机 Adapter 的 Qwen 最终 CER 118.61/129.24/140.92%（离散单元 λ=0/.1/.3）；不足以说明预训练视觉编码器本身差。应先测 ViSpeR 原生自回归输出在同495段的真实表现，区分编码器、原生解码器与桥接损失；旧原生结果仅作诊断。

## 固定输出和分阶段对照
- 维持 ViSpeR 768-d视觉序列→时序Adapter→896→冻结Qwen3-ASR0.6B原生projector1024→冻结LM/head；音频仅训练teacher，推理仅视频，不使用CTC当最终输出。
- 尽可能复用上一轮 CE-only ViSpeR Adapter权重；旧架构12.5fps与原2A全帧结构不同，先检查完整checkpoint、时间维、strict load；不要跨不同接口误载。若需改变结构，冻结编码器训练公共初始化Adapter，作为所有组共同起点。
- 计划三组匹配对照：A仅续训Adapter（文本CE）；B解冻ViSpeR最后1–2个Conformer block，加Adapter共同低LR续训（文本CE）；C同B加入真实音频教师 token logits KD（温度2、优先根据当前warm2a实验结果选λ；无明确收益用低λ0.1）。原生 ViSpeR 自带decoder独立评估，不参与最终输出。
- 视觉末层 LR 1e-6~5e-6，Adapter 2e-5，梯度裁剪1.0；先真实小样本MPS梯度/内存冒烟，逐步扩大；需要每步实时视觉前向，不能用冻结缓存伪装训练。冻结前端及其余视觉层，避免 dropout/BN漂移。
- 训练清单最初与上一轮512+32匹配（先核对说话人覆盖），固定同样步数/种子、真实和静态样本、训练数据不能含验证说话人。另安排下一轮说话人均衡扩容实验（固定样本预算的随机/均衡对照；如显著收益再扩大）。
- 评测同495真实+88乱序+64静态，记录总体CER、说话人级CER、语速分桶、整句正确、截断、耗时；同源音频回归；严格独立留出复验，不用验证数据作训练。
- Mac资源限制持续：AC、free≥25%、swap≤256MiB、disk>20GiB、无热警告、nice15、CPU≤2、无静默CPU fallback、串行。超预算先退到最后1层、降低序列批量；不杀其他进程、不替换原模型。若 ViSpeR 原生与后层训练均无增益，则不要无限重复，转横向其他权重/数据；权重和Chinese-LiPS均仅供允许的非商业研究。

14:11原生诊断完成（见 visper-native-results.md），原生CTC70.83%、attention76.22%，不及CNVSRC原生CTC61.99%。14:13末1层+Adapter+0.3KD MPS真实梯度冒烟通过，视觉可训练14,204,160、Adapter3,285,888，KD21.76、CE4.19、非零梯度9.91；最低空闲34%、swap172.19MiB。选择末1层以保资源。复用同manifest的visper_u00_final.pt，严格维持此前12.5fps相邻帧池化、同一Adapter和896音频token时长映射；A缓存特征，B/C逐视频真实前向（池化后FP16再float，与冻结缓存一致），冻结视觉层eval，末层LR5e-6、Adapter2e-5；所有组2轮1088步，相同seed与训练顺序。当前C λ0.3与warm2a最佳匹配，温度2 top64+tail KD，静态只做空文本CE。运行目录 visper-finetune-distill-20261223，run-finetune.sh 串行，逐32步checkpoint、128步进程重载，MPS资源守卫每8步。待结果。

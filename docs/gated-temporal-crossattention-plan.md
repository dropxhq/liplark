# 受 Lip–EMG Fusion 启发的零门控时序 Cross-Attention 对照
2026-12-23 14:44 Max 同意增加实验方案。参考 [模型卡](https://huggingface.co/diddmstjr/lipemg-fusion-autoavsr) 及 [作者代码](https://github.com/EunseokEthanYang/silent-speech-viseme-emg)。原项目在固定100句无声调拼音任务上做视频+sEMG（非开放词汇汉字CER），Cross-Attention在消融时较依赖EMG，Concat绝对WER更低；不将其结果当成自身数据集上的CER。

## 假设
原2A Adapter 以插值把全25fps视觉特征调整到Qwen音频token时间轴，可能丢掉邻近时序信息。将当前纯视频最佳 KD.3（69.77%）作为共同初始化，增加零初始化残差门控的时序读取分支，让音频token位置能访问附近的原始视觉特征，而非将真实音频或肌电送入学生。音频只在训练时生成教师概率，不参加任何推理前向。

## 模型和三组可比试验
- 冻结增强CNVSRC视觉编码器（25fps、768维）、Qwen原音频塔、projector896→1024、LM及原输出头；复用 warm2a kd03_final.pt 原Adapter，输出 z∈R^(T_audio×896)。
- A：继续训练原Adapter，与候选组同训练步数和LR，CE+0.3KD。
- B：固定时间插值对齐原视觉特征 x 到 T_audio，concat(z,x_aligned)→768 hidden GELU→896 形成残差 r；z'=z+g·r，g从0开始。
- C：零门控时序Cross-Attention，Q=Linear(z)→512，K/V=Linear(x)→512，8 heads，允许每个音频位置从25fps原视觉时间轴附近±16帧查询（约±0.64秒）；Linear(attn)→896，z'=z+g·r。实际Q/K/V全来自视频。教师真实音频特征不作为K/V；teacher只提供相同正确文本前缀下的token概率。
- 新B/C从g=0精确复现原KD.3输出；第一步gate应有非零梯度（分支权重梯度应为0），后续gate更新后验证branch非零梯度、权重更新。gate大小不是有效贡献证据；评估B/C时另测试强制g=0与原门控输出的配对差，验证分支是否实际使用。
- 所有组同512真+32静态×2轮1088步，固定种子/顺序、温度2 top64+聚合尾部 KL×T²，EOS×2加权CE；静态0.5空标签CE，不用音频。原Adapter LR2e-5，新增分支1e-4，gate1e-3。B/C参数不同，报告参数/耗时与训练预算差异，不将结果称为完全参数匹配。
- 评估同495真/88乱序/64静态，统一最终Qwen CER，旧429/新66、每说话人、整句、截断、时延，另对比gate消融。真实语音路径冻结，必要时独立音频回归。现有最佳基线上必须有可靠收益才推进扩大样本；留出独立评估不参与选模。
- 不接外部EMG传感器，不需要新EMG数据。Mac M3 Pro 36GB，等当前ViSpeR三组全部评估后串行运行；AC/free≥25%/swap≤256MiB/disk>20GiB/无热警告/nice15/CPU≤2/MPS无静默CPU fallback。先实际冒烟；不替换原型。

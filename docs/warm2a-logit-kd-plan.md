# 原2A复用：视觉增强与输出层蒸馏
2026-12-23 用户确认继续。最终推理只输入视频，Qwen3-ASR原生LM/head输出。

## 控制组
- original：原stage2a_final.pt的视觉末2层和原有3,285,888参数Adapter，冻结，直接评估。
- enhanced：视觉末2层替换为ctc-scale-attn-20261223/new_final.pt（此前原生CTC 61.99%），同原Adapter完全冻结，直接评估。
- ce：增强视觉冻结，复用原Adapter初始化，仅以真样本文本CE、静态0.5空文本CE低LR训练Adapter。
- kd01 / kd03：与ce同初始化、训练样本与顺序，仅增加音频教师输出分布蒸馏λ=0.1/0.3，T=2，KL×T²，EOS加权2。教师和学生使用相同真实文本前缀，分别读取训练样本的缓存匹配Qwen音频896维特征和视频特征。教师top64+其余词汇概率合并为一个类别，KL为聚合分布而非全词表精确KL，避免大缓存。音频特征只在teacher阶段使用，不读取验证音频。
- 维持原2A全帧25fps 768维编码→768→512 Adapter（原有slot计数及插值、卷积/注意力）→896→冻结Qwen projector1024→冻结LM。不存在CTC最终输出或音频推理。512真+32静态同上一轮，2epoch=1088更新，AdamW 2e-5。训练数据与历史2A有重叠，不宣称新数据泛化；验证speaker独立。

## 验证
相同固定647行manifest（495真实，旧429/新66；88打乱；64静态），对比CER、分组、整句、静态误报、截断、缓存编码器/解码时间。原模型严格加载，原视觉和增强视觉提取完整帧、相同裁剪与标准化；教师训练文字逐条核对，温度2 top64+tail概率和为1，冒烟必须真实KD梯度和Adapter参数变化，Qwen所有参数冻结。M3 Pro 36GB，AC、内存free≥25%、swap≤256MiB、disk>20GiB、无过热、2CPU线程、nice15、MPS禁止CPU fallback、串行，不替换应用模型。已知增强视觉的分布变化可能使原Adapter退化，直接替换组可发现此影响；CE与KD为匹配的修复对照。

目录：~/workspace/datasets/Chinese-LiPS/qwen-asr-vision/warm2a-logit-kd-20261223，run.sh断点续跑；结果保存warm2a-logit-kd-results.md。

# 2A Alignment Loss 权重消融（2026-12-22 21:42）
用户批准“先做第二项”，即保持2A架构，比较声学对齐权重，而不是继续增加宽度。

## 假设与模型
此前1536续训改善相同条件512续训，但未超过不续训原2A；896及1024空间对齐变好，CER却未明显改善。检验原2A是否受到过强声学特征回归约束。
统一原2A 768→512→896（原时序插值、Conv、局部8头attention、FFN）→冻结Qwen projector896→1024→LM。加载相同原2A权重，视觉CNVSRC2025、CTC head、Qwen3-ASR-0.6B音频编码器、projector及LM均冻结，只有Adapter 3,285,888参数更新。推理仅视频；训练真实音频作对齐教师。

## 四组
L = CE + λ × [896 NMSE + 0.5 cosine distance + 0.2 temporal NMSE + 1024 projector NMSE]；负样本0.5 EOS CE，CE中的EOS权重2。
| 组 | λ | 备注 |
|---|---:|---|
| a0 | 0 | 只训练CE；对齐仅算日志 |
| a01 | 0.1 | 弱声学对齐 |
| a03 | 0.3 | 中等声学对齐 |
| a05 | 0.5 | 精确复用上一轮原512续训checkpoint及526条预测，补跑新77条，不重复训练 |
统一上一轮相同2048配对+64静止、顺序、缓存、起始权重、2112步、AdamW2e-5。训练参数、结构和batch保持相同。CTC只评估（冻结视觉）。每组单独起步，不从其它λ续训。

## 评估
新增hold5 66（11位未参与训练的验证说话人、各长度分位2，排除前363及已知早期样本）、11同ID乱序，合计429真实、77乱序、64静止、33音频=603条/组，新增基线评估124（新77+旧47），既有原2A记录合并去重。上轮a05仅补评新增77。全部逐条校验预测键、CER和插入/删除/替换、输出长度及截断、CTC和audio逐条一致、静止误报、同ID真实与乱序、时序与余弦/NMSE及资源。主要判据新66相对原2A改善至少5pp、原363不恶化且控制稳定；否则保留原2A，不自动继续扩大或解冻。新66是同域开发，不是最终盲测；λ选择后另需独立测试。非商业研究；MPS单进程、AC无热警告、free≥25%、swap0、disk>20GiB，nice15。每组8步smoke，后续每批≤256，保存检查点，严禁整模型CPU回退。
目录：`~/workspace/datasets/Chinese-LiPS/qwen-asr-vision/align-weight2a-20261222/`。

## Results
[Complete report](2a-alignment-weight-results.md): no candidate passes the joint gate; keep original 2A.

# Omni 风格口型时序 Merger（2026-12-22 19:18）

参考 [Qwen3-Omni 官方配置](https://huggingface.co/Qwen/Qwen3-Omni-30B-A3B-Instruct/blob/main/config.json)、[实现](https://github.com/huggingface/transformers/blob/main/src/transformers/models/qwen3_omni_moe/modeling_qwen3_omni_moe.py) 中相邻视觉patch拼接再经过MLP直投LLM的思路。这里不是复现其二维空间patch merger；口型特征已经是一维时序，改做相邻时间帧拼接。输入为CNVSRC最后一层 [B,T,768]，每25帧完整chunk对应音频100 mel帧，chunk内每2帧拼接，奇数末帧重复一次，输出长度按原Qwen声学slot规则。例如50帧→26个1536维token。每帧LayerNorm768 → concat(2×768) → Linear1536→1536 + GELU → Linear1536→1024。直接输出Qwen ASR LM embedding，避免中间512或896瓶颈。配对音频在训练中通过冻结Qwen原生projector到1024维，再按目标slot长插值对齐；推理不使用音频。

## 受控第一阶段

全部固定历史2A视觉编码器权重和Qwen音频encoder/projector/LM、CTC head。共用上次宽度实验2048配对正样本、64静止、原始顺序及已经计算的同一冻结2A视觉feature cache。2112次更新，AdamW1.2e-4；训练损失共同定义 CE+0.5*(LM空间NMSE+0.5 cosine distance+0.2 temporal NMSE)，静止只EOS CE，CTC仅评估不更新。这样控制组也切换至共同的LM空间损失，不将上轮CE+双空间alignment当成本轮控制。单seed、有限数据。

| 方案 | 初始 | 更新参数 |
|---|---|---:|
| baseline | 原2A，保持旧路径 | 0 |
| control | 原2A，旧Adapter继续训练 | 3,285,888 |
| direct | 相邻帧merger、随机初始化 | 3,936,256 |
| residual | 原2A路径固定 + 新merger残差，新增输出层零初始化 | 3,936,256 |

Residual = frozen Qwen projector(frozen original adapter(visual features)) + new merger(features)，所有初始化后输出必须逐元素等于原2A（实际cached feature验证）；只更新新增merger，保持旧权重不变。direct不使用原旧Adapter。比较control与residual可检查保留旧映射加宽残差的收益；direct与residual的差异既含初始化也含结构，不能全部归于宽度。两者训练参数相同。

## 评估

保留前次231段真实开发、44条同ID乱序、64静止、33原音频；训练前额外固定66段新开发片段和11同ID乱序（11名训练未见的验证说话人每名6段，各自转写长度三分位各2；排除前231及早期已知评估ID）。共449条/候选；历史2A过去372条复用，重新评本轮新增77及旧47（旧33及11乱序+3静止）以得到统一LM空间对齐指标。评估主CER、各长度分位、整句正确、截断、静止、音频逐样本一致、同ID真/打乱、CTC固定预测、LM NMSE/cos/time；不能只凭对齐指标宣称识别改善。新66为同域开发样本，不是最终盲测。

先验收第一阶段，再决定是否需要第二阶段冻结Adapter/解冻CNVSRC末2层；本轮不无条件进入第二阶段。选型要求新66 CER至少改善5pp、原231不恶化、音频/静止控制不退化，真实帧优于乱序。原应用及原2A不替换、不上传、Chinese-LiPS仅限非商业研究，真实无声输入仍须实际验证。MPS单进程、AC、无热告警、free≥25%、swap0、disk>20GiB、nice15；8步smoke后分≤256步/checkpoint，保护触发即停而非整模型CPU回退。

实验目录 `~/workspace/datasets/Chinese-LiPS/qwen-asr-vision/omni-merge2a-20261222`。

## 实验结果

[三组完整结果](2a-omni-merger-results.md)，20:10完成，未通过扩展门槛。

# Qwen3-VL 视觉编码器与 CNVSRC 的受控对比（2026-12-23）

目标：验证冻结通用视觉编码器是否比已有专业唇语编码器提供更好的可训练视觉表征。不直接更换原2A，不使用Qwen-VL语言模型，不训练Qwen-ASR；先独立评估 CTC，再决定是否接入ASR。

| 方案 | 冻结编码器 | 帧级特征 | 新训练模块 |
|---|---|---|---|
| A | CNVSRC2025 pretrained visual encoder (原始官方权重，不使用2A微调) | 25FPS、768维；相邻帧平均到12.5FPS | input 768→512 + 2层Temporal Conv/Transformer + 字符CTC |
| B | Qwen3-VL-2B-Instruct visual encoder（固定 revision 89644892e4d85e24eaac8bacfd4f463576704203）| 96×96 RGB，25FPS、16×16空间patch和2帧时间patch，ViT 1024维；四空间象限各平均，拼接4096维，12.5FPS | input 4096→512 + 相同 Temporal/CTC |

Qwen只下载官方连续vision区间（813,914,112字节），strict load，绕过原生Merger和DeepStack；不加载任何语言模型。按官方patch顺序，保留时间和4象限信息；16时间组分段前向避免过大显存。两组缓存特征，统一时间步长度。此设计不是完全等参数对照（输入适配层不同），报告参数量、时间、内存。两组共同Temporal和CTC的随机初始化相同；已有训练好的CNVSRC CTC作为参考基线而非同样训练预算的随机probe。Qwen输入RGB/96与CNVSRC灰度/88是各自适配预处理。

样本：复用此前1088步训练清单，锁定首512正样本及32静态负样本；三轮，AdamW 3e-4，batch1，CTC字符词表、OOV→UNK，重复字符/CTC最小输入长度不足两边同时跳过；静态负样本纯blank loss×0.5。训练冻结encoder，CPU CTC显式可微，Temporal和Head使用MPS。8步冒烟检查finite梯度后继续。两组同顺序、随机种子、时间组和标签；断点每32步保存。

评测：同一495真实、88打乱、64静态（647/组）；锁定样本清单、按CER（真实全部495、历史429、新66）和静态误输出、同ID乱序差异、训练参数、前向延迟、解码耗时比较。前向耗时不含摄像头及端到端延迟。对照历史CNVSRC CTC参考，不将不同随机适配结果与既有完整模型混淆。若新probe未明显改善同集CER或静态识别退化，先不换模型，不自动扩大训练。等两组完成再讨论解冻、拼音监督或Qwen-ASR adapter。

资源：家里M3 Pro36GB；串行nice15，CPU线程2，MPS，禁止静默CPU回退，内存≥25%、AC供电、无热警告、swap≤256MiB、磁盘>20GiB；按8步检查，保护触发暂停且保留断点。现有权重与用户项目原推理代码保持不变，Chinese-LiPS仅非商业研究。

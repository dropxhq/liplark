# 视觉编码器替换与离散音频单元对齐（2026-12-23）

目标：最终文字必须由冻结的 Qwen3-ASR-0.6B 语言模型与原生 LM head 自回归生成。不能以 CNVSRC 原生 CTC 或 Attention 的输出代替最终 CER；它们只用于历史诊断。推理输入为纯视频。

## 双因素控制实验

```
25fps 唇部视频 → 冻结 CNVSRC2025 / ViSpeR (768) → 相邻帧池化 12.5fps
  → 共同结构 Adapter (768→512、时间卷积+注意力→896)
  → 冻结 Qwen3-ASR projector (896→1024) → 冻结 Qwen3-ASR LM → 文本
  896 特征 → 训练专用 unit head (256 类) → 音频离散单元 CE
```

训练正样本：Qwen ASR 文本 CE（EOS×2）+ λ × Unit CE；静态负样本：0.5×空文本 CE，不读取音频。对齐 teacher 为 Qwen3-ASR-0.6B 原生 audio tower 已缓存的音频特征（896），固定种子随机投影32维、256随机归一化 code，最近方向离散化；时间位置按实际视频帧数/音频 token 数对应，目标邻帧软权重 .15/.7/.15。512训练样本中256类全部占用，最大单类占比3.57%。不是 FLARE 原训练复现，而是受其离散蒸馏启发的 Qwen 音频 teacher 对照。音频标签仅在训练侧产生。无连续 MSE；所有组使用相同初始化、同样参数和训练数据。冻结视觉编码器，避免卷入不同模型层数等变量。每次比较同一编码器 λ=0/.1/.3，以及同一 λ 下替换编码器。

| 编码器 | λ组 | 输出 |
|---|---|---|
| CNVSRC2025 官方 frozen | 0, .1, .3 | Qwen3-ASR |
| ViSpeR 官方 VSR frozen | 0, .1, .3 | Qwen3-ASR |

ViSpeR: [官方仓库](https://github.com/YasserdahouML/visper) commit 772fe4688fad5cea104308f51ccbfe3141b440a1；[权重](https://huggingface.co/tiiuae/visper) rev 1a7d37da9d67980951b9ab181e05ca62c40766d1，visper_vsr_base.pth 1,153,269,123 bytes SHA256 d6b45e0a9988ae3e747496dd0f24c7b3f5e019358e743df8e66579a38e755608。MPS 三样本 strict load + forward 成功，182,028,224 encoder 参数；96→88 灰度嘴部预处理与 CNVSRC 一致。权重非商业用途；Chinese-LiPS 亦非商业。

FLARE-base [代码](https://github.com/jxzhanggg/FLARE) commit 7c8f76c788a01f9270a3badfd2eeab45a979c44a， [权重](https://huggingface.co/Anony94/FLARE-checkpoints) rev 4274a85d71186eda7ac425e13e0de27596b3265a，公开 English checkpoint，实际仓库路径 exp_22_base/checkpoints/checkpoint_51_800000.pt。依赖 fairseq-extension，且双流设计；需要额外验证纯 lip 输入和 Apple MPS 兼容性。先跑上述六个核心组，不把尚未加载的 FLARE 算成已验证方案；若可兼容再将 FLARE-base 作为后续独立视觉臂，不能用随机权重代替。SwinLip 公开预训练连续普通话权重待确认。

## 评测与资源
复用 Qwen-VL probe 固定 manifest（512真+32静态，2轮共1088次更新）。完全相同的647验证样本（495真实、88乱序、64静态；11位说话人与训练分离）。AdamW 1.2e-4，batch1。输出 CER、旧429和新66分别CER、整句正确数、静态误报、长度截断、乱序差、推理时间；缓存编码器前向时间口径可能略有区别，不能等同端到端延迟。先看真实视频是否比乱序好，不能凭单一 CER 认定有效。每组 MPS 冒烟与断点续跑，不自动部署。

家里 M3 Pro 36GB，AC、内存free≥25%、swap≤256MiB、disk>20GiB、无热警告；nice15、2 CPU线程，禁止静默 CPU fallback。当前 CTC 扩展与 native Attention 诊断完成后再串行执行。实验目录 `~/workspace/datasets/Chinese-LiPS/qwen-asr-vision/encoder-qwen-asr-20261223`；`run.sh` 有上一轮结束门控。不会修改原型模型或提交数据/权重。

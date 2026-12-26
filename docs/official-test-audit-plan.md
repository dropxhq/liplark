# Exp47 official held-out speaker audit (frozen baseline, no tuning)
All 1,959 original validation clip IDs appear in early pilot evaluation logs; the convenience 495 has been repeatedly used to guide architecture. Do not label either untouched. Official Chinese-LiPS test split has 3,908 utterances, 21 speakers disjoint from local train and validation metadata. Pre-register 42 raw FACE audit clips (2 per speaker, seed472026); exclude all from training, reserve other 3,866 clips for final locked check. No tested audit ID found in existing local text artifacts scanned (not proof of no model pretraining overlap). Official test metadata/source pinned HF db96948538811029011eee44602438a26710ecd9. Only bounded exact HTTP ranges from official 8.45GB ZIP, no full archive/no audio/no slides, per-clip CRC+SHA, cap total512MiB requests; guard free disk>20GiB. Reproduce Exp39 frozen raw-720P face tracking, causal 25fps→88×88, no dropped bad samples, missing mask counts; unchanged visual model, native CTC diagnostic, Qwen3-ASR with historical frozen bridge, β=.3 beam4 K16 max96. One prior sample control for visual encoder/Qwen parity; audit CER is a separate benchmark, cannot compare directly to 495 for architecture gain. Evaluation only, no future training on test and do not choose hyperparameters based on remaining reserved test. No new weights.

## 结论47：官方test独立说话人抽样的冻结模型CER为54.03%

原1959验证视频已出现在历史预测日志，495用于反复调参。此次官方test 3908条、21位说话人，与本地train/val无交集。预注册取每人2条42样本，剩3866封存；42 ID未在过去10248个本地文本日志中命中；无法保证外部预训练无重叠。冻结Exp39纯视频模型，仅原始脸部视频，重裁嘴部88×88、CNVSRC增强模型、原桥、Qwen/原生CTC融合。

| 方案 | 模型结构/Loss | 训练数据集/预算 | 评估指标 |
| --- | --- | --- | --- |
| 历史Exp39 | 重裁+原桥+Qwen最终输出 | 无新训练；反复使用495验证样本 | CER53.5986%（10575/19730） |
| 审计CTC | 同冻结视觉编码器，原字符CTC | 无新训练；42官方test (21人) | CER61.2403%（1027/1677） |
| 审计Qwen | 同Exp39固定β=.3 beam4 K16；Qwen最终输出 | 同42，无调参、无训练 | CER54.0250%（906/1677），宏53.9744%，真实EOS42/42 |

42全匹配，10249帧零跟踪缺失，解码中位4.156s；说话人CER 9.09%–90.14%（每人仅两条，不能可靠排名）。此次不是同集比较，不能将53.60→54.03解释为退步；42抽样与原验证相近，但统计样本较小。以官方确切测试集另行保留3866条作为未来最终验收，不用于调参与训练。网络只取选中FACE范围30,682,175 bytes，无音频/幻灯片下载。

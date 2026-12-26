# Exp46: variable-length visual CIF-style integration
Exp41/43 fixed-length warp and Exp44/45 crop/augmentation did not generalize. Explore a distinct rate/quantity hypothesis: audio-derived fixed frame-to-token rate may be inappropriate for visual-only speech. Positive bounded per-frame mass from a 768→64→1 head, predicted count=round(sum(mass)), clamped 0.65–1.35× historical count; monotonic integration by frame-mass overlap with unit bins. Source of count at inference is exclusively video features, not text or audio. Train-only quantity supervision target clamp(2.5× normalized Chinese reference characters, 0.65–1.35× historical count), silent target 0.65×; heuristic, not the precise CIF phoneme count in any paper. Smooth L1 quantity loss weight .2 + prior CE/.3KD/.02 relative-density regularizer. Same Exp43 fit-only 512 real/144 speakers+16 still, 1088 steps, 50,817 parameters, LR2e-4, same native frozen audio/visual/bridge/projector/LM, same β.3 beam4 K16 max96. Pilot exact Exp39 control replay 49, B variable-CIF vs original baseline, compare prior Exp43 same-sample fixed-length as additional context (bundle differs in integration, quantity objective, and length, not single-variable claim). No actual audio at inference; no test labels for count. If ≥2pp and static/noEOS not worse, full647 validation before considering promotion, then independent held-out. Strong safety guard, no download.

## 结论46：变长视觉CIF式积分减少视觉token，但CER收益不足

所有历史视觉、原桥、Qwen Projector/LM/音频冻结；最终Qwen β=.3。相同512真实+16静态，144位fit说话人；1088步，仅训练50817参数正质量头。固定33真实1262字、8乱序、8静态。

| 方案 | 模型结构/Loss | 训练数据集/预算 | 评估指标 |
| --- | --- | --- | --- |
| A | 实验39原uniform固定时序长度 | 无额外训练 | 51.8225%（654/1262），静态0/8，真实EOS33/33 |
| 历史43 | 固定长度学习密度单调插值 | 同数据1088步；CE+.3KD+.02正则 | 51.1094%（645/1262），静态0/8 |
| B | 变长CIF式质量积分、预测count；增加.2数量loss | 同数据1088步；其余冻结 | 50.9509%（643/1262），静态0/8，真实EOS33/33；真实输入token中位为原83.87% |

B较A下降0.8716pp（10好/11坏/12平），较43仅少2次编辑；真实解码中位3.870→3.547s，乱序CER112.2324→112.8440%、均8/8未EOS。B仅训练时用参考文本估算quantity target，推理count来自视频；本实验组合改变积分、数量loss与长度，非精确复现CIF论文。未达2pp门槛、不扩全量、不晋级；历史495最佳53.5986%。

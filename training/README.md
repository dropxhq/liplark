# 训练与评估

- `datasets/`：授权数据集读取和预处理，不保存真实数据。
- `experiments/`：可复现的训练、消融与预检代码。
- `evaluation/`：与模型无关的离线指标，包括归一化研究CER。

```sh
uv run --locked python -m training.experiments.cnvsrc_av_preflight --help
uv run --locked python -m training.evaluation.cer results.jsonl --condition real
```

CER 的 JSONL 需提供 `ref`、`pred` 字段（或使用 `--ref-key`、`--hyp-key`），按字符总编辑距离/总参考字符计算；无参考字符时CER为null，另报告空参考误输出。忽略标点、空白并做NFKC归一；与旧实时CLI的标点政策不同。

历史实验的清单及产物保持原始内容，不提交数据集或权重。见 [CER 研究目标](../docs/research-goal-cer30.md) 与 [实验记录](../docs/av-asr-experiment-results.md)。

## 本地存储布局（2026-12-27）

- 原始公开数据文件：`~/workspace/datasets/Chinese-LiPS`，保留 HF 的文件名和校验值，按需要下载或解压。未使用的展示素材不下载。独立测试集不进入训练。
- 外部模型：`~/workspace/models/LipLark`；可配置为共享 NAS 模型目录。macOS 本地识别的 `.models` 兼容入口保留。
- 实验自行训练的 checkpoint：`data/models/Chinese-LiPS/<experiment>`。
- 训练及评估日志、manifest、结果：`data/logs/Chinese-LiPS/<experiment>`。
- 可再生成的特征、媒体缓存：`data/cache/Chinese-LiPS`。
- 历史脚本兼容数据入口：`data/workspace/Chinese-LiPS`，用相对符号链接组合原始数据、外部模型和历史实验，不复制权重或修改历史 manifest。
- `/data/` 整体由 Git 忽略。新实验的 run 指向 `data/logs/Chinese-LiPS`；`training.storage.save_checkpoint` 原子写到匹配的 `data/models` 并保留日志树里的 checkpoint 兼容链接。

```sh
D="$PWD/data/workspace/Chinese-LiPS"
R="$PWD/data/logs/Chinese-LiPS/raw-face-20261225/my-experiment"
# 训练模块按原来的 --data "$D" --run "$R" 参数运行。
```

历史路径只表示当时实验环境，迁移后请使用上述入口。NAS 挂载不稳定时使用已验证的本地 SSD 数据路径，不更改远端原始数据、不直接在 NAS 上写实验日志和 checkpoint。

# 训练与评估

- `datasets/`：授权数据集读取和预处理，不保存真实数据。
- `experiments/`：可复现的训练、消融与预检代码。
- `evaluation/`：与模型无关的离线指标，包括归一化研究CER。

```sh
uv run --locked python -m training.experiments.cnvsrc_av_preflight --help
uv run --locked python -m training.evaluation.cer results.jsonl --condition real
```

CER 的 JSONL 需提供 `ref`、`pred` 字段（或使用 `--ref-key`、`--hyp-key`），按字符总编辑距离/总参考字符计算；无参考字符时CER为null，另报告空参考误输出。忽略标点、空白并做NFKC归一；与旧实时CLI的标点政策不同。

历史大型训练环境、缓存、日志与权重保留原路径，不迁移、不提交数据集或权重。见 [CER 研究目标](../docs/research-goal-cer30.md) 与 [实验记录](../docs/av-asr-experiment-results.md)。

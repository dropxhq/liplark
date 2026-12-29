# 示例（目前可用的原型）

先在仓库根目录执行 `uv sync --locked` 和 `./setup-model.sh`。

- 文件回放：`uv run --locked python -m runtime.legacy_cli --video /path/to/clip.mp4`
- 中文 CER：`uv run --locked python -m runtime.legacy_cli --video /path/to/clip.mp4 --reference '人工逐字稿'`
- 摄像头字幕：`uv run --locked python -m runtime.legacy_cli --camera 0`（需要摄像头权限）。
- 现有输入框实验：`./唇语输入.command`（需要摄像头与辅助功能权限，仍是研究原型）。

## 菜单栏 App 与本地识别

```sh
./scripts/build-macos.sh
open artifacts/LipLark.app
uv run --locked python -m runtime.service --video /path/to/one-sentence.mp4
```

模拟模式中，授权辅助功能后在「文本编辑」按住 ⌥ 空格，松开修改模拟候选，按回车确认或 Esc 取消。文件回放命令只输出识别事件和耗时。见[端到端验收步骤](../docs/macos-input.md)。Rime 插件仍处于设计阶段。


## 离线研究指标

```sh
printf '%s\n' '{"ref":"你好","pred":"您好","condition":"real"}' > /tmp/liplark-example.jsonl
uv run --locked python -m training.evaluation.cer /tmp/liplark-example.jsonl --condition real
```

预期 CER 50%，不需要模型权重、视频或GPU。

## CUDA 批处理温控

在单卡 Linux CUDA 训练环境中使用空闲 GPU。将 `DATA` 设为包含 `qwen-asr-vision` 的数据目录，`RUN` 设为与 `visual-bridge-transfer-20261227` 和 `bridge-multiepoch-20261226` 同级的新结果目录。需要已校验的模型、缓存和训练清单。每次启动前确认 GPU 温度低于 65°C。

```sh
export LIPLARK_THERMAL_PACE=1
nice -n 15 python -m training.experiments.cuda_true_batch_probe --data "$DATA" --run "$RUN" --phase smoke
nice -n 15 python -m training.experiments.cuda_true_batch_probe --data "$DATA" --run "$RUN" --phase bench --mode accum --batch 4
```

先确认 `smoke-result.json` 通过，再运行测速。结果见 `accum-batch4-result.json` 的 `thermal` 字段。详见[温控阈值与计时说明](../docs/cuda-thermal-pacing.md)。

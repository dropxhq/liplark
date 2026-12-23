# 示例（目前可用的原型）

先在仓库根目录执行 `uv sync --locked` 和 `./setup-model.sh`。

- 文件回放：`uv run --locked python -m runtime.legacy_cli --video /path/to/clip.mp4`
- 中文 CER：`uv run --locked python -m runtime.legacy_cli --video /path/to/clip.mp4 --reference '人工逐字稿'`
- 摄像头字幕：`uv run --locked python -m runtime.legacy_cli --camera 0`（需要摄像头权限）。
- 现有输入框实验：`./唇语输入.command`（需要摄像头与辅助功能权限，仍是研究原型）。

尚无可运行 Rime 插件或本地 IPC 服务，勿将设计说明当成已经实现的组件。

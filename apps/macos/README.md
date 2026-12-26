# macOS 客户端

`LipLark/` 为 Swift 菜单栏客户端。Keys 管理快捷键，Session 处理会话状态，Target 核验辅助功能目标，Worker 管理本地推理进程。构建和验证见[菜单栏输入说明](../../docs/macos-input.md)。

`InputField.swift` 和 `input_field.py` 是兼容原型的 Swift AX 桥接，供 `runtime.legacy_cli --type` 调用，会自动写入定稿。日常验证逐句确认请使用 App。

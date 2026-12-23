# macOS 客户端

- `InputField.swift` 与 `input_field.py`：旧版 Swift Accessibility 输入桥接，当前可由 `runtime.legacy_cli --type` 调用，需用户明确授予摄像头与辅助功能权限。
- 原生独立 LipLark.app 尚未开发；待本地 IPC 服务可用后实现快捷键、候选确认、取消、焦点校验与状态 UI。

插件与独立客户端共享运行时，但互不依赖。

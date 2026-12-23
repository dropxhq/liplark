# LipLark（默鸣）架构与模块边界

## 产品定位

面向 macOS 的 AI 静默输入法；用户主动触发摄像头，仅凭口型生成候选文字，默认本地处理。Rime 是可选集成，独立客户端走同一推理接口。

```text
                           训练与评估（training/）
                                     │
                 视觉编码器 / Adapter / Qwen3-ASR（models/）
                                     │
摄像头 / 视频 → 采集及裁剪 → 实时推理服务（runtime/，未来 IPC）
                                     │
                   ┌─────────────────┴────────────────┐
                   │                                  │
             macOS 客户端                    librime-visual 插件
              apps/macos/                       plugins/rime/
                   │                                  │
                   └────────── 候选确认 / 上屏 ────────┘
```

## 模块职责与现状

| 模块 | 当前存在 | 后续工作 |
|---|---|---|
| models | CNVSRC 2023 原型、AV-ASR 研究模型 | 接入经过独立评估的纯视觉 checkpoint |
| training | datasets：数据读取；experiments：AV预检；evaluation：CER指标；外置训练日志、检查点保留 | 保留可复现的版本后迁入独立训练入口 |
| runtime | CLI、实时采集、裁剪与定稿 | 抽离持久推理服务，并发/取消/背压、统一 IPC |
| apps/macos | Swift AX 输入桥接 | 原生 app、候选与确认 UI |
| plugins/rime | 可选集成设计 | 先以模拟结果验证 Rime 端到端，再接真实服务 |

## 计划中的本地 IPC（未实现）

- 本地 Unix domain socket；限制到当前用户，权限最小化，不开放网络监听。
- `start(session_id)`、`stop(session_id)`、`cancel(session_id)`；候选结果包含 session_id、单调序列号、partial/final、候选文本和可用置信字段。未校准分数不称置信度。
- 停止/取消后丢弃迟到结果，切换焦点不自动提交；候选由用户确认后上屏。当前模型未达到独立验证 CER＜30%，禁止默认直接上屏。
- Rime Processor 处理热键、Translator 提供候选、Filter 按上下文辅助排序；异步结果需前端实际验证（不能阻塞键盘处理）。参考 [Rime 插件示例](https://github.com/rime/librime-sample) 和 [Squirrel 异步扩展讨论](https://github.com/rime/squirrel/issues/1124)。

## 分发与兼容

Monorepo，模块间以公开协议解耦；将来可独立发布插件或 SDK 再决定拆仓。历史 `av_asr.py`、`lipread.py`、`setup-model.sh`、Swift 辅助脚本入口保留兼容。预检入口统一为 `python -m training.experiments.cnvsrc_av_preflight`；历史数据路径不变。旧本地目录名保留兼容链接，防止定时任务与虚拟环境路径断开。

数据/权重不是仓库的一部分。公开应用前核对训练数据和权重的许可；上游限制研究/非商业用途的素材不能直接作为商业发布权重。

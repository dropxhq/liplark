# LipLark · 默鸣

> An open-source visual speech input method for macOS, with optional Rime integration.

LipLark（默鸣，原 Silence Speeker）目标是面向 macOS 的本地静默输入法。现有系统输入源、菜单栏 App 和本地识别进程均为研究原型，Rime 插件仍在设计中。用户启动摄像头后，系统持续定位面部与嘴部，读取连续的嘴唇运动，由视觉语音识别（Visual Speech Recognition，VSR）模型生成字幕。首版拟验证单人、正面或近正面、纯视频输入，优先评估普通话。

## 仓库结构

```text
models/              视觉识别及 AV-ASR 研究模型
runtime/             采集、预处理、本地推理服务与旧版 CLI
training/datasets/   数据集读取与训练数据预处理
training/experiments/ 可复现实验脚本及预检
training/evaluation/ 离线评测与指标（CER）
plugins/rime/        可选 librime-visual 插件（设计阶段）
apps/macos/          Swift 系统输入源和菜单栏客户端
scripts/             权重准备、工具脚本
examples/            可运行示例及使用入口
tests/               自动化测试
docs/                研究、消融实验、架构和使用文档
```

设计细节见 [架构与模块边界](docs/liplark-architecture.md)。
原 `lipread.py`、`av_asr.py`、`setup-model.sh`、`唇语输入.command` 保留兼容入口；预检统一使用 `python -m training.experiments.cnvsrc_av_preflight`，既有外部训练目录与检查点不迁移。
数据和权重保留在 Git 之外；当前上游模型与语料具有研究/非商业使用限制，不应视为已具备商业发布许可。

## macOS 系统输入法「默鸣唇语」

macOS 14+ 需要 Xcode 命令行工具和 just（可用 `brew install just` 安装）。在仓库根目录运行 `just` 查看全部命令。

```sh
just setup     # 首次准备 Python 依赖和模型，试用模拟候选可跳过
just install   # 编译、签名、安装并启用原生输入法
just status    # 检查签名及系统输入源状态
```

`just setup` 需要 Python 3.11、uv、Git 和 curl。日常修改代码后，先切换至其他输入法，运行 `just dev` 更新，再重新选择默鸣。只编译用 `just build`，运行全部测试用 `just test`。

在输入法菜单选择「默鸣唇语」，按 **⌥⇧ 回车** 试用模拟候选。按 **⌥ 回车** 开始本地识别，看到采集提示后做口型，再按 **⌥ 回车** 结束。数字 1–3 选句，空格或回车确认，Esc 取消。无需启动菜单栏 App 或授予辅助功能权限。详见[安装与验证](docs/macos-ime.md)。

## 在光标处输入（macOS 菜单栏 App）

在 Apple Silicon Mac（macOS 14+）安装 Xcode 命令行工具。先试模拟候选，只需要 Swift。

```sh
./scripts/build-macos.sh
open artifacts/LipLark.app
```

从菜单栏的 LipLark 菜单选择「打开辅助功能设置…」，在系统设置中启用 LipLark。若列表里找不到它，点默鸣菜单的「在访达中显示默鸣」，将选中的 LipLark.app 拖入辅助功能列表，或通过列表下方的「+」添加。再次打开默鸣菜单可检查授权状态。在「文本编辑」普通文本框中按住 **⌥ 空格**，松开查看最多三条候选。点击候选行或按 **⌥1 / ⌥2 / ⌥3** 切换，点击上方文字修改。每条修改仅在本次预览中保留。**回车确认一次，Esc 取消**。切换前台应用、输入框、选区或目标文本内容会取消。模拟模式使用固定文字。

启用本地识别前安装 Python 3.11、uv、Git、curl，在仓库根目录执行以下命令。App 引用本地环境与模型目录，默认路径分别为 `.venv/bin/python`、`.models`。构建时可指定 `LIPLARK_PYTHON` 和 `LIPLARK_MODELS` 的绝对路径。

```sh
uv sync --locked
./setup-model.sh
```

菜单选「使用摄像头识别」并允许访问摄像头，等模型就绪再按住快捷键。首帧有效嘴部画面就绪、看到「请无声说一句话」后开始，单句控制在 10 秒内，松开结束采集。候选逐次确认。默认本机识别，App 不存储视频、裁剪或候选。参见[使用与验收](docs/macos-input.md)及[离线对照](docs/macos-input.md#离线对照)。

```sh
uv run --locked python -m runtime.service --video sample.mp4
```

## 旧版自动写入脚本（macOS）

双击仓库里的 `唇语输入.command`，或在终端执行 `./唇语输入.command`。模型加载后，看到倒计时提示时，在五秒内点击目标文本框（例如「文本编辑」中的空白文档）。首次使用时按系统提示授予辅助功能与摄像头权限。这个入口需要系统提供的 Swift 命令行工具。

面向摄像头无声说普通话。程序每秒尝试生成临时字幕并显示在启动终端，每三秒将定稿文字插入绑定的文本框，光标处有选区时替换选区。嘴唇开合变化过小时跳过该段。写入前会核对焦点，目标已变更时结束输入。回到启动终端按 Ctrl+C 停止。部分应用的自定义编辑器不支持辅助功能写入，密码框也不作为目标。

## 运行命令行原型

需要 Apple Silicon Mac（macOS 14+）、Python 3.11、Git、curl 和 uv。仓库使用 `pyproject.toml` 和 `uv.lock` 管理依赖，当前锁定 PyTorch 2.16.0。安装步骤会下载依赖及约 963 MiB 的普通话模型权重。运行识别时仅使用本地 CPU，无需 API Key，摄像头和文件输入均只读取图像。

```sh
uv sync --locked
./setup-model.sh
uv run --locked python -m runtime.legacy_cli --camera 0
```

在终端按 Ctrl+C 结束。macOS 首次使用时需要允许终端访问摄像头。可用以下命令回放文件，或用人工逐字稿测量字符错误率。评估忽略空白，标点参与计分。

```sh
uv run --locked python -m runtime.legacy_cli --video sample.mp4
uv run --locked python -m runtime.legacy_cli --video sample.mp4 --reference '人工逐字稿'
```

## 视频流方案

参考 Skydive 在处理过程中持续接收实时画面的方式，将视频采集、模型推理和字幕更新拆为可独立运行的环节。模型按自身能力处理连续帧或重叠时间窗，界面在下一批画面到达时仍能更新字幕。 [OpenAI 的 Skydive 技术说明](https://openai.com/index/meet-skydive/#how-we-built-this)

```text
摄像头 / 本地视频 → 带时间戳的视频帧 → 面部跟踪与嘴部裁剪
                                      ↓
带时间戳的字幕 ← 临时结果合并与定稿 ← 纯视觉 VSR 推理
```

- **采集与预处理**。按时间顺序保留模型所需帧率下的口部帧。使用有界缓冲，处理过载或跟踪中断时丢弃过期数据，并在时序断点重置模型输入窗口。
- **模型推理**。支持流式推理的模型可保留会话状态。仅支持片段推理的模型可用滑动窗口验证实时效果，并合并相邻窗口的重叠输出。
- **字幕输出**。临时字幕允许修订，已定稿字幕保持稳定。嘴部被遮挡、离开画面或模型无法识别时，暂停输出并显示对应状态。

## 当前实现与验证

旧版 CLI 使用 MediaPipe 跟踪单张脸，按眼睛、鼻子和嘴角估计仿射变换，截取 88 × 88 灰度嘴部图。CNVSRC 纯视觉模型按 25 fps 输入，使用联合 CTC / attention 解码，beam size 为 5。每秒尝试输出当前段的临时字幕，每三秒定稿，文件结束时处理尾段。固定分段可能截断词语。摄像头模式下推理积压会跳过更新并报告丢弃的整段数。

模型使用 CNVSRC-Multi 权重，上游代码固定为 `91f85db`。安装脚本校验权重 SHA-256。上游许可限制研究和对比评估用途。[上游仓库和许可](https://github.com/DataoceanAI/CNVSRC2023Baseline/blob/91f85db4dcb8f7036d662e1538ce7c8a9c8a7804/LICENSE) · [权重](https://huggingface.co/DataOceanAI/CNVSRC2023Baseline)

在 Apple M3 Pro 上，对 Chinese-LiPS 测试集片段 `141_20_M_DZJJ_200` 移除音轨后运行，参考文字为「感谢大家」（评估时去掉句号），定稿为「一定要点上」，CER 为 125%。离线回放处理约 40 帧/秒，首次临时字幕和定稿分别在开始处理后约 0.40 秒和 0.72 秒输出。离线回放按解码速度读取，摄像头还需要等待相应时长的画面。纯黑视频进入等待状态，无字幕输出。[Chinese-LiPS 数据集](https://huggingface.co/datasets/BAAI/Chinese-LiPS)

普通话准确率和摄像头实测延迟仍待验证。当前人脸关键点跟踪可检测人脸丢失，多人入镜时暂停；部分嘴部遮挡或静止口型仍可能触发误识别。原始视频与字幕默认仅在内存中处理，字幕打印到终端。

## 实验性 Audio-Visual Qwen3-ASR

`models/av_asr.py` 是独立研究模型入口，旧 `av_asr.py` 仍兼容历史训练脚本；默认 CLI 不变。
它复用冻结的 Qwen3-ASR-0.6B 与 CNVSRC 2025 视觉编码器，新增时序 VideoProjector
（视觉 768 维 → 解码器 1024 维）以及仅视频条件启用的轻量 LoRA。视频模式独立生成视觉 token，
不生成 WAV、不调用音频 encoder/projector；音频模式保持原生 prompt 和 Qwen 权重不变。
音频+视频可同时作为输入。视频起止标记是本地可训练的连续 embedding，不假称官方 tokenizer 新增视频 token。

```python
from models.av_asr import AudioVisualASR

# base 和 tokenizer 是已加载的 Qwen3-ASR-0.6B-hf（Transformers），
# visual_encoder 为加载冻结的 CNVSRC 2025 encoder（可选）。
av = AudioVisualASR(base, tokenizer, visual_encoder=visual_encoder)
av.load_adapter_state(checkpoint["adapter"])
# video_features: [1,T,768]；audio_features: [1,T,896] 为原生声学编码输出。
text, truncated = av.transcribe(video_features=video_features)
text, truncated = av.transcribe(audio_features=audio_features)
text, truncated = av.transcribe(video_features=video_features, audio_features=audio_features)
```

当前原型限 batch=1、单线程顺序调用；LoRA 开关随输入模态变化。
在已经准备本地实验模型和依赖的 Mac 上，运行模块单元测试：
`uv run --locked python -m unittest discover -s tests -p 'test_av_asr.py'`。
实验训练及评估使用现有独立 uv Transformers 5.27.1 环境、缓存特征和任务日志；
未接入实时摄像头或光标输入，最终验收前不作为默认识别器。
参见 [研究记录](docs/mandarin-visual-speech-research.md)。

后续调优步骤见 [AV-ASR 训练计划](docs/av-asr-training-plan.md)。

## License / 许可证

The original LipLark source code is licensed under [Apache License 2.0](LICENSE). Third-party dependencies, model checkpoints, training datasets, and their derivatives remain subject to their own terms. This license does not grant commercial rights to research-only or non-commercial model/data assets.

LipLark 自有源代码采用 Apache-2.0 许可证。第三方模型、权重、数据集及其衍生物仍遵守各自许可，不能因本仓库的代码许可证而取得额外商用授权。

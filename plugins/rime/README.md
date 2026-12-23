# librime-visual（设计阶段，尚未实现）

可选 Rime 适配层，依赖本地视觉服务协议，不依赖训练代码。拟通过 Processor 触发/取消识别，Translator 提供候选词句，Filter 可选结合上下文与用户词库；异步刷新需验证鼠须管前端支持。

第一步使用模拟服务返回三条候选，验证候选展示、人工确认、切换输入上下文后拒绝迟到结果。不得假定安装 YAML 即可加载原生 dylib；按上游构建及签名要求进行。

参考：[librime sample plugin](https://github.com/rime/librime-sample) · [Squirrel build](https://github.com/rime/squirrel/blob/master/INSTALL.md) · [asynchronous UI discussion](https://github.com/rime/squirrel/issues/1124)。

# CUDA 实验温控

共享的 `CudaGuard` 按单卡 RTX 2080 Ti 工作站设置阈值。通过 CUDA 逻辑设备 0 的 UUID 绑定 NVML 和 `nvidia-smi`，支持 `CUDA_VISIBLE_DEVICES` 重映射；无法识别 UUID 时拒绝运行。多卡工作站仍按每个进程使用一张 GPU 设计，阈值并非所有显卡的通用安全上限。

启动时温度须低于 65°C。运行中按调用采样，两次常规查询至少间隔 1 秒，最终检查强制重新采样。温控依赖调用检查点，并非后台硬实时监控。原先达到 82°C 即停止，现在达到 84°C 告警，降到 83°C 以下才重新允许告警。连续采样达到 85°C 满 15 秒，或单次达到 86°C 时停止。低于 85°C 的样本会清零高温计时。

设置 `LIPLARK_THERMAL_PACE=1` 后，每次运行中调用守卫时先同步已初始化的 CUDA 并通过 NVML 读温度。达到 65°C 暂停，每 0.5 秒复测，降到 55°C 或以下恢复。达到 80°C 或等待 120 秒仍未冷却会终止实验。需要 Linux NVIDIA 驱动提供的 `libnvidia-ml.so.1`。风扇和功率由原有系统配置控制。

[批处理示例](../examples/README.md#cuda-批处理温控)中，累积模式还会在微批次之间检查温度，smoke 也在主要计算阶段之间检查，并在完成前强制采样。结果 JSON 的 `thermal.paced` 表示是否启用。启用时，`thermal_pauses`、`thermal_pause_seconds` 和 `peak_measured_temp` 覆盖预热和计时两个阶段。吞吐量按预热后 100 个样本的耗时计算，包含计时段内的冷却和最后一次温度检查。比较结果时应使用相同的温控设置。

在装有 PyTorch 的 Python 3.11 环境中运行 `python -m unittest discover -s tests -p 'test_thermal_pacing.py'`。测试模拟传感器和时钟。

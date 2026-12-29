import unittest
from unittest.mock import Mock, patch

from training.evaluation.cuda_native_runtime import CudaGuard
from training.evaluation.thermal_pacing import ThermalPacer


GPU_UUID = "GPU-12345678-abcd-1234-abcd-123456789abc"


class GuardTests(unittest.TestCase):
    def setUp(self):
        self.enterContext(patch.dict("os.environ", LIPLARK_THERMAL_PACE="0"))
        self.props = self.enterContext(patch("torch.cuda.get_device_properties", return_value=Mock(uuid=GPU_UUID[4:])))
        self.guard = CudaGuard(".")
        self.clock = self.enterContext(patch("time.monotonic", return_value=100))
        self.sensor = self.enterContext(patch("subprocess.check_output"))
        self.enterContext(patch("shutil.disk_usage", return_value=Mock(free=30 * 2**30)))
        self.enterContext(patch("pathlib.Path.read_text", return_value=(
            "MemAvailable: 500\nMemTotal: 1000\nSwapTotal: 0\nSwapFree: 0\n"
        )))

    def sample(self, temp, start=False):
        self.sensor.return_value = f"{temp}, 100, 4096"
        return self.guard(start=start)

    def test_start_and_hard_limits(self):
        self.assertIsNone(self.guard.pacer)
        self.sample(64, start=True)
        self.assertIn(f"--id={GPU_UUID}", self.sensor.call_args.args[0])
        self.props.assert_called_once_with(0)
        with self.assertRaisesRegex(RuntimeError, "resource guard"):
            self.sample(65, start=True)
        self.clock.return_value = 101
        with patch("builtins.print"), self.assertRaisesRegex(RuntimeError, "resource guard"):
            self.sample(86)

    def test_poll_warning_and_sustained_limit(self):
        with patch("builtins.print") as warning:
            self.assertTrue(self.sample(84)["gpu_temp_warn"])
            self.sample(84)
            self.sensor.assert_called_once()
            self.clock.return_value = 101
            self.sample(85)
            self.clock.return_value = 115
            self.assertEqual(self.sample(84)["gpu_hot_seconds"], 0)
            warning.assert_called_once()
            self.clock.return_value = 116
            self.sample(85)
            self.clock.return_value = 131
            with self.assertRaisesRegex(RuntimeError, "resource guard"):
                self.sample(85)

    def test_pacing_precedes_cached_metrics(self):
        with patch.dict("os.environ", LIPLARK_THERMAL_PACE="1"), patch(
            "training.evaluation.thermal_pacing.ThermalPacer"
        ) as pacer:
            guard = CudaGuard(".")
            pacer.assert_called_once_with(GPU_UUID)
            self.sensor.return_value = "50, 100, 4096"
            guard(start=True)
            pacer.return_value.before_step.assert_not_called()
            guard()
            pacer.return_value.before_step.assert_called_once()
            self.sensor.assert_called_once()


    def test_missing_uuid_fails_closed(self):
        self.props.return_value.uuid = None
        with self.assertRaisesRegex(RuntimeError, "UUID"):
            CudaGuard(".")

    def test_forced_final_sample_bypasses_cache(self):
        self.sample(60, start=True)
        self.sensor.return_value = "86, 100, 4096"
        with patch("builtins.print"), self.assertRaisesRegex(RuntimeError, "resource guard"):
            self.guard(force=True)
        self.assertEqual(self.sensor.call_count, 2)

    def test_invalid_sensor_fails_closed(self):
        self.sensor.return_value = "nan, 100, 4096"
        with self.assertRaisesRegex(RuntimeError, "Invalid GPU sensor"):
            self.guard(start=True)


class PacerTests(unittest.TestCase):
    def setUp(self):
        lib = Mock()
        lib.nvmlInit_v2.return_value = lib.nvmlDeviceGetHandleByUUID.return_value = 0
        self.enterContext(patch("ctypes.CDLL", return_value=lib))
        self.enterContext(patch("atexit.register"))
        self.enterContext(patch("torch.cuda.is_initialized", return_value=True))
        self.sync = self.enterContext(patch("torch.cuda.synchronize"))
        self.clock = self.enterContext(patch("time.monotonic"))
        self.sleep = self.enterContext(patch("time.sleep"))
        self.enterContext(patch("builtins.print"))
        self.pacer = ThermalPacer(GPU_UUID)
        self.lib = lib
        self.read = lib.nvmlDeviceGetTemperature

    def temperatures(self, *values):
        samples = iter(values)

        def read(handle, sensor, output):
            output._obj.value = next(samples)
            return 0

        self.read.side_effect = read

    def test_pause_until_resume_and_record_metrics(self):
        self.temperatures(64, 65, 56, 55)
        self.clock.side_effect = [0, 0, 0.5, 1]
        self.pacer.before_step()
        self.sleep.assert_not_called()
        self.pacer.before_step()
        self.assertEqual(self.sync.call_count, 2)
        self.sync.assert_called_with(0)
        self.assertEqual(self.lib.nvmlDeviceGetHandleByUUID.call_args.args[0], GPU_UUID.encode())
        metrics = self.pacer.metrics()
        self.assertEqual(metrics["thermal_pauses"], 1)
        self.assertEqual(metrics["thermal_pause_seconds"], 1)
        self.assertEqual(metrics["peak_measured_temp"], 65)

    def test_stop_during_cooldown(self):
        self.temperatures(65, 80)
        self.clock.return_value = 0
        with self.assertRaisesRegex(RuntimeError, "emergency stop"):
            self.pacer.before_step()

    def test_cooldown_timeout(self):
        self.temperatures(65, 60)
        self.clock.side_effect = [0, 0, 120]
        with self.assertRaisesRegex(RuntimeError, "cooldown exceeds"):
            self.pacer.before_step()

    def test_cooldown_cannot_resume_after_deadline(self):
        self.temperatures(65, 55)
        self.clock.side_effect = [0, 119.9, 120.4]
        with self.assertRaisesRegex(RuntimeError, "cooldown exceeds"):
            self.pacer.before_step()

    def test_invalid_thresholds(self):
        with self.assertRaises(ValueError):
            ThermalPacer(GPU_UUID, resume=65)

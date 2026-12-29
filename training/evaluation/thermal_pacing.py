"""Optional conservative thermal pacing for local CUDA optimization.
Does not modify power or fan controls. Timings include cooling pauses.
"""
import atexit
import ctypes as C
import math
import time

class ThermalPacer:
    def __init__(self, gpu_uuid, stop=80, pause=65, resume=55, max_pause=120):
        self.stop,self.pause,self.resume,self.max_pause=stop,pause,resume,max_pause
        if not (0 <= self.resume < self.pause < self.stop <= 82 and math.isfinite(max_pause) and max_pause > 0):
            raise ValueError("Invalid thermal pacing thresholds or timeout")
        self.lib=C.CDLL("libnvidia-ml.so.1")
        self.lib.nvmlErrorString.restype=C.c_char_p
        self._ck(self.lib.nvmlInit_v2())
        self.handle=C.c_void_p()
        try:
            self._ck(self.lib.nvmlDeviceGetHandleByUUID(gpu_uuid.encode("ascii"),C.byref(self.handle)))
        except BaseException:
            self.lib.nvmlShutdown()
            raise
        atexit.register(self.lib.nvmlShutdown)
        self.pauses=0;self.pause_seconds=0.;self.peak_temp=0.
    def _ck(self,code):
        if code:raise RuntimeError(self.lib.nvmlErrorString(code).decode())
    def temperature(self):
        v=C.c_uint()
        self._ck(self.lib.nvmlDeviceGetTemperature(self.handle,0,C.byref(v)))
        t=float(v.value);self.peak_temp=max(self.peak_temp,t)
        if t>=self.stop:raise RuntimeError(f"Thermal pacing emergency stop at {t}C")
        return t
    def before_step(self):
        import torch
        # Flush only this process's queued kernels before reading the physical sensor.
        if torch.cuda.is_initialized():torch.cuda.synchronize(0)
        t=self.temperature()
        if t < self.pause:return
        started=time.monotonic();self.pauses+=1
        print(f"CUDA thermal pacing: pausing at {t:.0f}C, resume <= {self.resume}C",flush=True)
        while t>self.resume:
            if time.monotonic()-started>=self.max_pause:
                raise RuntimeError(f"Thermal pacing cooldown exceeds {self.max_pause}s")
            time.sleep(.5);t=self.temperature()
        elapsed=time.monotonic()-started
        if elapsed>self.max_pause:
            raise RuntimeError(f"Thermal pacing cooldown exceeds {self.max_pause}s")
        self.pause_seconds+=elapsed
        print(f"CUDA thermal pacing: cooled to {t:.0f}C in {elapsed:.2f}s",flush=True)
    def metrics(self):
        return dict(paced=True,thermal_pauses=self.pauses,thermal_pause_seconds=self.pause_seconds,peak_measured_temp=self.peak_temp,pause_c=self.pause,resume_c=self.resume,stop_c=self.stop)

"""CUDA runtime for local workstation experiments; no remote API or audio inference."""
from pathlib import Path
from types import SimpleNamespace
import math, os, shutil, subprocess, time
import torch

def load_qwen(model_dir: Path):
    from transformers import AutoTokenizer,Qwen3ASRForConditionalGeneration
    assert torch.cuda.is_available()
    device=torch.device("cuda:0")
    model,info=Qwen3ASRForConditionalGeneration.from_pretrained(model_dir,local_files_only=True,trust_remote_code=False,dtype=torch.float32,attn_implementation="eager",output_loading_info=True)
    assert not any(info.get(k) for k in ("missing_keys","mismatched_keys","unexpected_keys")),info
    model.eval().requires_grad_(False)
    model.model.language_model.to(device)
    model.model.multi_modal_projector.to(device)
    model.lm_head.to(device)
    tok=AutoTokenizer.from_pretrained(model_dir,local_files_only=True,trust_remote_code=False)
    proj=model.model.multi_modal_projector
    assert proj.linear_1.in_features==896 and proj.linear_2.out_features==1024
    prefix=tok.encode('<|im_start|>system\n<|im_end|>\n<|im_start|>user\n<|audio_start|>',add_special_tokens=False)
    suffix=tok.encode('<|audio_end|><|im_end|>\n<|im_start|>assistant\nlanguage Chinese<asr_text>',add_special_tokens=False)
    for s in ('<|audio_start|>','<|audio_end|>','<asr_text>','<|im_end|>'):
        assert len(tok.encode(s,add_special_tokens=False))==1,s
    eot=tok.convert_tokens_to_ids('<|im_end|>');stop_ids={eot,*model.generation_config.eos_token_id}
    def embed(ids):return model.model.language_model.get_input_embeddings()(torch.tensor([ids],device=device,dtype=torch.long))
    pre,suf=embed(prefix),embed(suffix)
    return SimpleNamespace(model=model,tok=tok,proj=proj,pre=pre,suf=suf,embed=embed,stop_ids=stop_ids,eot=eot,device=device)

# RTX 2080 Ti reports target 84 C, max operating 89 C, slowdown 91 C.
# Start cool; allow normal target operation, but stop well before the maximum.
CUDA_TEMP_START_MAX = 65.0
CUDA_TEMP_WARN = 84.0
CUDA_TEMP_SUSTAINED = 85.0
CUDA_TEMP_SUSTAINED_SECONDS = 15.0
CUDA_TEMP_HARD_MAX = 86.0
CUDA_POLL_SECONDS = 1.0

def cuda_device_uuid():
    """Identify the physical GPU behind the experiments' logical cuda:0."""
    from uuid import UUID
    raw = getattr(torch.cuda.get_device_properties(0), "uuid", None)
    try:
        return "GPU-" + str(UUID(str(raw).removeprefix("GPU-")))
    except ValueError as exc:
        raise RuntimeError("Cannot resolve CUDA device 0 UUID; refusing unbound GPU monitoring") from exc


class CudaGuard:
    """Host RAM, VRAM, temperature, disk; bounded polling avoids a subprocess each token."""
    def __init__(self,run):
        self.run=Path(run);self.last=None;self.metrics={}
        self.gpu_uuid=cuda_device_uuid()
        self.hot_since=None;self.warned=False
        self.pacer=None
        if os.environ.get("LIPLARK_THERMAL_PACE")=="1":
            from training.evaluation.thermal_pacing import ThermalPacer
            self.pacer=ThermalPacer(self.gpu_uuid)
    def __call__(self,start=False,*,force=False):
        if self.pacer and not start:self.pacer.before_step()
        if not start and not force and self.last is not None and time.monotonic()-self.last<CUDA_POLL_SECONDS:return self.metrics
        self.last=None  # Never reuse a cached success after a failed fresh sample.
        mem={k:int(v.split()[0]) for l in Path("/proc/meminfo").read_text().splitlines() if ":" in l for k,v in [l.split(":",1)]}
        avail=mem["MemAvailable"]/mem["MemTotal"];swap=(mem["SwapTotal"]-mem["SwapFree"])/1024
        disk=shutil.disk_usage(self.run).free/2**30
        line=subprocess.check_output(["nvidia-smi",f"--id={self.gpu_uuid}","--query-gpu=temperature.gpu,memory.used,memory.total","--format=csv,noheader,nounits"],text=True,timeout=5).strip()
        temp,used,total=map(float,line.split(","))
        if not all(math.isfinite(v) for v in (temp,used,total)) or not (0<=temp<=150 and 0<=used<=total and total>0):
            raise RuntimeError(f"Invalid GPU sensor data for {self.gpu_uuid}: {line}")
        self.metrics=dict(gpu_uuid=self.gpu_uuid,host_available=avail,swap_mib=swap,disk_gib=disk,gpu_temp=temp,gpu_used_mib=used,gpu_total_mib=total)
        now=time.monotonic()
        if temp>=CUDA_TEMP_SUSTAINED:
            if self.hot_since is None:self.hot_since=now
        else:self.hot_since=None
        hot_seconds=0. if self.hot_since is None else now-self.hot_since
        self.metrics.update(gpu_temp_warn=temp>=CUDA_TEMP_WARN,gpu_hot_seconds=hot_seconds,
                            gpu_temp_hard_limit=CUDA_TEMP_HARD_MAX)
        if temp>=CUDA_TEMP_WARN and not self.warned:
            print(f"CUDA thermal warning: {temp:.2f} C (target 84 C; stop {CUDA_TEMP_HARD_MAX:.0f} C)",flush=True)
            self.warned=True
        elif temp<CUDA_TEMP_WARN-1:self.warned=False
        if (avail<(.35 if start else .25) or swap>256 or disk<20 or total-used<768
                or (start and temp>=CUDA_TEMP_START_MAX) or temp>=CUDA_TEMP_HARD_MAX
                or hot_seconds>=CUDA_TEMP_SUSTAINED_SECONDS):
            raise RuntimeError(f"CUDA resource guard stopped: {self.metrics}")
        self.last=time.monotonic();return self.metrics

"""Verify actual CNVSRC audio/visual architecture and checkpoint contents.
No training, no inference claim for randomly initialized audio front end.
Use dataset locally; no network, camera, or weight writes.
"""
import argparse
import io
import json
from pathlib import Path
import sys
import wave
import zipfile
import torch
import yaml
import numpy as np

def main():
    p = argparse.ArgumentParser()
    p.add_argument("--dataset", type=Path, required=True)
    args = p.parse_args()
    base = args.dataset.resolve()
    src = base / "cnvsrc2025-source/VSR"
    sys.path.insert(0, str(src))
    from espnet.nets.pytorch_backend.transformer.encoder import Encoder
    from espnet.nets.pytorch_backend.e2e_asr_transformer import E2E
    torch.set_num_threads(2)
    cfg = yaml.safe_load((src / "conf/test_cnvsrc-multi.yaml").read_text())["model"]
    tokens = ["<blank>", *dict.fromkeys(x.split()[0] for x in (src/"datamodule/char_units.txt").read_text().splitlines() if x.strip()), "<eos>"]
    # Reuse the exact visual configuration except modality. Official audio config
    # lacks reverse decoder settings; use original visual decoder unchanged.
    vcfg = dict(cfg["visual_backbone"])
    acfg = dict(vcfg, transformer_input_layer="conv1d", a_upsample_ratio=1)
    model = E2E(len(tokens), argparse.Namespace(**acfg)).eval()
    weights = torch.load(base/"cnvsrc2025-multi.pth", map_location="cpu", weights_only=True)
    state = model.state_dict()
    compatible = {k:v for k,v in weights.items() if not k.startswith("encoder.frontend.") and k in state and v.shape == state[k].shape}
    missing, unexpected = model.load_state_dict(compatible, strict=False)
    assert not unexpected and all(k.startswith("encoder.frontend.") for k in missing), (missing,unexpected)
    print(json.dumps({
        "visual_checkpoint_keys":len(weights),
        "visual_frontend_conv3d":any(k.startswith("encoder.frontend.") and v.ndim==5 for k,v in weights.items()),
        "audio_frontend_pretrained":False,
        "transferred_non_frontend_tensors":len(compatible),
        "new_audio_frontend_tensors":len(missing),
        "new_audio_frontend_parameters":sum(t.numel() for t in model.encoder.frontend.parameters()),
        "vocabulary":len(tokens),"hidden":vcfg["adim"],"conformer_blocks":vcfg["elayers"],
    }),flush=True)
    assert torch.backends.mps.is_available()
    with zipfile.ZipFile(base/"processed_train.zip") as z:
        name = next(n for n in z.namelist() if n.endswith(".wav"))
        with wave.open(io.BytesIO(z.read(name))) as w:
            assert (w.getframerate(),w.getnchannels(),w.getsampwidth()) == (16000,1,2)
            samples = np.frombuffer(w.readframes(min(w.getnframes(),32000)),dtype="<i2").copy()
    x = torch.from_numpy(samples).float().div_(32768.)
    # Crop to whole 640-sample/40ms frames using upstream frontend convention.
    x = x[:len(x)//640*640]
    with torch.inference_mode():
        model.encoder.to("mps")
        h, _ = model.encoder(x[None,:,None].to("mps"),None)
        assert h.shape == (1,len(x)//640,768), h.shape
        assert torch.isfinite(h).all()
    print(json.dumps({"audio_input_samples":len(x),"output_shape":list(h.shape),"device":str(h.device),"status":"preflight_only_untrained_audio_frontend"}))
if __name__ == "__main__":
    main()

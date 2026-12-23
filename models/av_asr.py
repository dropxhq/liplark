"""Experimental Qwen3-ASR extension with independent video tokens.

The base ASR's audio path remains unchanged. The video path accepts frozen
lip features or a normalized mouth-frame sequence through an injected encoder.
No acoustic reconstruction or audio dependency when only video is supplied.
"""
from __future__ import annotations
import torch
from torch import nn
from torch.nn import functional as F


class VideoProjector(nn.Module):
    """Compress frame features and project directly to decoder embedding space."""
    def __init__(self, hidden=1024):
        super().__init__()
        self.norm=nn.LayerNorm(768)
        self.inp=nn.Linear(768,512)
        self.conv=nn.Conv1d(512,512,5,padding=2,groups=4)
        self.attn=nn.MultiheadAttention(512,8,batch_first=True)
        self.ff=nn.Sequential(nn.LayerNorm(512),nn.Linear(512,1024),nn.GELU(),nn.Linear(1024,512))
        self.out=nn.Sequential(nn.LayerNorm(512),nn.Linear(512,hidden))
        nn.init.normal_(self.out[-1].weight,std=.02)
        nn.init.zeros_(self.out[-1].bias)

    def forward(self, frames):
        if frames.ndim!=3 or frames.shape[-1]!=768 or frames.shape[1]==0:
            raise ValueError("Expected [batch, frame, 768] nonempty visual features")
        # 25fps video -> about 12.5 time-aware visual tokens/sec; no audio length needed.
        length=(frames.shape[1]+1)//2
        x=self.inp(self.norm(frames))
        x=F.interpolate(x.transpose(1,2),size=length,mode="linear",align_corners=False).transpose(1,2)
        x=x+self.conv(x.transpose(1,2)).transpose(1,2)
        i=torch.arange(length,device=x.device)
        mask=(i[:,None]-i[None,:]).abs()>12
        x=x+self.attn(x,x,x,attn_mask=mask,need_weights=False)[0]
        return self.out(x+self.ff(x))

    def init_temporal_from_alignment(self, state):
        """Reuse learned visual temporal trunk, deliberately leave direct output new."""
        current=self.state_dict()
        shared={k:v for k,v in state.items() if not k.startswith("out.") and k in current and v.shape==current[k].shape}
        expected={k for k in current if not k.startswith("out.")}
        if set(shared)!=expected:
            raise ValueError("Incompatible temporal backbone")
        current.update(shared);self.load_state_dict(current,strict=True)


class VideoLoRALinear(nn.Module):
    """Video-conditioned low-rank update. Audio-only bypasses it exactly."""
    def __init__(self, base, rank=8, alpha=16):
        super().__init__()
        self.base=base.requires_grad_(False)
        self.a=nn.Parameter(torch.empty(rank,base.in_features,device=base.weight.device,dtype=base.weight.dtype))
        self.b=nn.Parameter(torch.zeros(base.out_features,rank,device=base.weight.device,dtype=base.weight.dtype))
        nn.init.kaiming_uniform_(self.a,a=5**.5)
        self.scale=alpha/rank;self.active=False
    def forward(self,x):
        y=self.base(x)
        return y+self.scale*F.linear(F.linear(x,self.a),self.b) if self.active else y


class AudioVisualASR(nn.Module):
    """Explicit audio, video, or paired audio/video entry point on Qwen3-ASR.

    'audio_features' are the original audio encoder's pre-projection states;
    'video_features' are chronological CNVSRC states. A video-only call never
    invokes the acoustic encoder or projector. This experimental wrapper does
    not change official tokenizer vocabulary or original weights.
    """
    def __init__(self, base, tokenizer, visual_encoder=None, lora_layers=8, rank=8):
        super().__init__()
        self.base=base.eval().requires_grad_(False)
        self.tokenizer=tokenizer
        self.visual_encoder=visual_encoder
        if visual_encoder is not None: visual_encoder.eval().requires_grad_(False)
        text_model=base.model.language_model
        weight=text_model.get_input_embeddings().weight
        self.video_projector=VideoProjector(weight.shape[1]).to(weight.device,weight.dtype)
        self.lora_layers=lora_layers;self.rank=rank
        self.loras=[]
        if lora_layers:
            for layer in text_model.layers[-lora_layers:]:
                for key in ("q_proj","v_proj"):
                    module=VideoLoRALinear(getattr(layer.self_attn,key),rank=rank)
                    setattr(layer.self_attn,key,module);self.loras.append(module)
        self.eot=tokenizer.convert_tokens_to_ids("<|im_end|>")
        self.stop_ids={self.eot,*base.generation_config.eos_token_id}
        self.prefix=self.encode_text("<|im_start|>system\n<|im_end|>\n<|im_start|>user\n")
        self.suffix=self.encode_text("<|im_end|>\n<|im_start|>assistant\nlanguage Chinese<asr_text>")
        self.audio_start=self.encode_text("<|audio_start|>")
        self.audio_end=self.encode_text("<|audio_end|>")
        # Distinct trainable continuous video delimiters, not pretend official video token IDs.
        self.video_start=nn.Parameter(self.embed(self.audio_start).detach().clone())
        self.video_end=nn.Parameter(self.embed(self.audio_end).detach().clone())

    def encode_text(self,s):
        return self.tokenizer.encode(s,add_special_tokens=False)

    def embed(self,ids):
        dev=self.base.model.language_model.get_input_embeddings().weight.device
        return self.base.model.language_model.get_input_embeddings()(torch.tensor([ids],device=dev,dtype=torch.long))

    def video_active(self,active):
        for lora in self.loras:lora.active=active

    @torch.no_grad()
    def encode_audio(self,input_features,input_features_mask):
        return self.base.model.audio_tower(input_features=input_features,input_features_mask=input_features_mask).last_hidden_state[None]

    @torch.no_grad()
    def encode_video(self,normalized_mouth_frames):
        if self.visual_encoder is None:
            raise ValueError("Supply a visual encoder to accept raw normalized mouth frames")
        f,_=self.visual_encoder(normalized_mouth_frames,None)
        return f

    def context(self, *, video_features=None, audio_features=None):
        if video_features is None and audio_features is None:
            raise ValueError("At least one input modality is required")
        self.video_active(video_features is not None)
        parts=[self.embed(self.prefix)]
        if audio_features is not None:
            if audio_features.ndim!=3 or audio_features.shape[0]!=1 or audio_features.shape[-1]!=896:
                raise ValueError("Expected [1, time, 896] acoustic states")
            parts.extend((self.embed(self.audio_start),self.base.model.multi_modal_projector(audio_features),self.embed(self.audio_end)))
        if video_features is not None:
            if video_features.shape[0]!=1:raise ValueError("Pilot supports batch=1")
            parts.extend((self.video_start,self.video_projector(video_features),self.video_end))
        parts.append(self.embed(self.suffix))
        return torch.cat(parts,dim=1)

    def transcription_loss(self,text,*,video_features=None,audio_features=None):
        ids=self.encode_text(text)+[self.eot]
        x=torch.cat((self.context(video_features=video_features,audio_features=audio_features),self.embed(ids[:-1])),dim=1)
        y=torch.tensor(ids,device=x.device,dtype=torch.long)
        logits=self.base(inputs_embeds=x,use_cache=False,logits_to_keep=len(ids)).logits
        per=F.cross_entropy(logits.float().reshape(-1,logits.shape[-1]),y,reduction="none")
        weights=torch.ones_like(per);weights[-1]=2
        return (per*weights).sum()/weights.sum()

    @torch.no_grad()
    def transcribe(self,*,video_features=None,audio_features=None,max_new_tokens=96):
        x=self.context(video_features=video_features,audio_features=audio_features);cache=None;ids=[]
        for _ in range(max_new_tokens):
            o=self.base(inputs_embeds=x,cache=cache,use_cache=True,logits_to_keep=1)
            cache=o.cache;k=int(o.logits[0,-1].argmax())
            if k in self.stop_ids:break
            ids.append(k);x=self.embed([k])
        return self.tokenizer.decode(ids,skip_special_tokens=True),len(ids)==max_new_tokens

    def adapter_state(self):
        return {k:v.detach().cpu() for k,v in self.named_parameters() if v.requires_grad}

    def load_adapter_state(self,state):
        current={k:v for k,v in self.named_parameters() if v.requires_grad}
        if set(current)!=set(state):raise ValueError("Adapter parameter names do not match")
        with torch.no_grad():
            for k,v in current.items():
                if v.shape!=state[k].shape:raise ValueError(f"Shape mismatch: {k}")
                v.copy_(state[k])

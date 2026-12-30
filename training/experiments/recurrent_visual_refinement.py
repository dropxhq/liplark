"""An experimental, frame-preserving refinement of frozen visual features.

All frames in a batch must be valid and equally long. Process variable-length
clips separately to avoid introducing padded temporal context. This is a
research module, not part of the deployed recognition or camera pipeline.
"""

import argparse
import copy
import json
import math

import torch
from torch import nn
from torch.nn import functional as F


class ResidualTemporalBlock(nn.Module):
    """Read the original and current feature states, then add a residual."""

    def __init__(
        self,
        feature_dim: int = 768,
        bottleneck: int = 256,
        kernel_size: int = 7,
        residual_scale: float = 0.25,
    ):
        super().__init__()
        if (
            type(feature_dim) is not int
            or feature_dim < 1
            or type(bottleneck) is not int
            or bottleneck < 1
            or type(kernel_size) is not int
            or kernel_size < 1
            or kernel_size % 2 == 0
            or not math.isfinite(residual_scale)
            or residual_scale <= 0
        ):
            raise ValueError("Positive feature dimensions, odd kernel and finite positive residual scale required")
        self.residual_scale = residual_scale
        self.norm = nn.LayerNorm(feature_dim)
        self.input_projection = nn.Linear(feature_dim, bottleneck)
        self.temporal = nn.Conv1d(
            bottleneck, bottleneck, kernel_size, padding=kernel_size // 2, groups=bottleneck
        )
        self.mix = nn.Linear(bottleneck, bottleneck)
        self.output_projection = nn.Linear(bottleneck, feature_dim)
        # Exact identity at initialization so a pretrained CTC/bridge can be reused.
        nn.init.zeros_(self.output_projection.weight)
        nn.init.zeros_(self.output_projection.bias)

    def forward(self, current: torch.Tensor, original: torch.Tensor) -> torch.Tensor:
        if current.shape != original.shape:
            raise ValueError("Current and original feature shapes must match")
        # Scale before addition to avoid overflow on finite FP16 features.
        midpoint = current * 0.5 + original * 0.5
        z = F.gelu(self.input_projection(self.norm(midpoint)))
        z = F.gelu(self.temporal(z.transpose(1, 2)).transpose(1, 2))
        z = F.gelu(self.mix(z))
        return current + self.output_projection(z) * self.residual_scale


class RecurrentVisualRefiner(nn.Module):
    """Refine [batch, frames, feature_dim] without downsampling or audio.

    Shared blocks give equal parameter counts at different depths. Untied
    blocks, initialized identically, provide an equal-depth/width compute
    control with more parameters. No separate state persists between clips.
    """

    def __init__(
        self,
        feature_dim: int = 768,
        bottleneck: int = 256,
        kernel_size: int = 7,
        *,
        depth: int = 1,
        shared: bool = True,
        residual_scale: float = 0.25,
    ):
        super().__init__()
        if type(depth) is not int or depth < 1:
            raise ValueError("Recurrence depth must be a positive integer")
        if type(shared) is not bool:
            raise ValueError("shared must be a boolean")
        self.feature_dim = feature_dim
        self.depth = depth
        self.shared = shared
        first = ResidualTemporalBlock(feature_dim, bottleneck, kernel_size, residual_scale)
        self.blocks = nn.ModuleList([first])
        if not shared:
            self.blocks.extend(copy.deepcopy(first) for _ in range(depth - 1))

    def forward(self, original: torch.Tensor) -> torch.Tensor:
        if (
            original.ndim != 3
            or original.shape[0] < 1
            or original.shape[1] < 1
            or original.shape[2] != self.feature_dim
            or not original.is_floating_point()
        ):
            raise ValueError("Expected floating features of shape [batch, nonempty frames, feature_dim]")
        current = original
        for step in range(self.depth):
            block = self.blocks[0 if self.shared else step]
            current = block(current, original)
        return current


def smoke(depth: int, shared: bool, steps: int, seed: int = 112) -> dict:
    """Run real CPU parameter updates using a fabricated CTC fixture.

    This only establishes wiring, identity initialization and gradients, not
    speech recognition quality. No downloads, files or user samples required.
    """
    if type(steps) is not int or steps < 1:
        raise ValueError("steps must be positive")
    # Do not alter the caller's CPU RNG or default device; this fixture is CPU-only.
    with torch.device("cpu"), torch.random.fork_rng(devices=[]):
        torch.default_generator.manual_seed(seed)
        return _smoke(depth, shared, steps)


def _smoke(depth: int, shared: bool, steps: int) -> dict:
    model = RecurrentVisualRefiner(32, 16, 7, depth=depth, shared=shared)
    head = nn.Linear(32, 7).eval().requires_grad_(False)
    features = torch.randn(1, 24, 32)
    target = torch.tensor([1, 2, 3, 2, 5], dtype=torch.long)
    if not torch.equal(model(features), features):
        raise RuntimeError("Refiner is not an exact identity at initialization")
    original_head = {k: v.clone() for k, v in head.state_dict().items()}
    initial = [block.output_projection.weight.detach().clone() for block in model.blocks]
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3)
    losses = []
    for _ in range(steps):
        opt.zero_grad(set_to_none=True)
        log_probs = head(model(features)).log_softmax(-1).transpose(0, 1)
        loss = F.ctc_loss(
            log_probs, target, torch.tensor([features.size(1)]), torch.tensor([target.numel()])
        )
        if not torch.isfinite(loss):
            raise RuntimeError("Non-finite smoke loss")
        loss.backward()
        if not all(p.grad is not None and torch.isfinite(p.grad).all() for p in model.parameters()):
            raise RuntimeError("Missing or non-finite refiner gradient")
        opt.step()
        losses.append(float(loss.detach()))
    if not all(
        not torch.equal(old, block.output_projection.weight) for old, block in zip(initial, model.blocks)
    ):
        raise RuntimeError("A refiner block did not update")
    if not all(torch.equal(value, head.state_dict()[key]) for key, value in original_head.items()):
        raise RuntimeError("Frozen head weights changed")
    if not all(p.grad is None for p in head.parameters()):
        raise RuntimeError("Frozen head received gradients")
    counts = {int(state["step"].item()) for state in opt.state.values()}
    if len(opt.state) != len(list(model.parameters())) or counts != {steps}:
        raise RuntimeError("Unexpected optimizer step counts")
    return {
        "depth": depth,
        "shared": shared,
        "parameters": sum(p.numel() for p in model.parameters()),
        "optimizer_steps": steps,
        "identity_at_initialization": True,
        "head_frozen": True,
        "losses": losses,
        "synthetic_only": True,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--depth", type=int, default=4)
    parser.add_argument("--untied", action="store_true", help="Use independent blocks at the same depth")
    parser.add_argument("--steps", type=int, default=4)
    parser.add_argument(
        "--smoke", action="store_true", help="Run a local, CPU-only synthetic CTC training check"
    )
    args = parser.parse_args()
    if not args.smoke:
        parser.error("Choose --smoke; real training requires an explicitly supplied authorized data runner.")
    torch.set_num_threads(2)
    print(json.dumps(smoke(args.depth, not args.untied, args.steps), indent=2))


if __name__ == "__main__":
    main()

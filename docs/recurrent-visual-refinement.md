# Recursive visual feature refinement (experimental)

A small residual temporal module reads the original output of a frozen visual
encoder at every step and refines the current state. It preserves the feature
dimension and frame count. It does not decode text, alter the native ASR
language model, or claim to recover invisible articulation. This experiment
borrows the general idea of iterative shared-weight computation from
[TRM](https://arxiv.org/abs/2510.04871), not its task-specific code or results.

## Architecture and interfaces

Input: floating tensor [B,T,D] of valid visual speech features (for example
D=768). Each pass applies layer normalization to the mean of the original and
current features, projects to a bottleneck, applies an odd-width depthwise
temporal convolution, mixes channels, projects back to D and adds a scaled
residual. The final projection is zero-initialized to preserve exact identity
before training. Output: [B,T,D]. The module does not own a vision encoder,
CTC head, language model, dataset, audio path, or a persistent clip state.
Variable-length clips must be processed separately (padding is not masked).

Compare the frozen original encoder/head with one pass, two shared passes,
four shared passes, and four untied passes. The first three refinement arms
share parameter count; the four-pass arms have the same temporal depth and
width and different parameter counts. Untied blocks begin with identical
weights. Use the same data order, optimizer-update budget, losses and
speaker-disjoint validation for all arms.

The exploratory local evaluation of a frozen-feature, lightweight refiner did
not show a material CER gain. This module is **not promoted to the production
recognizer**. It remains a reproducible research implementation for further
experiments, not proof that all recurrent encoders fail. No private samples,
weights, scores, manifests or logs are committed here.

## Reproducible CPU smoke test

```sh
uv run --locked python -m training.experiments.recurrent_visual_refinement --smoke --depth 4
uv run --locked python -m training.experiments.recurrent_visual_refinement --smoke --depth 4 --untied
uv run --locked python -m unittest discover -s tests -p 'test_recurrent_visual_refinement.py'
```

The smoke uses fabricated features and labels and a frozen toy CTC head. It
performs actual optimizer steps; its loss is not a CER or benchmark score.

## Integration example (authorized frozen features)

```python
from training.experiments.recurrent_visual_refinement import RecurrentVisualRefiner

refiner = RecurrentVisualRefiner(feature_dim=768, bottleneck=256, depth=4, shared=True)
# 'visual_features' must be an actual floating [B,T,768] tensor of valid frames.
# For a trained refiner, load a compatible state_dict from your own checkpoint.
# Use the frozen native head or the existing Qwen bridge afterwards.
refined_features = refiner(visual_features)
```

Keep all real data, cached features, checkpoint files and experiment results
under ignored local data storage. Do not tune on locked test speakers. First
validate visual CTC on a matched held-out cohort and only then consider the
native Qwen output head; evaluate final CER and static/EOS metrics separately.

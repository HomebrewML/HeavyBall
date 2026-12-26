# HeavyBall

**Compiled, memory-efficient PyTorch optimizers for CUDA** — one drop-in `torch.optim.Optimizer` interface spanning `AdamW`, `Muon`, `SOAP`, `Shampoo`, `PSGD`, and 57 more, built natively for `torch.compile` and PyTorch FSDP2 / HSDP / TP.

- **Plain `torch.optim.Optimizer`, zero lock-in:** Your model keeps owning its parameters, gradients, and `state[p]`. Swap optimizers in one line.
- **Half the state memory, exact `fp32` weight accumulation:** Compress optimizer state to 2–3 bytes/param via `storage_dtype` with unbiased deterministic stochastic rounding, and add lossless `fp32` `master_weights=True` in +2 bytes/param instead of duplicating `fp32` parameters.
- **Native PyTorch distributed scaling:** Drops directly onto `fully_shard` (FSDP2 / HSDP), `DeviceMesh` sub-meshes (PP / EP / CP), Tensor Parallelism, and `torch.distributed.checkpoint` (DCP) — sharding heavy matrix preconditioners across GPUs (**2.96×** faster `SOAP`, **1.75×** faster `MuonAdamW` on 4-GPU FSDP2).
- **Single-graph `torch.compile`, zero custom CUDA extensions:** Standard PyTorch ops compiled end-to-end with zero recompiles on LR schedules, compatible with `torch.compile(model)` and activation checkpointing.
- **Clean composition:** Combine any optimizer with caution, MARS, PALM, norm/manifold constraints, `SAM`, `SplitOpt`, streaming `step_in_backward`, analytical `TrueGrad`/`SNAT`, or custom `@transform`s.
- **Verified against ground truth:** Every optimizer is tested on CUDA against independent `float64` oracles and pinned upstream reference implementations.

---

## Install & Quick Start

Requires Linux, Python `>= 3.11`, `PyTorch >= 2.16.0`, and an NVIDIA CUDA GPU.

```bash
pip install heavyball
```

```python
import torch
import heavyball

model = MyModel().cuda().to(torch.bfloat16)

opt = heavyball.AdamW(
    model.parameters(),
    lr=3e-4,
    weight_decay=0.1,
    storage_dtype="bfloat16+8",  # 3 B/param stochastically rounded state
    master_weights=True,  # lossless fp32 weight accumulation in +2 B/param
)

for batch in loader:
    loss = model(batch)
    loss.backward()
    opt.step()
    opt.zero_grad(set_to_none=True)
```

Second-order, orthogonal, and schedule-free optimizers share the same interface:

```python
opt = heavyball.MuonAdamW(model.parameters(), lr=2e-3, storage_dtype="bfloat16+8", master_weights=True)
opt = heavyball.SOAP(model.parameters(), lr=2e-3, max_precond_dim=1024, storage_dtype="bfloat16+8", master_weights=True)
```

---

## Precision & Master Weights

HeavyBall runs optimizer math in `float32`/`float64` while letting you choose persistent state and weight-accumulation precision independently:

| Option | Bytes / Param | Behavior |
| --- | --- | --- |
| `storage_dtype="float32"` | 4 B / state | Full `float32` state (default) |
| `storage_dtype="bfloat16+16"` | 4 B / state | Lossless 32-bit (`bf16` + 16-bit residual) |
| `storage_dtype="bfloat16+8"` | 3 B / state | 15-bit mantissa with deterministic stochastic rounding |
| `storage_dtype="bfloat16"` / `"float16"` | 2 B / state | 16-bit state with deterministic stochastic rounding (`float16` clamps finite range `±65504`) |
| `master_weights=True` (`"bfloat16+16"`) | +2 B | Exact `fp32` master weights alongside live `bfloat16` weights (`state[p]["param.ecc"]`) |
| `master_weights="bfloat16+8"` | +1 B | 15-bit master weight accumulation alongside live `bfloat16` weights |

Deterministic counter-hashed stochastic rounding guarantees zero replica drift across HSDP/DDP and placement-invariant behavior across `DTensor` shards. `master_weights` works transparently with elementwise optimizers, `Modal` (`.eval()`/`.train()`), `SAM`, matrix optimizers, constraints, and DCP resharding.

![HeavyBall Storage Precision & Master Weights](assets/storage_precision.png)

---

## Native PyTorch Distributed (FSDP2, HSDP, TP & DCP)

Drop any HeavyBall optimizer directly onto standard PyTorch `DeviceMesh` and `DTensor` placements — 1D FSDP2, 2D HSDP, PP/EP/CP sub-meshes, Tensor Parallelism (`Shard(1)`), and 2D `(Shard(0), Shard(1))` — without custom distributed wrappers.

Elementwise state and `param.ecc` remain sharded in place, while whole-leaf matrix preconditioners (`SOAP`, `Muon`, `Shampoo`, `PSGD`, `Dion`, etc.) are balanced across GPUs via `cross_layer_sharding`:

- `cross_layer_sharding="shard"` *(default)* — shards preconditioners strictly inside each parameter's shard group (zero inter-replica traffic under HSDP/DDP).
- `cross_layer_sharding="world"` — balances preconditioners across the parameter's full `DeviceMesh`.
- `cross_layer_sharding=False` — gathers each leaf without cross-layer ownership sharding.

```python
from torch.distributed.fsdp import fully_shard
from torch.distributed.checkpoint.state_dict import get_state_dict, set_state_dict
import torch.distributed.checkpoint as dcp
import heavyball

for block in model.blocks:
    fully_shard(block, mesh=dp_mesh)
fully_shard(model, mesh=dp_mesh)

opt = heavyball.SOAP(model.parameters(), lr=2e-3, max_precond_dim=1024, master_weights=True)

# Safe DCP restore / world-size resharding before stepping:
opt.init_state()  # allocates state buffers without compiling or mutating weights
msd, osd = get_state_dict(model, opt)
dcp.load({"model": msd, "optim": osd}, checkpoint_id="ckpt/")
set_state_dict(model, opt, model_state_dict=msd, optim_state_dict=osd)
```

> **Tip for multi-GPU cold compile:** Use a persistent per-rank `TORCHINDUCTOR_CACHE_DIR` (e.g. `/cache/rank_$LOCAL_RANK`) and pass `timeout=datetime.timedelta(minutes=30)` to `dist.init_process_group("nccl", ...)` when first compiling large matrix optimizers across multiple ranks.

![HeavyBall Native PyTorch Distributed Scaling](assets/distributed_scaling.png)

---

## Composition, Wrappers & Extras

### Modifiers, Constraints & Custom Transforms

Every optimizer accepts shared options (`caution`, `cautious_weight_decay`, `mars`, `palm`, `gradient_clipping`, `update_clipping`, `pre`, `post`) and composable constraints (`frob_ball`, `row_ball`, `row_sphere`, `spectral_ball`, `hyperball`, `oblique`, `spel`, `orthograd`):

```python
opt = heavyball.MuonAdamW(
    model.parameters(),
    lr=2e-3,
    caution=True,
    cautious_weight_decay=True,
    post=(heavyball.spectral_ball(1.0),),
)
```

Prototype a custom compiled transform in a few lines:

```python
import torch
from heavyball import AdamW, transform


def soft_clip(scale: float = 1.0):
    @transform()
    def step(u, leaf, state, cells):
        return scale * torch.tanh(u / scale)

    return step


opt = AdamW(model.parameters(), lr=1e-3, post=(soft_clip(1.0),))
```

### `SAM` & `SplitOpt`

```python
# SAM with selectable normalizer ("global", "leaf", "rms", None, or custom callable)
sam = heavyball.SAM(opt, ball=0.05, adaptive=True, normalizer="leaf")


def closure():
    loss = model(batch)
    loss.backward()
    return loss


loss = sam.step(closure)

# Combine different optimizers across parameter groups
opt = heavyball.SplitOpt(
    [
        {"params": matrix_params, "optimizer": heavyball.SOAP, "lr": 2e-3, "max_precond_dim": 1024},
        {"params": other_params, "optimizer": heavyball.AdamW, "lr": 1e-3},
    ]
)
```

### Streaming Backward Stepping (`step_in_backward`)

For memory-tight elementwise training without gradient accumulation, `step_in_backward` steps each parameter and frees `param.grad` as soon as its gradient arrives during backward, sharing one compiled kernel across identical-shape layers:

```python
opt = heavyball.AdamW(model.parameters(), lr=3e-4, storage_dtype="bfloat16+8", master_weights=True)

with heavyball.step_in_backward(opt):
    for batch in loader:
        model(batch).backward()
```

### Analytical Backward Statistics (`TrueGrad` & `SNAT`)

`observe` computes per-sample second moments (`TrueGrad`) and exact damped natural-gradient directions (`SNAT`) analytically from layer activations and output gradients — without materializing per-sample gradient tensors — both single-GPU and owner-sharded across FSDP2/HSDP (`distributed="global"`):

```python
with heavyball.observe(model, truegrad=True, snat=0.1, snat_abs_damping=1e-4):
    opt = heavyball.AdamW(
        heavyball.snat_param_groups(model, truegrad=True),  # routes supported layers; skips custom/Embedding cleanly
        lr=1e-3,
        storage_dtype="bfloat16+8",
        master_weights=True,
    )
    for batch in loader:
        model(batch).backward()
        opt.step()
        opt.zero_grad(set_to_none=True)
```

---

## Optimizers & API Reference

HeavyBall includes elementwise/adaptive, schedule-free/modal, orthogonal/low-rank, SOAP/Shampoo, PSGD, and manifold optimizers — all exported directly from `heavyball`.

<details>
<summary>Full list of 62 optimizers, wrappers, and transforms</summary>

- **Elementwise & Adaptive (19):** `SGD`, `AdamW`, `AdamC`, `UnscaledAdamW`, `ADOPT`, `NAdam`, `AdEMAMix`, `RMSprop`, `LaProp`, `SignLaProp`, `OrthoLaProp`, `LaPropOrtho`, `Lion`, `SignSGD`, `HyperBallAdamW`, `SophiaG` (`HESSIAN`, `update_hessian()`), `ADana`, `DanaStarMK4`, `Adan`
- **Schedule-Free / Modal (3):** `SFAdamW`, `MSAM`, `MSAMLaProp` (`.train()` / `.eval()`)
- **Orthogonal, Muon, Scion & Low-Rank (14):** `Muon`, `MuonH`, `MuonAdamW`, `MuonLaProp`, `AdaMuon`, `NorMuon`, `PolarGrad`, `Scion`, `Aurora`, `Dion`, `Dion2`, `Dion3`, `SinkGD`, `APOLLO`
- **SOAP, KL-SOAP, Shampoo & SPlus (15):** `SOAP`, `KLSOAP`, `HeavySOAP`, `HeavyKLSOAP`, `SOLP`, `HeavySOLP`, `SOAPNAdam`, `HeavySOAPNAdam`, `SOAPAdEMAMix`, `HeavySOAPAdEMAMix`, `KLShampoo`, `HeavyKLShampoo`, `Shampoo`, `OnlineKLShampoo`, `SPlus`
- **PSGD, LATHER, SUDS & Manifolds (11):** `PSGDKron`, `PSGDPRO`, `QSGD`, `PSGDNS4`, `PSGDQuad`, `PSGDLRA`, `LATHER`, `SUDSAdamW`, `Oblique`, `SpEL`, `Mano`
- **Wrappers & Utilities:** `SAM`, `SplitOpt`, `Optimizer`, `step_in_backward`, `observe`, `attach`, `snat_param_groups`, `truegrad_param_groups`, `TRUEGRAD`, `SNAT_KEY`, `pause_observation`, `transform`
- **Constraints & Transforms:** `frob_ball`, `row_ball`, `row_sphere`, `spectral_ball`, `hyperball`, `oblique`, `spel`, `orthograd`, `cautious_wd`, `amp_clip`, `online_ema`, `relative_update`, `sign`, `grafted`, `polar_express`

</details>

---

## Citation & License

Released under the [BSD-2-Clause License](LICENSE). If you use HeavyBall in your research, please cite [CITATION.cff](CITATION.cff):

```bibtex
@software{nestler2026heavyball,
  author  = {Nestler, Lucas and {HomebrewML contributors}},
  title   = {HeavyBall},
  version = {4.0.1},
  year    = {2026},
  url     = {https://github.com/HomebrewML/HeavyBall},
  license = {BSD-2-Clause}
}
```

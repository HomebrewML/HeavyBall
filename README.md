<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/HomebrewML/HeavyBall/main/assets/hero-dark.svg">
    <source media="(prefers-color-scheme: light)" srcset="https://raw.githubusercontent.com/HomebrewML/HeavyBall/main/assets/hero-light.svg">
    <img alt="HeavyBall 4 — Compiled, memory-efficient PyTorch optimizers for CUDA" src="https://raw.githubusercontent.com/HomebrewML/HeavyBall/main/assets/hero-light.svg" width="100%">
  </picture>
</p>

<p align="center">
  <a href="https://pypi.org/project/heavyball/"><img alt="PyPI" src="https://img.shields.io/pypi/v/heavyball?style=flat-square&color=0F766E&label=PyPI"></a>
  <a href="https://github.com/HomebrewML/HeavyBall/actions/workflows/ci.yaml"><img alt="CI" src="https://img.shields.io/github/actions/workflow/status/HomebrewML/HeavyBall/ci.yaml?branch=main&style=flat-square&label=CI"></a>
  <img alt="Python 3.11+" src="https://img.shields.io/badge/Python-3.11%2B-1D4ED8?style=flat-square">
  <img alt="PyTorch 2.16+ CUDA" src="https://img.shields.io/badge/PyTorch-2.16%2B%20CUDA-1D4ED8?style=flat-square">
  <a href="https://github.com/HomebrewML/HeavyBall/blob/main/LICENSE"><img alt="License: BSD-2-Clause" src="https://img.shields.io/badge/License-BSD--2--Clause-334155?style=flat-square"></a>
</p>

<p align="center">
  One drop-in <code>torch.optim.Optimizer</code> interface spanning <code>AdamW</code>, <code>Muon</code>, <code>SOAP</code>, <code>Shampoo</code>, <code>PSGD</code>, and 47 more — compiled end-to-end with <code>torch.compile</code> and built natively for PyTorch FSDP2, HSDP, and 2D Tensor Parallelism.
</p>

<p align="center">
  <a href="#quick-start">Quick Start</a> &nbsp;·&nbsp;
  <a href="#precision--lossless-master-weights">Precision &amp; Master Weights</a> &nbsp;·&nbsp;
  <a href="#native-pytorch-distributed">Native Distributed</a> &nbsp;·&nbsp;
  <a href="#composition-wrappers--analytical-backends">Composition &amp; Backends</a> &nbsp;·&nbsp;
  <a href="#catalog--reference">Catalog</a>
</p>

<br>

<table>
  <tr>
    <td width="50%" valign="top">
      <b>Plain <code>torch.optim.Optimizer</code>, zero lock-in</b><br>
      Your model keeps owning its parameters, gradients, and <code>state[p]</code>. Swap between first-order, orthogonal, Kronecker, and manifold optimizers in one line.
    </td>
    <td width="50%" valign="top">
      <b>Half the state memory, exact <code>fp32</code> weights</b><br>
      Compress optimizer state to 2–3 B/param with deterministic stochastic rounding, and keep bit-exact <code>fp32</code> <code>master_weights=True</code> in +2 B/param without duplicating weights.
    </td>
  </tr>
  <tr>
    <td width="50%" valign="top">
      <b>Native FSDP2, HSDP, 2D TP, Lightning &amp; DCP</b><br>
      Drops straight onto <code>fully_shard</code>, <code>parallelize_module</code> (<code>_StridedShard</code>), Lightning <code>ModelParallelStrategy</code>, and DCP — sharding heavy matrix preconditioners across GPUs (<b>2.96×</b> faster <code>SOAP</code>).
    </td>
    <td width="50%" valign="top">
      <b>Single-graph <code>torch.compile</code>, zero custom C++</b><br>
      Pure PyTorch compiled under <code>fullgraph=True</code> with zero recompiles on LR schedules, composable with <code>SAM</code>, <code>SplitOpt</code>, <code>step_in_backward</code>, constraints, and analytical <code>TrueGrad</code> / <code>SNAT</code>.
    </td>
  </tr>
</table>

> [!NOTE]
> Every optimizer is verified on CUDA (`max-autotune-no-cudagraphs`) against independent `float64` oracles and pinned upstream reference implementations.

---

## Quick Start

Requires **Linux**, **Python `>= 3.11`**, **PyTorch `>= 2.16.0`**, and an **NVIDIA CUDA GPU**.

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
    storage_dtype="bfloat16+8",  # 3 B/param deterministically rounded state
    master_weights=True,  # lossless fp32 weight accumulation in +2 B/param
)

for batch in loader:
    loss = model(batch)
    loss.backward()
    opt.step()
    opt.zero_grad(set_to_none=True)
```

Second-order, orthogonal, Kronecker, and schedule-free optimizers share the exact same interface:

```python
opt = heavyball.MuonAdamW(model.parameters(), lr=2e-3, storage_dtype="bfloat16+8", master_weights=True)
opt = heavyball.SOAP(model.parameters(), lr=2e-3, max_precond_dim=1024, storage_dtype="bfloat16+8", master_weights=True)
opt = heavyball.PSGDNS4(model.parameters(), lr=7e-4, storage_dtype="bfloat16+8", master_weights=True)
```

---

## Precision & Lossless Master Weights

HeavyBall always runs optimizer math in wide precision (`float32` / `float64`) while decoupling persistent state and weight-accumulation storage:

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/HomebrewML/HeavyBall/main/assets/precision-layout-dark.svg">
    <source media="(prefers-color-scheme: light)" srcset="https://raw.githubusercontent.com/HomebrewML/HeavyBall/main/assets/precision-layout-light.svg">
    <img alt="HeavyBall persistent memory footprint per parameter and bit-exact bf16+16 split" src="https://raw.githubusercontent.com/HomebrewML/HeavyBall/main/assets/precision-layout-light.svg" width="100%">
  </picture>
</p>

| Option | Footprint | Precision &amp; Behavior |
| :--- | :---: | :--- |
| `storage_dtype="float32"` | `4 B` / state | Full `float32` persistent state *(default)* |
| `storage_dtype="bfloat16+8"` | `3 B` / state | RTN `bf16` + signed `int8` residual (SR at bit 8, no double-rounding bias) |
| `storage_dtype="bfloat16"` / `"float16"` | `2 B` / state | 16-bit state with deterministic stochastic rounding (`float16` clamps `±65504`) |
| `master_weights=True` (`"bfloat16+16"`) | `+2 B` | Bit-exact `fp32` weight accumulation alongside live `bf16` weights (`state[p]["param.ecc"]`) |
| `master_weights="bfloat16+8"` | `+1 B` | Signed-RTN `bf16` + `int8` weight accumulation alongside live `bf16` weights |

Counter-hashed deterministic stochastic rounding guarantees **zero replica drift** across HSDP/DDP and **placement-invariant** behavior across `DTensor` shards. `master_weights` works transparently with elementwise optimizers, `Modal` (`.eval()` / `.train()`), `SAM`, matrix optimizers, manifold retractions, and DCP resharding.

<p align="center">
  <img alt="HeavyBall 4 Storage Precision & Master Weights measured on 1x RTX 4090" src="https://raw.githubusercontent.com/HomebrewML/HeavyBall/main/assets/storage_precision.png" width="100%"><br>
  <sub>Measured on 1× RTX 4090 (8×1024 <code>bfloat16</code> Transformer, PyTorch 2.16.0+cu135): <code>bfloat16</code> SR cuts AdamW state <b>2.0×</b> and runs <b>1.55× faster</b>; <code>bfloat16+8</code> + <code>master_weights=True</code> adds lossless <code>fp32</code> weight accumulation at <b>zero extra memory</b> vs plain <code>fp32</code> state.</sub>
</p>

---

## Native PyTorch Distributed

Drop any HeavyBall optimizer directly onto standard PyTorch `DeviceMesh` and `DTensor` placements — **1D FSDP2**, **2D HSDP**, **2D FSDP2+TP** (`parallelize_module` + `fully_shard` / `_StridedShard`), **PP / EP / CP sub-meshes**, **PyTorch Lightning `ModelParallelStrategy`**, and **`torch.distributed.checkpoint` (DCP)** — with zero custom distributed wrappers.

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/HomebrewML/HeavyBall/main/assets/distributed-arch-dark.svg">
    <source media="(prefers-color-scheme: light)" srcset="https://raw.githubusercontent.com/HomebrewML/HeavyBall/main/assets/distributed-arch-light.svg">
    <img alt="HeavyBall cross-layer preconditioner sharding across 4 GPUs" src="https://raw.githubusercontent.com/HomebrewML/HeavyBall/main/assets/distributed-arch-light.svg" width="100%">
  </picture>
</p>

Elementwise state and `param.ecc` stay sharded in place, while whole-leaf matrix preconditioners (`SOAP`, `Muon`, `Shampoo`, `PSGD`, `Dion`, etc.) are load-balanced across ranks via `cross_layer_sharding`:

| Mode | Placement Scope | Best For |
| :--- | :--- | :--- |
| `cross_layer_sharding="shard"` *(default)* | Within each parameter's shard group | FSDP2, HSDP (zero inter-replica traffic), 2D FSDP2+TP |
| `cross_layer_sharding="world"` | Across the parameter's full `DeviceMesh` | Maximizing preconditioner balance across HSDP replicas |
| `cross_layer_sharding=False` | Replicated gather on every rank | Debugging or tiny models where comm dominates |

```python
from torch.distributed.fsdp import fully_shard
from torch.distributed.checkpoint.state_dict import get_state_dict, set_state_dict
import torch.distributed.checkpoint as dcp
import heavyball

for block in model.blocks:
    fully_shard(block, mesh=dp_mesh)
fully_shard(model, mesh=dp_mesh)

opt = heavyball.SOAP(model.parameters(), lr=2e-3, max_precond_dim=1024, master_weights=True)

# DCP save / restore / world-size resharding (works with or without manual opt.init_state()):
msd, osd = get_state_dict(model, opt)
dcp.load({"model": msd, "optim": osd}, checkpoint_id="ckpt/")
set_state_dict(model, opt, model_state_dict=msd, optim_state_dict=osd)
```

> [!TIP]
> **Multi-GPU cold compile:** Set a persistent per-rank `TORCHINDUCTOR_CACHE_DIR` (e.g. `/cache/rank_$LOCAL_RANK`) and pass `timeout=datetime.timedelta(minutes=30)` to `dist.init_process_group("nccl", ...)` when first compiling large matrix optimizers across multiple ranks.

<p align="center">
  <img alt="HeavyBall 4 Native PyTorch Distributed Scaling measured on 4x RTX 4090" src="https://raw.githubusercontent.com/HomebrewML/HeavyBall/main/assets/distributed_scaling.png" width="100%"><br>
  <sub>Measured on 4× RTX 4090 (16×2048 <code>bfloat16</code>): cross-layer sharding accelerates 4-GPU FSDP2 <code>SOAP</code> by <b>2.96×</b> and <code>MuonAdamW</code> by <b>1.75×</b>, while owner-sharded global <code>SNAT</code> speeds up backward + solve by <b>1.58×–1.87×</b>.</sub>
</p>

---

## Composition, Wrappers & Analytical Backends

Optimizers are chains of composable transforms rather than copy-pasted class hierarchies — every stage fuses into one compiled graph:

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/HomebrewML/HeavyBall/main/assets/composition-dark.svg">
    <source media="(prefers-color-scheme: light)" srcset="https://raw.githubusercontent.com/HomebrewML/HeavyBall/main/assets/composition-light.svg">
    <img alt="HeavyBall single-graph composable transform pipeline" src="https://raw.githubusercontent.com/HomebrewML/HeavyBall/main/assets/composition-light.svg" width="100%">
  </picture>
</p>

### Modifiers, Constraints & Custom `@transform`

Every optimizer is compile-first (`fullgraph=True`, `dynamic=False`, `COMBO` kernels on) with `compile_mode="max-autotune-no-cudagraphs"` by default (fast GEMM-only autotuning, plus ATen GEMMs for `SNAT`); pass `compile_mode="default"` (or call `set_compile_mode` / `use_compile_mode`) for faster compilation.

Every optimizer accepts shared options (`caution`, `cautious_weight_decay`, `mars`, `palm`, `gradient_clipping`, `update_clipping`, `pre`, `post`) and composable constraints/transforms (`frob_ball`, `row_ball`, `row_sphere`, `spectral_ball`, `hyperball`, `oblique`, `spel`, `orthograd`, `sign`, `graft_direction`, `l2_clip`, `rmsnorm_clip`, `trust_region_clip`, `a_law_compress`, `mu_law_compress`, `softsign_compress`). Former Cartesian-product presets are unified directly as flags and hooks: `LaProp(..., post=[sign])`, `LaProp(..., pre=[orthograd])`, `LaProp(..., post=[orthograd])`, `SOAP(..., kl=True, transport_rms=True, kl_pinv=True)`, `SOLP/SOAPNAdam/SOAPAdEMAMix(..., transport_rms=True)`, and `KLShampoo(..., kl_pinv=True)`.

```python
import torch
import heavyball

opt = heavyball.MuonAdamW(
    model.parameters(),
    lr=2e-3,
    caution=True,
    cautious_weight_decay=True,
    post=(heavyball.spectral_ball(1.0),),
)


# Author a custom compiled transform in 6 lines:
def soft_clip(scale: float = 1.0):
    @heavyball.transform()
    def step(u, leaf, state, cells):
        return scale * torch.tanh(u / scale)

    return step


opt = heavyball.AdamW(model.parameters(), lr=1e-3, post=soft_clip(1.0))
```

### `SAM` & `SplitOpt`

```python
# Sharpness-Aware Minimization with selectable normalizer ("global", "leaf", "rms", None, or callable)
sam = heavyball.SAM(opt, ball=0.05, adaptive=True, normalizer="leaf")


def closure():
    loss = model(batch)
    loss.backward()
    return loss


loss = sam.step(closure)

# Combine different optimizers across parameter groups with live LR scheduler & DCP support
opt = heavyball.SplitOpt(
    [
        {"params": matrix_params, "optimizer": heavyball.SOAP, "lr": 2e-3, "max_precond_dim": 1024},
        {"params": other_params, "optimizer": heavyball.AdamW, "lr": 1e-3},
    ]
)
```

### Streaming Backward Stepping (`step_in_backward`)

For memory-tight elementwise training without gradient accumulation, `step_in_backward` updates each parameter and frees `param.grad` as soon as its gradient finishes accumulating — sharing one compiled kernel across identical-shape layers:

```python
opt = heavyball.AdamW(model.parameters(), lr=3e-4, storage_dtype="bfloat16+8", master_weights=True)

with heavyball.step_in_backward(opt):
    for batch in loader:
        model(batch).backward()
```

### Analytical Backward Statistics (`TrueGrad` & `SNAT`)

`observe` computes exact per-sample second moments (`TrueGrad`) and damped natural-gradient directions (`SNAT`) analytically from layer activations and output gradients — without materializing per-sample gradient tensors — both single-GPU and owner-sharded across FSDP2/HSDP (`distributed="global"`). When `snat` (or `snat_abs_damping`) is set, `truegrad` defaults off unless `truegrad=True` is passed explicitly:

```python
with heavyball.observe(model, truegrad=True, snat=0.1, snat_abs_damping=1e-4):
    opt = heavyball.AdamW(
        # Routes SNAT + second_moment=None on supported layers and TRUEGRAD on fallback layers (e.g. Embedding).
        heavyball.snat_param_groups(model, truegrad=True),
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

## Catalog & Reference

<details>
<summary><b>Full catalog — 52 optimizers, wrappers, constraints, and utilities</b></summary>

<br>

| Family | Exported from `heavyball` |
| :--- | :--- |
| **Elementwise &amp; Adaptive (16)** | `SGD`, `AdamW`, `AdamC`, `UnscaledAdamW`, `ADOPT`, `NAdam`, `AdEMAMix`, `RMSprop`, `LaProp` (`post=[sign]`, `pre=[orthograd]`, `post=[orthograd]`), `Lion`, `SignSGD`, `HyperBallAdamW`, `SophiaG` (`HESSIAN`, `update_hessian()`), `ADana`, `DanaStarMK4`, `Adan` |
| **Schedule-Free &amp; Modal (3)** | `SFAdamW`, `MSAM`, `MSAMLaProp` (`.train()` / `.eval()`) |
| **Orthogonal, Muon, Scion &amp; Low-Rank (14)** | `Muon`, `MuonH`, `MuonAdamW`, `MuonLaProp`, `AdaMuon`, `NorMuon`, `PolarGrad`, `Scion`, `Aurora`, `Dion`, `Dion2`, `Dion3`, `SinkGD`, `APOLLO` |
| **SOAP, KL-SOAP, Shampoo &amp; SPlus (8)** | `SOAP` (`kl`, `transport_rms`, `kl_pinv`), `SOLP` (`transport_rms`), `SOAPNAdam` (`transport_rms`), `SOAPAdEMAMix` (`transport_rms`), `KLShampoo` (`kl_pinv`), `Shampoo`, `OnlineKLShampoo`, `SPlus` |
| **PSGD, LATHER, SUDS &amp; Manifolds (11)** | `PSGDKron`, `PSGDPRO`, `QSGD`, `PSGDNS4`, `PSGDQuad`, `PSGDLRA`, `LATHER`, `SUDSAdamW`, `Oblique`, `SpEL`, `Mano` |
| **Wrappers &amp; Utilities** | `SAM`, `SplitOpt`, `Optimizer`, `StateSlot`, `step_in_backward`, `observe`, `attach`, `snat_param_groups`, `truegrad_param_groups`, `TRUEGRAD`, `SNAT_KEY`, `Factor`, `OuterFactor`, `ConvFactor`, `GatherFactor`, `SingleFactor`, `pause_observation`, `transform`, `get_compile_mode`, `set_compile_mode`, `use_compile_mode` |
| **Constraints &amp; Transforms** | `frob_ball`, `row_ball`, `row_sphere`, `spectral_ball`, `hyperball`, `oblique`, `spel`, `orthograd`, `cautious_wd`, `amp_clip`, `l2_clip`, `rmsnorm_clip`, `trust_region_clip`, `a_law_compress`, `mu_law_compress`, `softsign_compress`, `online_ema`, `relative_update`, `sign`, `graft_direction`, `grafted`, `polar_express` |

</details>

<details>
<summary><b>Upgrading from HeavyBall 3</b></summary>

<br>

HeavyBall 4 is a clean breaking rewrite built around `torch.compile` and native PyTorch `DTensor` / FSDP2 with zero legacy shims:

| HeavyBall 3 | HeavyBall 4 |
| :--- | :--- |
| `ForeachAdamW`, `ForeachSOAP`, `ForeachPSGDKron`, … | `AdamW`, `SOAP`, `PSGDKron`, … *(no `Foreach*` prefix)* |
| `ForeachCachedDelayedPSGDKron`, `ForeachPurePSGD`, … | `PSGDKron(..., cached=True, delayed=True)` / `exp_avg_input=False` |
| `PaLMForeachSFAdamW`, `ForeachMarsApprox*`, … | `SFAdamW(..., palm=True)`, `AdamW(..., mars=True, caution=True)` |
| `use_ecc` / storage dtype flags / `q_dtype` | `storage_dtype="bfloat16+8"`, `master_weights=True`, `precond_dtype=...` |
| `heavyball.utils.set_torch()` / global compile flags | Automatic single-graph compile (`fullgraph=True`); standard `torch.optim` |
| Legacy FSDP1 (`FullyShardedDataParallel`) | Native FSDP2 (`fully_shard`), HSDP, 2D TP (`_StridedShard`), Lightning `ModelParallelStrategy` |

</details>

---

## Citation & License

Released under the [BSD-2-Clause License](https://github.com/HomebrewML/HeavyBall/blob/main/LICENSE). If you use HeavyBall in your research, please cite [CITATION.cff](https://github.com/HomebrewML/HeavyBall/blob/main/CITATION.cff):

```bibtex
@software{nestler2026heavyball,
  author  = {Nestler, Lucas and {HomebrewML contributors}},
  title   = {HeavyBall},
  version = {4.0.3},
  year    = {2026},
  url     = {https://github.com/HomebrewML/HeavyBall},
  license = {BSD-2-Clause}
}
```

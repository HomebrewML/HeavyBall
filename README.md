# HeavyBall

**CUDA GPU-only, compile-first PyTorch optimizers** with composable `@transform` pipelines, lossless `bfloat16+16` master weights, native PyTorch `DeviceMesh`/`DTensor` cross-layer sharding, analytical `TrueGrad` and `SNAT` backward statistics, and opt-in streaming backward hooks.

HeavyBall implements **62 optimizers** plus `SAM` and `SplitOpt` as plain `torch.optim.Optimizer` subclasses. Models keep owning their parameters, gradients, and `state[p]`; each optimizer step compiles as a single full graph under `torch.compile(..., mode="max-autotune-no-cudagraphs", fullgraph=True, dynamic=False)` using standard PyTorch ops (zero hand-rolled Triton kernels, zero `torch._foreach_*`), with 0-d `float64` hyperparameter cells so learning-rate and schedule updates never trigger recompilation.

---

## Requirements & Installation

- **Hardware:** NVIDIA CUDA GPU (CUDA-only; no CPU, ROCm, or XLA backend)
- **Software:** Linux, Python `>= 3.11`, `PyTorch >= 2.16.0` (`cu135`)

```bash
pip install heavyball
```

For local development:

```bash
git clone https://github.com/HomebrewML/HeavyBall.git
cd HeavyBall
pip install -e ".[dev]"
```

---

## Quick Start

```python
import torch
import heavyball

model = MyTransformer().cuda().to(torch.bfloat16)

# 15-bit stochastically rounded optimizer state + lossless fp32 master weights
# stored in state[p]["param.ecc"] (same state footprint as plain fp32 AdamW).
opt = heavyball.AdamW(
    model.parameters(),
    lr=3e-4,
    weight_decay=0.1,
    storage_dtype="bfloat16+8",
    master_weights=True,
)

for batch in loader:
    loss = model(batch)
    loss.backward()
    opt.step()
    opt.zero_grad(set_to_none=True)
```

Second-order and orthogonal optimizers use the exact same interface:

```python
opt = heavyball.MuonAdamW(model.parameters(), lr=2e-3, storage_dtype="bfloat16+8", master_weights="bfloat16+8")
# or
opt = heavyball.SOAP(model.parameters(), lr=2e-3, max_precond_dim=1024, storage_dtype="bfloat16+8", master_weights=True)
```

---

## Optimizer Portfolio

Every optimizer below is exported directly from `heavyball`, shares the same compiled execution engine, and supports `storage_dtype`, `master_weights`, `pre`/`post` transforms, `gradient`/`second_moment` stat routing, and native PyTorch distributed placements.

| Family | Optimizers |
| --- | --- |
| **Elementwise & Adaptive (19)** | `SGD`, `AdamW`, `AdamC`, `UnscaledAdamW`, `ADOPT`, `NAdam`, `AdEMAMix`, `RMSprop`, `LaProp`, `SignLaProp`, `OrthoLaProp`, `LaPropOrtho`, `Lion`, `SignSGD`, `HyperBallAdamW`, `SophiaG` (`HESSIAN`, `update_hessian()`), `ADana`, `DanaStarMK4`, `Adan` |
| **Modal / Schedule-Free (3)** | `SFAdamW`, `MSAM`, `MSAMLaProp` (expose `.train()` / `.eval()` for evaluation weights) |
| **Orthogonal, Muon, Scion & Low-Rank (14)** | `Muon`, `MuonH`, `MuonAdamW`, `MuonLaProp`, `AdaMuon`, `NorMuon`, `PolarGrad`, `Scion`, `Aurora`, `Dion`, `Dion2`, `Dion3`, `SinkGD`, `APOLLO` |
| **SOAP, KL-SOAP, Shampoo & SPlus (15)** | `SOAP`, `KLSOAP`, `HeavySOAP`, `HeavyKLSOAP`, `SOLP`, `HeavySOLP`, `SOAPNAdam`, `HeavySOAPNAdam`, `SOAPAdEMAMix`, `HeavySOAPAdEMAMix`, `KLShampoo`, `HeavyKLShampoo`, `Shampoo`, `OnlineKLShampoo`, `SPlus` |
| **PSGD, LATHER, SUDS & Manifolds (11)** | `PSGDKron`, `PSGDPRO`, `QSGD`, `PSGDNS4`, `PSGDQuad`, `PSGDLRA`, `LATHER`, `SUDSAdamW`, `Oblique`, `SpEL`, `Mano` |
| **Wrappers & Composition** | `SAM`, `SplitOpt`, `Optimizer`, `@transform`, `step_in_backward` |

---

## Storage Precision & Transparent Master Weights

HeavyBall separates **compute precision** (promoted `float32` / `float64`) from **persistent state precision** (`storage_dtype`) and **parameter precision** (`master_weights`).

All lossy low-bit stores use **deterministic counter-hashed stochastic rounding** (`SplitMix64` keyed by step, leaf salt, and global coordinate), ensuring zero replica drift across HSDP/DDP and bit-identical rounding across arbitrary `DTensor` placements (`Shard(0)`, `Shard(1)`, 2D `(Shard(0), Shard(1))`).

| Setting | Persistent Bytes / Param | Precision & Rounding |
| --- | --- | --- |
| `storage_dtype="float32"` | 4 B / state tensor | Full IEEE-754 `float32` (default) |
| `storage_dtype="bfloat16+16"` | 4 B / state tensor | Lossless bijective 32-bit (`bf16` round-to-nearest + signed `int16` residual, pure `fp32` arithmetic reconstruction) |
| `storage_dtype="bfloat16+8"` | 3 B / state tensor | 15-bit mantissa (`bf16` + signed `int8` residual, deterministic stochastic rounding) |
| `storage_dtype="bfloat16"` | 2 B / state tensor | `bfloat16` with deterministic stochastic rounding |
| `storage_dtype="float16"` | 2 B / state tensor | `float16` with exact value-space deterministic stochastic rounding across normals/subnormals and finite clamping (`±65504`) |
| `master_weights=True` / `"bfloat16+16"` | +2 B (`state[p]["param.ecc"]`) | Lossless `fp32` master weights alongside live `bfloat16` model weights (4 B total/param instead of 6 B duplicated) |
| `master_weights="bfloat16+8"` | +1 B (`state[p]["param.ecc"]`) | 15-bit master weight accumulation alongside live `bfloat16` model weights (3 B total/param) |

`master_weights` works transparently across elementwise optimizers, `Modal` (`.eval()`/`.train()`), `SAM`, whole-leaf matrix optimizers, retractions, and `torch.distributed.checkpoint` (DCP) resharding.

![HeavyBall 4 Storage Precision & Transparent Master Weights](assets/storage_precision.png)

*8×1024 Transformer (`109.1M` `bfloat16` params; `SOAP` with `max_precond_dim=1024`), 1× NVIDIA GeForce RTX 4090, `PyTorch 2.16.0+cu135`, median `[min, max]` across 3 fresh processes:*

| Optimizer | `storage_dtype` | `master_weights` | State Memory (incl. `param.ecc`) | Optimizer Step (ms) |
| --- | --- | --- | ---: | ---: |
| `AdamW` | `float32` | `False` | 832.4 MiB | 2.66 `[2.66, 2.66]` |
| `AdamW` | `bfloat16+8` | `True` (`bfloat16+16`) | 832.4 MiB | 2.73 `[2.72, 2.73]` |
| `AdamW` | `bfloat16+8` | `"bfloat16+8"` | 728.4 MiB | 2.48 `[2.48, 2.50]` |
| `AdamW` | `bfloat16+8` | `False` | 624.3 MiB | 2.23 `[2.23, 2.24]` |
| `AdamW` | `bfloat16` | `False` | 416.2 MiB | 1.72 `[1.72, 1.72]` |
| `AdamW` | `float16` | `False` | 416.2 MiB | 1.73 `[1.73, 1.73]` |
| `MuonAdamW` | `float32` | `False` | 416.4 MiB | 20.49 `[20.48, 20.51]` |
| `MuonAdamW` | `bfloat16+8` | `True` (`bfloat16+16`) | 520.4 MiB | 23.12 `[23.12, 23.13]` |
| `MuonAdamW` | `bfloat16+8` | `"bfloat16+8"` | 416.4 MiB | 22.91 `[22.89, 22.93]` |
| `MuonAdamW` | `bfloat16` / `float16` | `False` | 208.2 MiB | 20.45 / 20.15 |
| `SOAP` | `float32` | `False` | 1168.4 MiB | 100.40 `[100.39, 101.09]` |
| `SOAP` | `bfloat16+8` | `True` (`bfloat16+16`) | 1168.4 MiB | 105.88 `[105.69, 109.25]` |
| `SOAP` | `bfloat16` / `float16` | `False` | 752.2 MiB | 103.99 / 102.52 |

---

## Native PyTorch Distributed (`DeviceMesh` & `DTensor`)

HeavyBall works directly with standard PyTorch `DeviceMesh` and `DTensor` placements without custom distributed wrappers:

- **1D FSDP2** (`fully_shard`) and **2D HSDP** (`(Replicate(), Shard(0))`)
- **Sub-meshes** inside pipeline-, expert-, and context-parallel meshes (PP / EP / CP)
- **Tensor parallelism** (`Shard(1)` / `RowwiseParallel`) and **2D FSDP2 + TP** (`(Shard(0), Shard(1))`)

Elementwise state, `param.ecc`, and post-`whole` tails stay sharded as `DTensor`s on their native placement. Whole-leaf matrix preconditioners (`SOAP`, `Muon`, `Shampoo`, `PSGD`, `Dion`, etc.) balance whole layers across ranks via dtype-bucketed `all_to_all_single` collectives overlapped with local elementwise chains:

- `cross_layer_sharding="shard"` **(default):** shards whole-leaf preconditioners strictly inside each parameter's shard group — full `N`-way scaling under FSDP2 and **zero inter-replica traffic** under HSDP or DDP.
- `cross_layer_sharding="world"` (or `True`): balances whole-leaf preconditioners across the parameter's full `DeviceMesh` (useful when matrix preconditioner cost outweighs inter-replica bandwidth under HSDP/DDP).
- `cross_layer_sharding=False`: gathers each whole leaf across its shard group without cross-layer ownership sharding.

```python
from torch.distributed.fsdp import fully_shard
from torch.distributed.checkpoint.state_dict import get_state_dict, set_state_dict
import torch.distributed.checkpoint as dcp
import heavyball

for block in model.blocks:
    fully_shard(block, mesh=dp_mesh)
fully_shard(model, mesh=dp_mesh)

opt = heavyball.SOAP(model.parameters(), lr=2e-3, cross_layer_sharding="shard", master_weights=True)

# Safe DCP checkpoint restore / world-size resharding before the first step:
opt.init_state()  # allocates state buffers & metadata without compiling or touching weights
state = {"model": model.state_dict(), "optim": get_state_dict(model, opt)[1]}
dcp.load(state, checkpoint_id="ckpt/")
set_state_dict(model, opt, model_state_dict=state["model"], optim_state_dict=state["optim"])
```

![HeavyBall 4 Native PyTorch Distributed Scaling](assets/distributed_scaling.png)

*4× NVIDIA GeForce RTX 4090 (`16×2048` `bfloat16` stack), `PyTorch 2.16.0+cu135`, median `[min, max]` across 3 fresh processes:*

| Workload | Setting | `cross_layer="shard"` (default) | `cross_layer="world"` | `cross_layer=False` | Speedup (`shard` vs `False`) |
| --- | --- | ---: | ---: | ---: | ---: |
| `SOAP` (opt step) | `fsdp4` | **82.66 ms** `[82.42, 83.06]` | 83.06 ms `[83.04, 142.41]` | 244.39 ms `[244.17, 245.34]` | **2.96×** |
| `SOAP` (opt step) | `hsdp2x2` | **147.33 ms** `[145.94, 147.41]` | **101.65 ms** `[100.18, 103.16]` | 231.95 ms `[231.87, 233.43]` | **1.57×** (`2.28×` world) |
| `MuonAdamW` (opt step) | `fsdp4` | **38.60 ms** `[38.59, 40.03]` | 39.53 ms `[38.35, 40.14]` | 67.37 ms `[65.09, 67.46]` | **1.75×** |
| `MuonAdamW` (opt step) | `replicated` | **27.14 ms** `[27.05, 27.20]` | 95.60 ms `[92.50, 95.94]` | 27.13 ms `[27.09, 27.14]` | **1.00×** (zero overhead) |

> **Production FSDP2 & `torch.compile` note:** Verified on a 4-GPU **478.2M-param** (`16×1536`) SwiGLU Transformer combining `fully_shard`, `torch.compile(block)`, `checkpoint(..., use_reentrant=False)`, `clip_grad_norm_`, `CosineAnnealingLR` (0 optimizer recompiles), and `storage_dtype="bfloat16+8", master_weights=True` (`AdamW` `5.16 ms` opt step / `1,687 MiB/GPU`, `MuonAdamW` `2,361 MiB/GPU`, `SOAP` `4,708 MiB/GPU`), plus bit-identical DCP `save → init_state() → load` continuation. When cold-compiling large second-order optimizers across multiple GPUs, reuse a persistent `TORCHINDUCTOR_CACHE_DIR` and pass `timeout=datetime.timedelta(minutes=30)` to `dist.init_process_group("nccl", ...)` so asymmetric per-rank autotuning never trips PyTorch's default 10-minute NCCL watchdog.

---

## Analytical Backward Statistics (`TrueGrad` & `SNAT`)

HeavyBall computes per-sample second-moment estimates (`TrueGrad`) and exact damped natural-gradient directions (`SNAT`) analytically from forward activations and backward output gradients — **without materializing per-sample gradient tensors** — sharing factor extraction when both producers are active on the same module.

- **`TrueGrad` (`second_moment=TRUEGRAD`):** Exact per-site factored second moments across 11 built-in layers (`Linear`, `Conv1d`/`2d`/`3d`, `Embedding`, `LayerNorm`, `RMSNorm`, `GroupNorm`, `BatchNorm1d`/`2d`/`3d`), with additive microbatch accumulation and unequal-microbatch global weighting.
- **`SNAT` (`gradient=SNAT_KEY`):** Dual / cross-Gram exact damped natural gradient across all 10 dense, convolutional, and normalization layers with both **relative** (`damping`) and **absolute** (`abs_damping`) damping.
  - **`nn.Embedding` is intentionally excluded from `SNAT`** (and covered by `TrueGrad`); use `snat_param_groups(model)` for explicit routing.
  - Accumulating `SNAT` across multiple backward passes without calling `zero_grad()` raises a `RuntimeError` loudly rather than silently summing non-additive solves.
  - Under distributed training, `distributed="global"` (default) exchanges `O(N^2)` dual Gram sufficient statistics within the parameter's sub-mesh and solves each layer once on a single owner rank.

```python
import heavyball

with heavyball.observe(
    model,
    truegrad=True,
    snat=0.1,               # relative damping
    snat_abs_damping=1e-4,  # absolute damping floor
    distributed="global",
):
    opt = heavyball.AdamW(
        heavyball.snat_param_groups(model),
        lr=1e-3,
        second_moment=heavyball.TRUEGRAD,
        storage_dtype="bfloat16+8",
        master_weights=True,
    )
    for batch in loader:
        model(batch).backward()
        opt.step()
        opt.zero_grad(set_to_none=True)
```

![HeavyBall 4 Backward Statistics](assets/stats_benchmarks.png)

*1× RTX 4090 (`bfloat16`, median across 3 fresh processes):* `TrueGrad + SNAT` shares factor extraction, completing `Transformer (4×256)` in `12.75 ms` (vs `4.01 ms` plain / `9.51 ms` `TrueGrad` / `7.66 ms` `SNAT`), `Tied Head (4096×256)` in `1.67 ms` (vs `0.78 ms` plain), and `Dual Norm (6×128, S=512)` in `10.59 ms` (**20% faster** than separate `TrueGrad` + `SNAT` passes).

*4× RTX 4090 distributed `SNAT` (`16×2048` `bfloat16`, 3 fresh processes):* owner-sharded `distributed="global"` runs 4 solves/rank vs 16 solves/rank for `"local"`, cutting backward+SNAT time from `162.16 ms` to **`102.51 ms`** (**1.58× faster**) on `fsdp4` and from `236.56 ms` to **`126.65 ms`** (**1.87× faster**) on `hsdp2x2`.

---

## Streaming Backward Hooks (`step_in_backward`)

For memory-constrained elementwise training without gradient accumulation, `step_in_backward(opt)` attaches compiled `post_accumulate_grad_hook`s that update each parameter and free `param.grad = None` immediately during backward while sharing a single compiled kernel across identical-shape layers:

```python
opt = heavyball.AdamW(model.parameters(), lr=3e-4, storage_dtype="bfloat16+8", master_weights=True)

with heavyball.step_in_backward(opt):
    for batch in loader:
        model(batch).backward()  # updates each leaf and frees param.grad in-flight
```

`step_in_backward` compiles **1 shared kernel** across all identical-shape layers (compatible with `torch.compile(model)` and `master_weights=True`), trading per-leaf kernel fusion for near-complete gradient peak VRAM elimination (*1× RTX 4090, `1024×1024` `bfloat16` MLP, `storage_dtype="bfloat16+8", master_weights=True`, 3 fresh processes*):

| Depth | Standard Peak VRAM | `step_in_backward` Peak VRAM | VRAM Saved | Standard Step | `step_in_backward` Step | Compiled Graphs |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 8 layers | 104.2 MiB | **90.5 MiB** | `-13.8 MiB` (`-13.2%`) | 1.33 ms | 2.52 ms | 1 |
| 16 layers | 200.2 MiB | **170.7 MiB** | `-29.5 MiB` (`-14.7%`) | 3.54 ms | 4.69 ms | 1 |
| 32 layers | 392.2 MiB | **331.2 MiB** | `-61.0 MiB` (`-15.5%`) | 4.67 ms | 9.08 ms | 1 |

Incompatible setups (whole-leaf matrix optimizers, `Modal` optimizers, `SAM`, step-dependent schedules, or backward-stat reads) fail fast with `ValueError`.

---

## Composition, Constraints & `SAM`

Every optimizer is built from `@transform` functions (`direction -> commit -> retract`) and supports injecting `pre` / `post` transforms, clipping, caution, MARS, PALM, and manifold/norm constraints without subclassing:

```python
# Constrained optimizer with spectral-ball retraction and cautious weight decay
opt = heavyball.MuonAdamW(
    model.parameters(),
    lr=2e-3,
    caution=True,
    cautious_weight_decay=True,
    post=heavyball.spectral_ball(1.0),
)

# Sharpness-Aware Minimization with selectable normalizer ("global", "leaf", "rms", None, or callable)
sam = heavyball.SAM(opt, ball=0.05, adaptive=True, normalizer="leaf")

def closure():
    loss = model(batch)
    loss.backward()
    return loss

loss = sam.step(closure)

# Mix optimizers cleanly across parameter groups
split = heavyball.SplitOpt([
    {"params": matrix_params, "optimizer": heavyball.SOAP, "lr": 2e-3, "max_precond_dim": 1024},
    {"params": embed_and_norm_params, "optimizer": heavyball.AdamW, "lr": 1e-3},
])
```

Available built-in transforms and constraints include `frob_ball`, `row_ball`, `row_sphere`, `spectral_ball`, `hyperball`, `oblique`, `spel`, `orthograd`, `cautious_wd`, `amp_clip`, `online_ema`, `relative_update`, `sign`, `grafted`, and `polar_express`.

Writing a custom compiled transform takes a few lines:

```python
import torch
from heavyball import AdamW, transform

def soft_clip(scale: float = 1.0):
    @transform()
    def step(u, leaf, state, cells):
        return scale * torch.tanh(u / scale)

    return step

opt = AdamW(model.parameters(), lr=1e-3, post=soft_clip(1.0))
```

---

## Convergence Ablations

![HeavyBall 4 Convergence Ablations](assets/convergence_ablations.png)

*4×256 SwiGLU Causal LM (`3.4M` params, `seq=128, batch=32`, identical seed, data stream, and warmup+cosine LR schedule), 1× NVIDIA GeForce RTX 4090, `PyTorch 2.16.0+cu135`:*

- **Low-LR precision & master-weight ablation (Panel A, 1,000 steps, `lr=3e-4 → 3e-5`, `weight_decay=0.1`):**
  - `PyTorch bf16 AdamW (fused)` stalls at **`3.9819`** (`+0.1118` nats worse than `fp32` baseline **`3.8701`**) due to round-to-nearest `bfloat16` weight swamping.
  - HeavyBall deterministic SR (`storage_dtype="bfloat16"` / `"float16"`) drops the gap from `+0.1118` to **`+0.0002`** (`3.8703` / `3.8705`) in the exact same **`19.3 MiB`** footprint (**-50%** vs `fp32`'s `38.7 MiB`).
  - HeavyBall `storage_dtype="bfloat16+8"` + `master_weights="bfloat16+8"` reaches **`3.8702`** (`29.0 MiB`), and `master_weights=True` (`bfloat16+16`) reaches **`3.8701`** (**`+0.00003` nats** vs full `fp32`, `32.2 MiB`).
- **Multi-family optimizer + `TrueGrad` / `SNAT` convergence (Panel B, 800 steps, `storage_dtype="bfloat16+8", master_weights=True`):**
  - Second-order Kronecker methods reach the lowest held-out loss in ~2 epochs (`SOAP`: **`3.678`**, `PSGDNS4`: **`3.685`**, `PSGDKron`: **`3.710`**) ahead of first-order baselines (`AdEMAMix`: `3.721`, `AdamW`: `3.722`), while analytical `AdamW + TrueGrad` (`3.724`) and `AdamW + SNAT` (`3.726`) converge cleanly end-to-end and `SFAdamW` (`3.844`) resists multi-epoch overfitting across all 6 epochs.

---

## Optimizer Portfolio Benchmarks

![HeavyBall 4 Optimizer Portfolio](assets/optimizer_portfolio.png)

*4×512 Transformer (`16.8M` `bfloat16` params, `batch=4, seq=128`), 1× NVIDIA GeForce RTX 4090, `PyTorch 2.16.0+cu135`, `mode="max-autotune-no-cudagraphs"`, median `[min, max]` across 3 fresh processes. Note: PyTorch `AdamW` allocates `bfloat16` optimizer state matching `bfloat16` parameters (`64.0 MiB`), whereas HeavyBall defaults to `storage_dtype="float32"` (`128.1 MiB`); pass `storage_dtype="bfloat16"` or `"bfloat16+8"` for 2–3 B/param state.*

| Backend | Optimizer | Optimizer Step (ms) | Full Train Step (ms) | CUDA Kernels / Step | State Memory |
| --- | --- | ---: | ---: | ---: | ---: |
| HeavyBall | `SGD` | 0.57 `[0.56, 0.62]` | 8.61 | 14 | 64.0 MiB |
| HeavyBall | `AdamW` (`fp32` state) | 0.50 `[0.50, 0.54]` | 9.52 | 14 | 128.1 MiB |
| PyTorch `foreach` | `AdamW` (`bf16` state) | 0.47 `[0.47, 0.48]` | 6.85 | 8 | 64.0 MiB |
| PyTorch `fused` | `AdamW` (`bf16` state) | 0.35 `[0.28, 0.36]` | 5.29 | 2 | 64.0 MiB |
| HeavyBall | `LaProp` | 0.57 `[0.43, 0.61]` | 9.60 | 14 | 128.1 MiB |
| HeavyBall | `SFAdamW` | 0.47 `[0.44, 0.50]` | 8.28 | 16 | 128.1 MiB |
| HeavyBall | `AdEMAMix` | 0.62 `[0.59, 2.15]` | 8.87 | 14 | 192.2 MiB |
| HeavyBall | `MuonAdamW` | 2.15 `[2.13, 2.19]` | 6.57 | 110 | 64.1 MiB |
| HeavyBall | `PSGDNS4` | 3.72 `[3.72, 3.76]` | 7.91 | 272 | 86.2 MiB |
| HeavyBall | `SPlus` | 9.07 `[9.06, 9.11]` | 11.75 | 67 | 756.1 MiB |
| HeavyBall | `SOAP` (`max_precond_dim=1024`) | **18.82** `[18.79, 19.30]` | 21.99 | 55 | 172.1 MiB |
| HeavyBall | `PSGDKron` | 23.90 `[23.80, 23.91]` | 27.76 | 782 | 250.1 MiB |
| HeavyBall | `OnlineKLShampoo` | 53.37 `[53.37, 53.39]` | 55.21 | 375 | 250.2 MiB |
| HeavyBall | `SOAP` (`max_precond_dim=10000`) | 78.05 `[75.95, 81.40]` | 76.91 | 69 | 500.1 MiB |

### Reproducing Benchmarks & Charts

```bash
# Single-GPU portfolio & storage precision / master weights
python3 -m heavyball.tests.bench_compare --backend heavyball --optimizer AdamW --layers 4 --width 512 --dtype bfloat16 --storage float32
python3 -m heavyball.tests.bench_compare --backend heavyball --optimizer SOAP --layers 4 --width 512 --dtype bfloat16 --storage float32 --max-precond-dim 1024
python3 -m heavyball.tests.bench_compare --backend heavyball --optimizer AdamW --layers 8 --width 1024 --batch 2 --dtype bfloat16 --storage bfloat16+8 --master-weights bfloat16+16

# Low-LR precision/master-weight & multi-family convergence ablations + step_in_backward sweep
python3 -m heavyball.tests.bench_ablations --track precision --steps 1000 --eval-every 50 --lr 3e-4
python3 -m heavyball.tests.bench_ablations --track optimizers --steps 800 --eval-every 40
python3 -m heavyball.tests.bench_ablations --track hooks

# 4-GPU FSDP2 / HSDP cross-layer sharding, distributed SNAT & production seams
torchrun --standalone --nproc-per-node=4 -m heavyball.tests.bench_dist --optimizers MuonAdamW SOAP --sharded all --mode both
torchrun --standalone --nproc-per-node=4 -m heavyball.tests.test_production_seams --mode dist

# Analytical TrueGrad & SNAT backward statistics
python3 -m heavyball.tests.bench_stats --case transformer --mode both --dtype bfloat16

# Regenerate all charts from collected JSONL logs
python3 heavyball/tests/plot_benchmarks.py --single single_gpu.jsonl --storage storage.jsonl --dist dist.jsonl --stats stats.jsonl --ablations ablations.jsonl --out-dir assets
```

---

## Citation

If you use HeavyBall in your research, please cite [CITATION.cff](CITATION.cff):

```bibtex
@software{nestler2026heavyball,
  author  = {Nestler, Lucas and {HomebrewML contributors}},
  title   = {HeavyBall},
  version = {4.0.0},
  year    = {2026},
  url     = {https://github.com/HomebrewML/HeavyBall},
  license = {BSD-2-Clause}
}
```

## License

HeavyBall is released under the [BSD-2-Clause License](LICENSE).

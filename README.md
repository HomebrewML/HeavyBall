# HeavyBall 4

CUDA GPU-only, compile-first PyTorch optimizer library targeting `PyTorch >= 2.16.0` on `CUDA 13.5` (`cu135`).

Every optimizer is a clean chain of reusable `@transform` functions over an ordinary `torch.optim.Optimizer` — no IR, no planner/engine layer, no parameter/gradient slabs, no hand-rolled Triton kernels, no `torch._foreach_*`, and no legacy wrappers or shims. Each `step()` compiles as one `fullgraph=True, dynamic=False` graph under `max-autotune-no-cudagraphs` across all active parameter groups, with 0-d `float64` hyperparameter cells so scheduler updates never recompile.

## Quick Start

Requires Linux/CUDA with `torch>=2.16.0,<3.0.0` (`cu135`).

```python
import heavyball

opt = heavyball.AdamW(model.parameters(), lr=1e-3)
opt = heavyball.MuonAdamW(model.parameters(), lr=2.5e-3, caution=True, mars=True, palm=True)
opt = heavyball.SOAP(model.parameters(), lr=3e-3, storage_dtype="bfloat16+8")

# Zero-allocation meta-tensor execution and state-size summary
summary = opt.summary()
```

Composable keyword options across optimizers:
- `caution=True`, `mars=True` (`mars_gamma`), `palm=True` (`beta2_scale`)
- `gradient_clipping` / `update_clipping`: `"l2_clip"`, `"rmsnorm_clip"`, `"trust_region_clip"`, `"a_law_compress"`, `"mu_law_compress"`, `"softsign_compress"`
- `storage_dtype`: `"float32"` (wide compute dtype), `"bfloat16"` (stochastic rounding), or `"bfloat16+8"` (`bfloat16` + `int8` correction, 15 fraction bits; symmetric Gram covariances and orthogonal/spectral factors remain in wide dtype)
- `gradient="snat"`, `second_moment="truegrad"` (paired with `heavyball.attach(...)` or `heavyball.observe(...)`; requesting a statistic that no active transform reads raises `ValueError`)
- `cross_layer_sharding=True` (default; set `False` to use `AllGatherExchange`)

`p.grad is None` skips a parameter cleanly; an allocated zero gradient advances it.

## Backward Statistics (`TrueGrad`, `SNAT`, Custom Producers), `SAM`, and `SplitOpt`

```python
# Typed producer API (call after fully_shard when using FSDP2/HSDP).
# Under DP/FSDP2/HSDP, distributed="global" (default) uses sample-weighted TrueGrad
# reductions and owner-sharded single-solve cross-rank SNAT via sharding.exchange_tensors.
handle = heavyball.attach(
    model,
    [heavyball.TrueGrad(granularity="example", distributed="global"), heavyball.SNAT(damping=0.1, distributed="global")],
    scaler=scaler,
)
# Equivalent convenience wrapper:
# handle = heavyball.observe(model, truegrad=True, snat=0.1, scaler=scaler)
opt = heavyball.AdamW(model.parameters(), lr=1e-3, gradient="snat", second_moment="truegrad")
# ... forward, backward, opt.step(), opt.zero_grad()
handle.remove()

# SAM compiles one graph per phase (perturb, restore, inner step) and restores weights on failure.
sam = heavyball.SAM(heavyball.MuonAdamW(model.parameters(), lr=2e-3), ball=0.05, adaptive=True)

# SplitOpt composes different optimizers per parameter group.
split = heavyball.SplitOpt([
    {"params": matrices, "optimizer": heavyball.Muon, "lr": 2e-2},
    {"params": vectors, "optimizer": heavyball.AdamW, "lr": 1e-3},
])
```

Custom research statistics implement the typed `StatProducer` protocol and declare a `StatKey` read by `@transform(..., reads=(...))`.

## FSDP2 / HSDP and Distributed Checkpointing

Elementwise state stays sharded as DTensors. Whole-leaf matrix preconditioners (`SOAP*`, `KLShampoo*`, `Shampoo`, `PSGD*`, `QSGD`, `LATHER`, `SUDSAdamW`, `Muon*`, `Scion`, `AdaMuon`, `NorMuon`, `PolarGrad`, `Aurora`, `SpEL`) are assigned deterministically to one owner rank via cost-balanced `all_to_all_single` functional collectives inside the compiled step (with `Shard(0)` and HSDP `Replicate(), Shard(0)` meshes spanning the world; tensor-parallel placements raise `ValueError`). `SNAT(distributed="global")` reuses the same `sharding.py` owner assignment and `exchange_tensors` / `Exchange` machinery so each shared layer's cross-rank Gram is solved once across the world.

When loading a `torch.distributed.checkpoint` (DCP) into a fresh optimizer on live model weights, call `opt.init_state()` before `get_optimizer_state_dict(model, opt)`:

```python
opt.init_state()
state = {"optimizer": get_optimizer_state_dict(model, opt)}
dcp.load(state, checkpoint_id=path)
set_optimizer_state_dict(model, opt, optim_state_dict=state["optimizer"])
```

This allocates state buffers and registers lazily created `param_groups` metadata without compiling kernels or letting DCP's `_init_optim_state` invoke `step()` on trained weights (which would re-initialize `Scion` or retract `SpEL`).

## Exported API (47 Optimizers + 16 Core/Stats Symbols = 63 Exports)

Six non-test modules (`5,324` lines total: `__init__.py`, `elementwise.py`, `matrix.py`, `optimizer.py`, `sharding.py`, `stats.py`) plus `py.typed`:

- **Elementwise & modal (18):** `AdamW`, `SGD`, `RMSprop`, `LaProp`, `NAdam`, `AdEMAMix`, `ADOPT`, `AdamC`, `UnscaledAdamW`, `SignLaProp`, `OrthoLaProp`, `LaPropOrtho`, `HyperBallAdamW`, `Lion`, `SignSGD`, `SFAdamW`, `MSAM`, `MSAMLaProp`.
- **Orthogonal & Scion (8):** `Muon`, `MuonAdamW`, `MuonLaProp`, `Scion`, `AdaMuon`, `NorMuon`, `PolarGrad`, `Aurora`.
- **SOAP, KL-SOAP & Shampoo (13):** `SOAP`, `KLSOAP`, `HeavySOAP`, `HeavyKLSOAP`, `SOLP`, `HeavySOLP`, `SOAPNAdam`, `HeavySOAPNAdam`, `SOAPAdEMAMix`, `HeavySOAPAdEMAMix`, `KLShampoo`, `HeavyKLShampoo`, `Shampoo`.
- **PSGD, LATHER, SUDS & manifolds (8):** `PSGDKron`, `PSGDPRO`, `QSGD`, `PSGDLRA`, `LATHER`, `SUDSAdamW`, `Oblique`, `SpEL`.
- **Core & stats (16):** `ExecutionSummary`, `SNAT`, `SNAT_KEY`, `TRUEGRAD`, `StatKey`, `StatProducer`, `StatsHandle`, `TrueGrad`, `attach`, `observe`, `MODE`, `SAM`, `Optimizer`, `SplitOpt`, `compile_step`, `transform`.

Modal optimizers (`SFAdamW`, `MSAM`, `MSAMLaProp`) require `opt.eval()` before evaluation and `opt.train()` before resuming training; calling `step()` in eval mode raises `RuntimeError`.

## Measured Performance (`RTX 3090`, `torch 2.16.0+cu135`, CUDA 13.5, `max-autotune-no-cudagraphs`)

Three fresh processes per configuration with empty per-run `TORCHINDUCTOR_CACHE_DIR` (medians with `[min, max]` across 3 runs):

**AdamW microbenchmark (`bench_adamw_cmp.py`, 135 leaves, 7 shapes, `float32`):**

| Scale | `hb4_combo` (`µs`, cold `s`, kern) | `hbmain` (`µs`, cold `s`, kern) | `torch_foreach` (`µs`) | `torch_fused` (`µs`) | `hb4` vs `hbmain` |
| --- | ---: | ---: | ---: | ---: | ---: |
| `SCALE=1` | `1039.1 [1033.7, 1054.2]` (`107.9s`, `17`) | `4212.6 [4187.8, 4268.3]` (`70.1s`, `27`) | `1525.6 [1516.3, 1537.8]` | `449.4 [448.4, 455.1]` | **4.05×** |
| `SCALE=4` | `1083.0 [1062.8, 1135.5]` (`125.7s`, `17`) | `4317.5 [4297.9, 4488.6]` (`72.3s`, `27`) | `1569.0 [1564.9, 1571.6]` | `468.6 [459.9, 473.0]` | **3.99×** |

**Single-GPU head-to-head (`bench_baseline.py`, `4×512`, `bfloat16`, `max_precond_dim=512` on `SOAP`/`PSGDKron`):**

| Optimizer | `hb4` opt (`ms`) | `hbmain` opt (`ms`) | Speedup | `hb4` train (`ms`) | `hb4` cold `s1+s2` (`s`) | `hbmain` cold `s1+s2` (`s`) | `hb4` vs `hbmain` peak VRAM (`MB`) | `hb4` / `hbmain` graphs, breaks, kern |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `AdamW` | `0.507 [0.498, 0.511]` | `1.371 [1.359, 1.395]` | **2.70×** | `15.010` | `80.8` | `56.9` (`+42%`) | `315.3` vs `358.7` (`-12%`) | `1,0,5` / `1,0,11` |
| `LaProp` | `0.497 [0.495, 0.498]` | `1.475 [1.442, 1.489]` | **2.97×** | `15.040` | `72.8` | `32.3` (`+126%`) | `320.3` vs `304.7` (`+5%`) | `1,0,5` / `1,0,34` |
| `SGD` | `0.474 [0.473, 0.486]` | `1.615 [1.606, 1.627]` | **3.40×** | `14.952` | `66.8` | `27.5` (`+143%`) | `218.2` vs `226.7` (`-4%`) | `1,0,3` / `2,0,68` |
| `SFAdamW` | `0.519 [0.512, 0.524]` | `1.996 [1.979, 2.039]` | **3.84×** | `15.081` | `68.3` | `56.3` (`+21%`) | `321.8` vs `252.2` (`+28%`) | `1,0,5` / `2,0,64` |
| `AdEMAMix` | `0.663 [0.662, 0.663]` | `1.607 [1.605, 1.614]` | **2.42×** | `15.224` | `56.4` | `67.3` (`-16%`) | `377.9` vs `436.8` (`-14%`) | `1,0,6` / `1,0,23` |
| `MuonAdamW` | `4.865 [4.748, 5.439]` | `6.509 [6.508, 6.735]` | **1.34×** | `16.902` | `248.9` | `144.7` (`+72%`) | `332.2` vs `226.6` (`+47%`) | `1,0,1742-1744` / `8,0,1863-1866` |
| `SOAP` | `26.928 [26.289, 26.963]` | `27.953 [27.690, 28.015]` | **1.04×** | `30.163` | `1216.3` (`39.9+1175.9`) | `863.4` (`192.2+671.6`, `+41%`) | `706.2` vs `519.4` (`+36%`) | `3,0,1341-1347` / `33,0,1006` |
| `PSGDKron` | `14.780 [14.753, 14.883]` | `19.070 [18.894, 19.280]` | **1.29×** | `21.592` | `1004.8` | `888.4` (`+13%`) | `486.5` vs `334.1` (`+46%`) | `1,0,851-856` / `46,5,1116-1117` |

For reference on `4×512 bfloat16`, `torch_fused` `AdamW` measured `0.319 [0.318, 0.319] ms` (`14.031 ms` train, `201.7 MB`). Single-GPU `hb4` beats `origin/main` on steady-state optimizer step time across all 8 optimizers (`1.04×–3.84×`, `4.05×` on 135-leaf `AdamW`), with higher peak VRAM (`+36–47%` on `MuonAdamW`/`SOAP`/`PSGDKron`) and longer total cold compile on most optimizers (`SOAP` step 1 compiles in `39.9s` vs `192.2s`, while its step 2 preconditioner refresh compiles in `1175.9s` vs `671.6s`, yielding `1216.3s` vs `863.4s` total).

**Single-GPU `bench_model.py` (`layers=12, width=1024`, `bfloat16`):**
- `AdamW`: warm step `39.96 [39.73, 40.29] ms`, cold 1st step `265.11 [240.46, 285.82] s`, 2nd step `0.04 [0.03, 0.04] s`.
- `MuonAdamW`: warm step `90.58 [90.20, 94.60] ms`, cold 1st step `426.93 [374.47, 488.97] s`, 2nd step `0.10 [0.09, 0.10] s`.

**4-GPU `bench_dist.py` (`layers=4, side=512`, `bfloat16`, `world=4`, `4× RTX 3090`):**

| Optimizer | Setting | `cross_layer_sharding=True` opt (`ms`) / peak (`MB`) | `cross_layer_sharding=False` opt (`ms`) / peak (`MB`) | Speedup / mem delta |
| --- | --- | ---: | ---: | ---: |
| `MuonAdamW` | `hsdp2x2` | `1.15 [1.14, 1.18]` / `18.6` | `1.63 [1.59, 1.89]` / `30.0` | **1.42×** / `-38.0%` |
| `MuonAdamW` | `fsdp4` | `1.30 [1.28, 1.34]` / `19.6 [15.7, 19.6]` | `1.67 [1.60, 1.75]` / `30.0 [29.0, 32.0]` | **1.28×** / `-34.7%` |
| `MuonAdamW` | `replicated` | `0.75 [0.75, 0.80]` / `20.0 [19.0, 20.0]` | `0.53 [0.48, 0.59]` / `30.0 [30.0, 31.0]` | `0.71×` / `-33.3%` |
| `SOAP` | `hsdp2x2` | `3.00 [2.99, 3.05]` / `25.1` | `9.33 [9.12, 9.77]` / `84.0` | **3.11×** / `-70.1%` |
| `SOAP` | `fsdp4` | `2.84 [2.83, 2.86]` / `26.1` | `9.99 [9.75, 10.04]` / `84.0` | **3.52×** / `-68.9%` |
| `SOAP` | `replicated` | `2.84 [2.82, 2.85]` / `27.0` | `8.87 [8.61, 9.08]` / `86.0` | **3.12×** / `-68.6%` |

**4-GPU global `SNAT` (`bench_dist.py --mode snat`, `layers=16, side=512`, `bfloat16`, `world=4`):**

| Setting | `distributed="global"` bwd (`ms`) / solves (`rank0`/`total`) / peak (`MB`) | `distributed="local"` bwd (`ms`) / solves (`rank0`/`total`) / peak (`MB`) | Speedup / mem delta |
| --- | ---: | ---: | ---: |
| `hsdp2x2` | `22.90 [22.88, 23.63]` / `4`/`16` / `28.8` | `32.62 [32.48, 34.68]` / `16`/`64` / `46.8` | **1.42×** / `-38.5%` |
| `fsdp4` | `22.76 [22.75, 23.03]` / `4`/`16` / `60.8` | `27.58 [27.52, 28.94]` / `16`/`64` / `71.8` | **1.21×** / `-15.3%` |

Reuse a persistent `TORCHINDUCTOR_CACHE_DIR` across training jobs to amortize cold `max-autotune-no-cudagraphs` compilation.

## Verification

Run the CUDA verification suite (`113` release gates across `47` optimizer contracts, `17` single-GPU gates, and `49` world-4 distributed/reshard/stats gates):

```bash
bash heavyball/tests/references.sh
bash heavyball/tests/all.sh
# Or parallel 4-node release shards via ci/gpu_tests.py --tier release --nodes 4
```

See [`heavyball/DESIGN.md`](heavyball/DESIGN.md) for architecture details and known limitations, and [`CHANGELOG.md`](CHANGELOG.md) for breaking changes from HeavyBall 3.x.

## License

BSD-2-Clause. See [`LICENSE`](LICENSE).

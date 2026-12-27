# Changelog

## 4.0.2

Correctness and edge-case hardening from a first-principles audit of HeavyBall 4.0.1 (all verified on 4× RTX 4090 under `max-autotune-no-cudagraphs`), plus redesigned visual documentation.

### Numerical & State Correctness
- **Zero-Gram `refine()` precision guard (`heavyball/matrix.py`):** Preserve the orthonormal basis `q` bit-exactly when a Gram slice is identically zero instead of running QR on subnormal-lifted columns, while staying bit-identical on all non-zero Grams.
- **`SPlus` step-0 `eval()` guard (`heavyball/matrix.py`):** Return early in `SPlus.switch()` when `step <= 0` so unstepped or `init_state()` parameters are not overwritten with zeros on `eval()`.
- **`step_in_backward()` clock isolation (`heavyball/optimizer.py`):** Clear `_synced_groups` and `_clear_fast_grads()` in `BackwardStepHandle.__init__()` so returning from asymmetric `step_in_backward()` to `opt.step()` never reuses a stale `shared_clock` for bias correction.
- **`float16` row-mean precision in `NorMuon` & `Dion3` (`heavyball/matrix.py`):** Keep `(rows, 1)` `row_ms` squared row-mean accumulators in `float32` (`wide=("row_ms",)`) when `storage_dtype="float16"`.

### Distributed, Edge Cases & Validation
- **`Scion` 2D FSDP2+TP (`_StridedShard`) initialization (`heavyball/matrix.py`):** Slice deterministic CPU `scion_init` buffers via `layout(param).local_slice` directly into `local(param)` with empty-shard guards.
- **Canonical `AllGatherExchange` collective order (`heavyball/sharding.py`):** Sort `packed_dim0` collectives largest-shard-group-first to avoid cross-mesh collective inversions.
- **Empty-group, empty-batch & stride guards (`heavyball/matrix.py`, `heavyball/stats.py`, `heavyball/elementwise.py`, `heavyball/optimizer.py`):** Guard `PSGDLRA.rank_of()` / `lra_init()` for empty param groups, `_factor_sum_squares()` for 0-element microbatches/MoE slices, and `SNAT._finalize_global()` `DTensor.from_local` with explicit contiguous strides; validate 3-tuple `betas` in `Adan` (`_h_adan`) and fix `_shard_meta` typing (`tuple[str, ...]`).

### Documentation
- **Visual README & diagrams (`README.md`, `assets/`):** Redesigned README with dark/light SVG architecture diagrams (`hero`, `precision-layout`, `distributed-arch`, `composition`) and PyPI-safe absolute asset URLs.

## 4.0.1

Bug-fix release hardening real-world FSDP2/HSDP/2D-TP, PyTorch Lightning, DCP checkpointing, `observe()`, `step_in_backward()`, and wrapper ergonomics discovered through end-to-end 4-GPU dogfooding.

### Distributed & Sharding
- **Native 2D FSDP2+TP (`_StridedShard`) & mixed 1D+2D meshes (`heavyball/sharding.py`, `heavyball/optimizer.py`, `heavyball/matrix.py`):** Full symbolic interval chunking and reassembly for PyTorch `parallelize_module` (`ColwiseParallel`/`RowwiseParallel`) + `fully_shard` placements (`(_StridedShard(dim=0, sf=tp), Shard(dim=0))`), multi-group `dim0_groups`, and `AllGatherExchange` / `_row_norm_init` support.
- **Per-domain whole-leaf load balancing & canonical collective ordering:** Key `Optimizer._loads` per candidate communication domain so mixed 1D FSDP2 (`embed`/`head`) + 2D FSDP2+TP (`blocks`) models always agree on whole-leaf owners across all ranks, and order `_GroupedExchange` collectives largest-mesh-first to prevent cross-mesh stream inversions.
- **Zero HSDP/DDP replica drift in init, modal swaps, and Hessian updates:** Scope `Optimizer._init` and `SophiaG.update_hessian()` packing under `_rounding_scope`, and make `write_modal` + `MSAMLaProp.switch` strictly deterministic RTN for `bfloat16+8`.
- **Empty-shard `row_ball` / `row_sphere` deadlock fix:** Guard `_row_constraint` on zero local rows (`p.shape[row_dim] == 0`) instead of `p.numel() == 0` so ranks holding `(rows, 0)` trailing `Shard(1)` shards still participate in `leaf_row_norm` reductions.
- **FSDP2 / DCP checkpointing & `Modal` eval/train hygiene:**
  - Normalize `train_mode` in `Modal._normalize_group` and `_hessian_updates` in `SophiaG._normalize_group` so `param_groups` schemas stay invariant from `__init__` through DCP save/reshard/load.
  - Wrap `SPlus` `param_buffer` as a `DTensor` on `eval()`, distribute plain full `param_buffer` on `SPlus.load_state_dict`, and reshard stale FSDP2 root/ZeRO-2 buffers after `Modal.eval()` / `Modal.train()`.
  - Gather non-rank-0 owner-only whole-leaf state onto rank 0 during `StateDictOptions(full_state_dict=True)` saves and drop foreign owner state on load; fail loudly on legacy FSDP1 (`FlatParameter` / Lightning `FSDPStrategy`).

### Backward Observation, Stepping, Wrappers & Constraints
- **FSDP2 `observe()` + `model.zero_grad(set_to_none=True/False)` (`heavyball/stats.py`):** Track `StatsHandle._published` via weakref + `_version` directly on `leaf.grad` instead of transient `id(local(grad))`, preventing CPython freelist collisions and `DTensor.to_local()` version mismatches while preserving loud un-cleared `SNAT` accumulation rejection and `TrueGrad` accumulation. Invalidate stale hook-free Dynamo code caches on `observe()`, remap `fully_shard` parameters automatically, and handle empty 1-D shards under FSDP2.
- **`step_in_backward` + PyTorch `LRScheduler` (`heavyball/optimizer.py`):** Mark `opt._opt_called = True` and advance `opt._step_count` once per backward pass (reset via autograd callback) so `LRScheduler.step()` no longer emits spurious ordering warnings or skips the first LR; enforce the `float16` `master_weights` rejection inside hooks.
- **`SplitOpt` & `SAM` lifecycle (`heavyball/optimizer.py`):** Reject `step()` atomically when any group is in `eval()` mode (preventing partial child mutations or wasted closures), wire `SplitOpt.add_param_group` (requiring `'optimizer'`) and `SAM.add_param_group`, preserve live `param_groups` / `_SplitState` across `load_state_dict`, and keep all `param_groups` entries strictly `torch.load(weights_only=True)` / DCP primitive-safe.
- **Composable transforms & typing (`heavyball/matrix.py`):** Allow `post=heavyball.oblique`, `post=heavyball.spel`, and `pre=mano` on mixed 0-D/1-D/2-D/3-D parameter models, accept bare callables for `pre=`/`post=`, fix `Dion`/`Dion2`/`Dion3` `adjust_lr` `Literal` type annotations (`"spectral_norm" | "rms_norm"`), and pad odd non-4-aligned PSGD matrices cleanly for Triton matmul prologues.

## 4.0.0

HeavyBall 4.0.0 is a CUDA GPU-only, compile-first PyTorch optimizer library targeting `PyTorch >= 2.16.0` (`cu135`).

### Architecture & Execution
- **Composable `@transform` optimizer engine (`heavyball/optimizer.py`):** Plain `torch.optim.Optimizer` subclass with model-owned parameters, gradients, and `state[p]`; 3-stage `direction -> commit -> retract` execution with a single terminal `store` per step; 0-d `float64` hyperparameter cells (zero recompiles on scheduler updates); strict pre-step validation before mutating state; automatic occurrence scoping for duplicate state keys; immediate release of gradient and observation references after `step()`; and single-graph `torch.compile(..., mode="max-autotune-no-cudagraphs", fullgraph=True, dynamic=False)` execution.
- **Precision codecs & transparent `master_weights`:**
  - `storage_dtype` supports `"float32"`, `"bfloat16"`, `"bfloat16+8"` (15-bit stochastically rounded `bf16 + int8`), `"bfloat16+16"` (lossless 32-bit `bf16 + int16` with unbiased round-to-nearest `bf16` and pure float32 arithmetic reconstruction), and `"float16"` (exact deterministic value-space stochastic rounding across normals and subnormals with finite clamping to `±65504`).
  - `master_weights` (`False` | `True` / `"bfloat16+16"` | `"bfloat16+8"`) stores residual low bits in `state[p]["param.ecc"]` alongside `bfloat16` weights—giving exact `fp32` master-weight precision at 4 bytes/param (`True` / `"bfloat16+16"`) or 15-bit accumulation at 3 bytes/param (`"bfloat16+8"`) without duplicating weights across elementwise, `Modal` (`eval()`/`train()`), `SAM`, whole-leaf matrix, retraction, and distributed/DCP resharding workflows.
  - Deterministic counter-hashed stateless stochastic rounding (`SplitMix64`) guarantees zero replica drift across HSDP/DDP and bit-identical behavior across arbitrary `DTensor` placements (`Shard(0)`, `Shard(1)`, 2D `(Shard(0), Shard(1))`).
- **Streaming backward hooks (`step_in_backward` / `BackwardStepHandle`):** Opt-in compiled `post_accumulate_grad_hook` stepping for compatible independent elementwise optimizers that updates each parameter and frees `param.grad = None` immediately during backward while sharing compiled kernels across identical-shape layers; loudly rejects incompatible configurations (whole-leaf matrix optimizers, `Modal`, `SAM`, step-dependent schedules, backward-stat reads).
- **Safe DCP initialization (`Optimizer.init_state()`):** Allocates optimizer state buffers and derived `param_groups` metadata without compiling kernels or modifying live parameters, with full `torch.distributed.checkpoint` save/load and world-size resharding support (including `.ecc` and `param.ecc`).
- **Full PEP 484 inline typing:** Complete inline type annotations across all public modules alongside `heavyball/py.typed`.

### Optimizers & Composition
- **Elementwise & modal:** `AdamW`, `SGD`, `RMSprop`, `LaProp`, `NAdam`, `AdEMAMix`, `ADOPT`, `AdamC`, `UnscaledAdamW`, `SignLaProp`, `OrthoLaProp`, `LaPropOrtho`, `HyperBallAdamW`, `Lion`, `SignSGD`, `SophiaG` (with `HESSIAN` and `update_hessian()`), `ADana` (`Dana-MK4`), `DanaStarMK4`, `Adan`, `SFAdamW`, `MSAM`, `MSAMLaProp`, `SPlus`.
- **Orthogonal, low-rank & Scion:** `Muon`, `MuonH`, `MuonAdamW`, `MuonLaProp`, `Scion`, `AdaMuon`, `NorMuon`, `PolarGrad`, `Aurora`, `Dion`, `Dion2`, `Dion3` (shared `polar_express`), `SinkGD`, `APOLLO`.
- **SOAP, KL-SOAP & Shampoo:** `SOAP`, `KLSOAP`, `HeavySOAP`, `HeavyKLSOAP`, `SOLP`, `HeavySOLP`, `SOAPNAdam`, `HeavySOAPNAdam`, `SOAPAdEMAMix`, `HeavySOAPAdEMAMix`, `KLShampoo`, `HeavyKLShampoo`, `Shampoo`, `OnlineKLShampoo`.
- **PSGD, LATHER, SUDS & manifolds:** `PSGDKron`, `PSGDPRO`, `QSGD`, `PSGDNS4`, `PSGDQuad`, `PSGDLRA`, `LATHER`, `SUDSAdamW`, `Oblique`, `SpEL`, `Mano`.
- **Wrappers, transforms & constraints:** `Optimizer`, `SAM` (`normalizer` in `"global"`, `"leaf"`, `"rms"`, `None`, or custom callable; pauses observation on first pass via `pause_observation()`), `SplitOpt`, `transform`, `compile_step`, `decay_cells`, `promote`, `store`, `grafted`, `pause_observation`, `set_param_stat`, `amp_clip`, `cautious_wd`, `frob_ball`, `hyperball`, `oblique`, `online_ema`, `orthograd`, `polar_express`, `relative_update`, `row_ball`, `row_sphere`, `sign`, `spectral_ball`, `spel`, and shared kwargs (`caution`, `cautious_weight_decay`, `mars`, `palm`, `pre`/`post`, `gradient_clipping`/`update_clipping`, `gradient=SNAT_KEY`, `second_moment=TRUEGRAD`, `graft`).

### Native PyTorch Distributed (`heavyball/sharding.py`)
- Works natively with existing PyTorch `DeviceMesh` and `DTensor` placements without custom sharding wrappers:
  - 1D FSDP2, 2D HSDP, sub-meshes inside pipeline/expert/context-parallel meshes (PP/EP/CP), TP `Shard(1)` (`RowwiseParallel`), and 2D `(Shard(0), Shard(1))` (FSDP2 + TP).
  - Elementwise state, `param.ecc`, and post-`whole` tails stay sharded as `DTensor`s; whole-leaf matrix preconditioners balance across layers via dtype-bucketed `all_to_all_single` functional collectives overlapped with local elementwise chains.
  - Default `cross_layer_sharding="shard"` keeps whole-leaf collectives strictly inside each parameter's shard group (zero inter-replica traffic under HSDP); `"world"` / `True` balances across the parameter's full `DeviceMesh`, and `False` gathers via `AllGatherExchange`.

### Backward Statistics (`heavyball/stats.py`)
- Unified `StatProducer` / `CaptureContext` / `StatsHandle` / `attach` / `observe` engine with shared factor extraction across `TrueGrad` and `SNAT` and sub-mesh-scoped distributed collectives.
- **Exact per-site factored `TrueGrad`:** Analytical factor contractions across 11 built-in modules (`Linear`, `Conv1d`/`Conv2d`/`Conv3d`, `Embedding`, `LayerNorm`, `RMSNorm`, `GroupNorm`, `BatchNorm1d`/`BatchNorm2d`/`BatchNorm3d`), additive microbatch accumulation, unequal-microbatch global weighting, and GPU-only count gathering.
- **Factored/dual/cross-Gram `SNAT`:** Supports both relative (`damping`) and absolute (`abs_damping`) damping with overflow/underflow-free rescaling; covers all 10 dense/convolutional/normalization modules and explicitly excludes `nn.Embedding` (use `snat_param_groups(model)` for strict explicit routing); rejects un-cleared multi-microbatch accumulation loudly with `RuntimeError`; supports single-solve cross-rank global SNAT with `O(N^2)` dual sufficient-statistics exchange.

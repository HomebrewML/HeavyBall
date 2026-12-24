# Changelog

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

# HeavyBall 4 Design

HeavyBall 4 is a CUDA GPU-only, compile-first optimizer library built on standard PyTorch ops and `torch.compile` targeting `PyTorch >= 2.16.0` on `CUDA 13.5` (`cu135`).

## Core Principles

- **Model-owned storage:** Parameters, gradients, `state[p]`, and `state_dict()` remain ordinary PyTorch objects. There is no IR, planner/engine layer, or parameter/gradient slab. `p.grad is None` skips a parameter; an allocated zero gradient advances it.
- **Compile contract:** Every ordinary `step()` compiles as one `fullgraph=True, dynamic=False` graph across all active parameter groups under `MODE = "max-autotune-no-cudagraphs"` (passed via public `MODE_OPTIONS` and `COMBO` dicts; `max_num_args=250` is optimal on `PyTorch 2.16+cu135`, while `512`/`1024` regress). Composite programs (`SAM`) compile one graph per phase (`perturb`, `restore`, inner `step`) with LRU cache eviction. Live hyperparameter and scheduler updates mutate persistent 0-d `float64` cells, producing zero recompiles; `self.hyper()` and requested `StatKey` bindings are validated before mutating `group["step"]` or calling `advance(group)`.
- **Strict op hygiene:** Zero hand-rolled Triton kernels, zero `torch._foreach_*`, zero private compiler/`_subclasses`/`_execution_engine` internals, and zero global compiler workarounds.

## Modules (`5,324` Lines + `py.typed`)

| Module | Responsibility |
| --- | --- |
| [`heavyball/__init__.py`](__init__.py) (`119` lines) | Public exports: `47` concrete optimizers + `16` core/stats symbols (`63` total). |
| [`heavyball/optimizer.py`](optimizer.py) (`1,612` lines) | `Optimizer`, `@transform(..., reads=...)`, `StatKey`, `TRUEGRAD`, `SNAT_KEY`, `ExecutionSummary` (`opt.summary()`), typed `@dataclass(slots=True)` plans (`_LeafMeta`, `_GroupPlan`, `_FastEntry`), `Stored`, `compile_step`, `stochastic_round`, unified `bfloat16+8` rounding, `promote`/`store`, `Shard(0)`-exact reductions, `hash_normal`, `init_state`/`prepare`, `SAM`, `SplitOpt`. |
| [`heavyball/elementwise.py`](elementwise.py) (`719` lines) | Unified `"rms"` (`torch.hypot`) diagonal transforms, inline zero-allocation `debias_cell` / `rms_update`, composable modifiers (`caution`, `mars`, `palm`, 6 clipping/compression modes), `orthograd`, `hyperball`, `Modal` (`SFAdamW`, `MSAM`, `MSAMLaProp`), and elementwise optimizers. |
| [`heavyball/matrix.py`](matrix.py) (`1,681` lines) | Whole-leaf and manifold transforms: `baddbmm`/`addmm` `newton_schulz`, `_gram_left`/`_gram_right`, `basis`, `refine`, `soap`/`kl_shampoo`/`shampoo`, `Muon*`, `Scion`, `AdaMuon`, `NorMuon`, `PolarGrad`, `Aurora`, `PSGDKron`, `PSGDPRO`, `QSGD`, `PSGDLRA`, `LATHER`, `SUDSAdamW`, `Oblique`, `SpEL`, DTensor-safe `kron_scale`. |
| [`heavyball/sharding.py`](sharding.py) (`248` lines) | `Layout`, deterministic greedy cost-balanced `owners()`, dtype-bucketed `exchange_tensors()` / `Exchange` (`all_to_all_single` functional collectives), and `AllGatherExchange` (`cross_layer_sharding=False`). |
| [`heavyball/stats.py`](stats.py) (`945` lines) | Typed `StatProducer` protocol, `CaptureContext`, `StatsHandle`, `attach(model, producers, ...)`, `TrueGrad(granularity, distributed, loss_reduction)`, `SNAT(damping, granularity, max_samples, distributed, loss_reduction)`, and thin `observe(...)` wrapper. |

## Transform Execution, Summary, and Sharding

Each optimizer maps parameter roles (e.g. `"matrix"` vs `"vector"`) to tuples of `@transform` functions. Transforms declare their state keys, hyperparameter validators, optional `init`, optional consumed `reads` (`StatKey` tuples), and whether they require the full leaf (`whole=True`), skip updating weights on the first step (`seeds=True`), or write `leaf.param` directly (`applies=True`). Requesting or binding a statistic that no active transform in the group reads raises `ValueError`.

- **`opt.summary()` (`ExecutionSummary`):** Traces group layouts on `meta` tensors with zero GPU allocation to report per-parameter route and owner rank, owner load balance, exact persistent state bytes (honoring `storage_dtype` and `_WIDE_KEYS`), estimated peak workspace bytes, required `StatKey`s, and compile mode.
- **Elementwise chains** (`whole=False`) stay local to each rank's DTensor shard. Leaf-wide reductions (`leaf_sum`, `leaf_max`, `leaf_norm`, `leaf_sum_dim0`, `leaf_max_dim0`, `leaf_col_norm`) emit functional `all_reduce` across the shard group inside the compiled graph, and `_norm_init` / `kron_scale` place `Partial("max")`/`Partial("sum")` only on `Shard` mesh dimensions so HSDP replicate dimensions are never double-counted and empty local shards never trigger `amax()` errors.
- **Whole-leaf chains** (`whole=True`) are assigned deterministically across ranks via `owners(costs, world_size)` (cost-balanced greedy descending, tie-broken by rank). With `cross_layer_sharding=True` (default), `Exchange` gathers each leaf's gradient (and parameter when `parameter=True`) to its owner rank using one `all_to_all_single` per dtype present in the group (all ranks participate per dtype to prevent bf16 empty-owner or mixed-dtype deadlocks), executes the chain once on the owner, and scatters updates back. Non-owners store only `{"step": ...}` in `state[p]`. Setting `cross_layer_sharding=False` switches to `AllGatherExchange`. Bounded `_exchanges` LRU (`_EXCHANGE_CACHE = 64`) prevents leaking dead active-subset entries.

## Distributed Checkpointing (DCP)

PyTorch DCP's `get_optimizer_state_dict(model, opt)` calls `_init_optim_state(opt)` when `opt.state` is empty, which sets `lr=0.0`, writes zero grads, and calls `opt.step()`. For `Scion` (first-step orthogonal/zero re-init) and `SpEL` (Stiefel retraction even at `lr=0.0`), that mutates live trained parameters.

Calling `opt.init_state()` before `get_optimizer_state_dict(model, opt)` on a fresh optimizer:
1. Calls `self.prepare(group)` to register lazily created `param_groups` keys (`step`, `weight_sum`, `ckp1`, `cumulative_prob`, `tick`, `use_cache`, `precond_step`, `precond_u`, `param_count`, `rank`) so DCP loads them instead of dropping them. Note `Modal` omits `train_mode` in `prepare()` because `train_mode` is only written on `.eval()` / `.train(False)`.
2. Allocates all state tensors (gathering whole leaves onto their owner ranks) with zero dummy grads without compiling kernels or modifying parameters.

## Precision and Numerical Stability

- **Storage modes:** `"float32"` keeps state in the parameter's wide compute dtype (`float32` for `fp16`/`bf16`/`fp32`, `float64` for `fp64`). `"bfloat16"` uses stateless uniform-dither stochastic rounding. `"bfloat16+8"` stores 15 fraction bits across a `bfloat16` tensor plus a companion `<key>.ecc` `int8` tensor (`Stored`), reconstructed arithmetically inside `promote()`. Arithmetic reconstruction is still required on `PyTorch 2.16+cu135` because Inductor misclassifies bitcast `int32 -> float32` as `*i32` in `tl.dot`. `Modal.train()`/`eval()` swaps both `z` and `z.ecc`.
- **Wide keys (`_WIDE_KEYS`):** Gram covariances (`left`, `right`), eigenbases (`qleft`, `qright`), Shampoo spectral state (`leftvec`, `rightvec`, `leftval`, `rightval`), and LATHER basis factors (`b0..b5`) stay in wide compute dtype to preserve symmetry and orthogonality.
- **Extreme scales and degeneracy:** Diagonal second moments track `"rms"` via `torch.hypot`. `leaf_norm`, `leaf_col_norm`, `orthograd`, `oblique`, `newton_schulz`, `basis`, `max_eigenvalue`, `max_singular_value`, `aurora`, `inverse_root`, `lra_update`, and `kron_scale` avoid squaring overflow and underflow (e.g., `kron_scale` uses `u = ag / top in [0, 1]` with DTensor `Partial("max")`/`Partial("sum")` on `Shard` dims; `lra_init` creates hash seeds on `g.device`). `refine()` lifts rank-deficient Grams by `max(floor, noise) * max(|quotient|)` before QR with R-diagonal sign canonicalization. `torch.where` guards operands, not just outputs.
- **`LATHER` corrections:** Uses `leaf.clock - 1` on the inner debias clock (matching `SOAP`/`SUDSAdamW`), projects momentum back into `kron_update`, applies pre-QR Rayleigh sorting and null-space lifting in `refine()`, and transports `rms` with max-scaled squared overlap.
- **Removed PyTorch 2.14 workaround:** The square-only `.T.contiguous()` workaround in `_gram_left`, `_gram_right`, and `_gram_self` was verified unnecessary on `PyTorch 2.16.0+cu135` and removed.

## Backward Statistics (`heavyball/stats.py`)

`attach(model, producers, *, scaler=None, sample_weight=None)` replaces hardcoded optimizer hooks with a typed `StatProducer` protocol and backward-scoped `_Backward` captures stored in a `WeakValueDictionary` keyed by autograd graph task ID. Nested recomputations (including multi-level nested reentrant checkpointing) join the active live capture, and failed backwards never execute the completion callback so nothing is published. Completion uses public `torch.autograd.graph.queue_callback`. When `scaler` (`torch.amp.GradScaler`) is enabled, output gradients are unscaled in wide dtype before squaring/Gram construction/damping, and non-finite Grams guard `torch.linalg.solve` so AMP overflow skips cleanly.

- **`TrueGrad`:** Supports `granularity="example" | "token"`, `loss_reduction="mean" | "sum"`, and `distributed="global" | "local"`. Global `mean` uses `(n_r / N)^2` with `_reduce_sum` so unequal microbatches match the single-process global batch exactly; global `sum` uses `_reduce_sum`; `local` uses `_reduce_avg`.
- **`SNAT`:** Supports `damping`, `granularity="example" | "token"`, `max_samples` (fails loudly before `(BT)^2` OOM), `loss_reduction`, and `distributed="global" | "local"`. Under `distributed="global"`, `_finalize_global` validates identical per-use sample counts across all ranks, gathers compact per-sample factors via `sharding.exchange_tensors` (executing unconditionally for every dtype in `all_dtypes` to stay deadlock-free), forms the exact cross-rank Gram on each layer's cost-balanced owner rank, solves once per layer, and scatters directions back via `sharding.Exchange`.
- **`observe(model, truegrad=True, snat=None, ...)`:** Thin convenience wrapper delegating to `attach(...)`.

## Known Limitations

- **CUDA GPU-only:** Requires NVIDIA CUDA GPUs with `PyTorch >= 2.16.0` (`cu135`). CPU, AMD, and TPU are unsupported.
- **Mesh placements:** FSDP2 `Shard(0)` and HSDP `Replicate()` + `Shard(0)` (plus replicated DTensors) spanning the world are supported; tensor-parallel placements (`Shard(d > 0)` or multi-shard meshes) raise `ValueError`.
- **Autograd task ID getter:** `heavyball/stats.py` reads `torch._C._current_graph_task_id()` because `PyTorch 2.16` has no public getter for the active autograd graph task ID. Completion callbacks use the public `torch.autograd.graph.queue_callback`.
- **Arithmetic `bfloat16+8` unpack:** `promote(Stored)` still uses arithmetic reconstruction because `PyTorch 2.16+cu135` Inductor misclassifies bitcast `int32 -> float32` as `*i32` inside `tl.dot`.
- **Token-granularity & microbatch accumulation semantics:** `TrueGrad(granularity="token")` keeps the `* d.shape[0]` scaling for parity with `truegrad/functional.py:181`; `SNAT` adds directions across multiple microbatch backwards inside `_finish`.
- **Retained gradient references:** `_last_step.args` retains references to the previous step's `local(g)` tensors until the next `step()` or `zero_grad(set_to_none=True)` for minimal hot-path overhead.
- **Whole-leaf TrueGrad:** Combining `second_moment="truegrad"` with a whole-leaf matrix chain raises `ValueError`.
- **Cold compile & peak VRAM tradeoffs:** Compiling an unrolled multi-layer step as one `max-autotune-no-cudagraphs` graph increases peak VRAM (`+36–47%` on `MuonAdamW`/`SOAP`/`PSGDKron` at `4×512 bfloat16`) and total cold compile time (`s1+s2`: `MuonAdamW` `+72%`, `SOAP` `+41%`, `PSGDKron` `+13%`) relative to `origin/main` while improving steady-state step latency across every tested optimizer (`1.04×–3.84×`; `4.05×` on 135-leaf `AdamW`). Reuse a persistent `TORCHINDUCTOR_CACHE_DIR` across runs.
- **Rank-deficient `SOAP` in `float32`:** Under `float32`, `eigh` eigenvectors inside a degenerate null space can rotate under `~1e-7` FSDP `reduce_scatter` rounding differences; e.g., `reshard_SOAP` (`e=(3,4,2)` merged to `(3,8)`, 5-D null space) failed once at `2.508e-6` before passing on re-run (`1/1` save, `4/4` load). Use `float64` when exact cross-world-size trajectory matching is required on rank-deficient tensors.
- **Observation convolution scope:** `Conv1d`/`Conv2d` observation supports `groups=1` and integer padding; call `attach` / `observe` after `fully_shard`.

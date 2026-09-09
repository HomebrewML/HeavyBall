# HeavyBall 4 implementation status

The target is a complete HeavyBall 4 release. Production gradient-row machinery
is excluded from the implementation. This ledger records current evidence and
required work against `HeavyBall-4-design.md`; it does not reduce release scope.
The source baseline is
`083c67fa3e3b19caad5341f85796af710ae5d410` plus the existing local changes.
The local pass uses Python 3.13.11 / Torch 2.13.0+cu126 on CPU. A supplied four-GPU
RTX 4080 SUPER runner provides Python 3.12.13 / Torch 2.13.0+cu130 / Triton 3.7.1.
Historical GPU results below refer to earlier source states and require rerunning
after these changes; successful CUDA allocation alone does not qualify the new core.

## Current public path

`Optimizer`, `AdamW`, `SGD`, `LaProp`, `TrueGrad`, `SNAT`, `SOAP`, `HeavySOAP`,
`SFAdamW`, and `SAM` use the HB4 core.

```python
import heavyball as hb

opt = hb.AdamW(model, lr=1e-3)
opt.zero_grad(set_to_none=True)
loss = criterion(model(x), y)
loss.backward()
opt.step()
```

Parameters and their gradients retain model-owned storage. Missing gradients
skip local histories, decay, and update clocks. Allocated zero gradients advance
the recurrence. The numerical phase includes initialization, precision decoding,
observation contractions, transform arithmetic, acceptance masks, and stores.
There is no eager optimizer fallback or per-transform compilation.

Missing-gradient parameters retain their mutation versions. Their masked recipes
read the actual parameter value through a separate read binding inside the compiled phase.

Changes to native storage relationships involving mutated tensor leaves trigger
recapture. Sharing among read-only leaves does not require recapture. CUDA checks
cover adding and breaking aliases between parameters, histories, initialization
flags, and update counters, while ordinary fresh gradients retain one graph.
The current guard also tracks storage-relative offsets and synthetic-base layouts
for mutable groups and absolute storage reads. Physically overlapping distinct
storage objects reject explicitly. Targeted CPU public-path checks pass; combined
GPU qualification and guard overhead remain open.

```python
@hb.transform(state={"m": hb.Vector()})
def my_momentum(direction, state, *, beta=0.9):
    m = beta * state["m"] + (1 - beta) * direction
    return m, {"m": m}

opt = hb.Optimizer(
    model.parameters(),
    hb.chain(my_momentum(), hb.clip_norm(maximum=1.0)),
    lr=0.01,
)
```

State belongs to the occurrence path, such as `recipe/0/m`, and logical parameter,
not the function object. Numerical configuration is passed as tensor cells.
Built-in constructors validate ordinary scalar coefficients once. Low-level
tensor functions and device-tensor schedules require valid coefficients from
the caller; routine beta, epsilon, rate and period assertions are absent from
the numerical recurrence. AMP acceptance and solver status remain runtime work.
`chain`, `weighted_sum`, and parameter-local `graft` have distinct semantics.
`momentum` is an EMA; `sgd` is the unnormalized heavy-ball recurrence.

`clip_norm` reduces the selected collection. Ordinary tensor recurrences map over
its members, so `hb.chain(hb.clip_norm(), hb.adamw())` performs joint clipping
followed by independent Adam recurrences. A parameter-local subtree retains its
domain, including nonlinear operations such as `graft`. Use
`hb.map_parameters(hb.clip_norm())` to request separate clipping per parameter.
`@hb.transform(collection=True)` defines a function over the named tensor
dictionary with shared history. Mapping and names are resolved during binding.

`hb.route` binds nonoverlapping name patterns. `hb.group(recipe, name="joint")`
runs over a dictionary of declared logical parameters with one shared history;
group clipping therefore normalizes their joint direction. Missing members retain
their masks, and the group event is any-active. `hb.map_parameters(inner)` gives
members independent initialization, history and update clocks in an explicit group.
Terminal learning rates and decay can differ between parameter groups. Shared
mathematical operations require matching configuration, checked on the host when
ordinary scalar configuration changes; device schedules are a caller contract.
Mapped operations use
each member's configuration. New membership requires an explicit new plan.

Numerical coefficients with unchanged tensor metadata can change between steps.
Structural configuration edits, including template shapes or recipe replacement,
require `opt.rebind()` at a completed observation/evaluation window. Rebinding
preserves compatible history and unchanged storage, migrating only fields whose
physical placement changes. It rejects changed parameter/domain membership,
mesh/owners, state meaning, encoding or incompatible static algorithm settings.
Static metadata supports tensors, dataclasses, containers and immutable values;
opaque mutable objects are rejected. Binding callbacks must be pure, and hidden
closure/global changes are the extension author's responsibility.
On a model mesh, structural edits must be synchronized and `rebind()` called by
every rank. Preflight compares candidate metadata before history transfers.
Local guards do not make a unilateral rank edit during `step()` collective-safe;
device/collective failures are not a recoverable distributed transaction.

Transform outputs retain their explicit arithmetic dtype through composition.
History encoding and model-dtype conversion happen at persistence. Conditional
frame bodies require matching input/result metadata and reject implicit dtype
changes; widen before entering a frame when its inner arithmetic needs widening.

Public `Proposal` supports readiness, retained observation/transport effects and
explicit iterates. Iterates bypass learning-rate/decay arithmetic, including at
zero learning rate; direction-only branches reject them. `@hb.transform` can also
declare a `transition(parameter, state, *, training, **config)` callback. `train()`
and `eval()` run these callbacks through the same compiler and committer without
reading gradients or advancing update clocks. SFAdamW uses this path to expose its
training mixture or averaged iterate. Mode changes require a completed observation
window; stepping in evaluation mode rejects. Checkpoints retain the selected mode.
Active no-op attempts, including mode changes before initialization, may still
increment PyTorch parameter mutation versions; this remains a qualification gap.
Ordinary proposal kinds and mode-transition kinds are Python metadata. Conditional
map/frame bodies still carry a tensor kind across the compiler's conditional boundary.

Adam and TrueGrad retain RMS second moments and separately accumulated first-
and second-moment initialization masses. Their epsilon is outside the square root.
FP16/BF16 parameters use FP32 vector histories by default; FP64 is retained.
Explicit narrow history declarations are decoded before arithmetic and encoded
at persistence, with rejection if either logical or encoded values are nonfinite.
History preparation uses the consuming operation's incoming dtype, promoted with
the declaration's dtype. A mapped member uses its own incoming dtype; frame
fitting uses the original gradient, while inner history uses the frame input.
Conditional map/frame bodies require stable history dtypes across both branches.
Declare `dtype=torch.float64` on encoded history if an operation inside that
conditional widens to FP64. Opaque runtime recipe wrappers prepare their declared
history at entry; adapters that return the bound inner recipe preserve its own
operation boundaries. Cold callable initializers run at first consumption, so
their RNG draws interleave with callbacks in operation order; warm calls do not
repeat them. See the [qualification record](qualification.md) for tested paths.
`hb.Vector(encoding=hb.corrected(dtype=torch.bfloat16))` stores a narrow history
with a compute-precision residual. CPU checks retain 1,000 sub-ULP history updates
and resume. Public `Codec` supplies deterministic pure encode/decode actions and
declared auxiliary storage; encoding runs only for accepted domain events.
Auxiliary declarations describe zero-initialized physical storage; the encoder
must produce every field. General codecs default to whole-domain execution;
`shard_local=True` explicitly promises that encoding and decoding commute with
slicing. `Optimizer(..., parameter_encoding=hb.corrected())` reconstructs the
parameter for update arithmetic and atomically persists its visible value and
residual. Detectable external version/storage changes and changed visible values
invalidate old residuals, including across skipped updates and checkpoints.
This is a floating residual representation; compact integer corrections and
resumable stochastic rounding remain open. `explain()` reports allocated binding
scratch separately from history bytes; the peak-memory planner remains unqualified.

A correction codec preserves the value it receives; it cannot recover an update
already rounded away. A final transform declared with `output_dtype=torch.float64`
selects FP64 terminal arithmetic while leaving preceding moments at their declared
precision. With corrected parameter storage, the terminal reconstructs the primary
and residual directly in that dtype. No persistent FP64 master parameter is added.
Explicit iterates remain authoritative absolute replacements. The compiled CPU
`parameter_arithmetic` matrix retains all 1,000 updates of `2**-25` from FP32 one,
including a checkpoint with a nonzero residual. This choice still has FP64 arithmetic
and residual-storage limits; its GPU cost remains to be measured.

## Observations

```python
opt = hb.TrueGrad(model, contributions=hb.Examples(), lr=1e-3)
# Or: hb.SNAT(model, damping=hb.Relative(1e-3), lr=1e-3)
```

The structured path currently supports Linear weights/biases and dense Embedding
weights without frequency scaling. `Examples()` declares an objective partition
of independent examples on the leading batch axis. It does not infer the meaning
of an arbitrary scalar loss. Training BatchNorm and unsupported parameterized
modules require an explicit exact producer; the native general loss-vector
evaluator and convolution producers are still to be implemented.

Adjoints contain the actual differentiated loss weights. All sequence sites,
repeated embedding indices, and tied uses of one example are merged before
squaring or solving. Separate forward/backward microbatches accumulate distinct
examples by default. When pieces share identities across model forwards, declare
them explicitly:

```python
with opt.examples(example_ids):
    loss = (model(x) + model(augmented_x)).sum()
loss.backward()
opt.step()
```

Multiple model forwards contributing to one backward are rejected if their
example identities are ambiguous. Native observation consistency checks are
disabled by default: backward already computed the ordinary gradient.
`validate_observations=True` enables an aggregate comparison with an allowance
for gradient-storage rounding. That diagnostic cannot establish the contribution
partition or recover contributions after an arbitrary nonlinear gradient edit.
Reentrant and non-reentrant checkpoint replay now retain the original example
provenance, including nested replay. Independent CPU backward/native-operator
checks cover tied uses and explicit identities. Compiled-model, CUDA and AMP
checkpoint combinations still require qualification.

`Contributions` is an operator contract: producers implement the contractions
and scaling, masking, or frame changes their recipe needs. There is no gradient-row
fallback. `DenseContributions` reduces explicitly supplied weighted atoms directly;
its identity composition merges those supplied rows into a dense result. Dense
reductions use FP32 for FP16/BF16/FP32 input and FP64 for FP64 input. Native Linear/Embedding factors retain sites
and tied identities; unsupported compositions raise `NotImplementedError`.
Current TrueGrad statistics are computed in the requested coordinates;
transported diagonal history cannot replace them.

Native inputs are detached at consumption, with lazy-negative views resolved for
the installed compiler. Ordinary tensor storage is retained. Custom producers own
their input normalization. Mutable aliases with different dtypes remain unsupported
by AOT; there is no copied-parameter execution fallback.

Raw indexed embedding factors are internal to native model capture, not an
external producer API. The native rule requires standard `nn.Embedding`
semantics: its forward owns index validity, and observation binding rejects
subsequent input mutation by checking the retained tensor version. Optimizer
contractions do not rescan these indices or add device assertions. External
producers use the `Contributions` contract or `DenseContributions` instead.

SNAT uses the uncentered per-parameter sample Gram. `Relative(rho)` sets damping
to `rho * trace(K) / valid_examples`; `Absolute(value)` has squared-gradient units.
The implementation scales the operator, solves without forming an inverse, and
excludes padding from the trace average. The default `solver="direct"` forms the
sample Gram and uses Cholesky. `solver="cg"` applies the same operator through
`matvec` and `rmatvec`, with a bounded captured loop and no sample Gram allocation.
`max_iterations` defaults to 128. Both paths qualify a freshly computed residual
against `atol + rtol * norm(rhs)` in the normalized system. Default `atol` is zero;
default `rtol` is 1e-5 in FP32 and 1e-10 in FP64. CG restarts from a fresh residual
within the same budget when its recursive estimate is too optimistic.
`hb.SNAT(..., dtype=torch.float64)` selects the
arithmetic precision before forming the Gram; `torch.float32` is also supported.
Custom contribution providers must implement `in_precision(dtype)` when changing
their native precision. A failed solve rejects the whole update, including a
composition that subsequently produces a finite direction. `last_step_accepted`
and `last_numerical_failure` are device scalar outcomes; inspecting them as Python
booleans synchronizes. Solver failure does not count as AMP input overflow.
Memory-budget admission, automatic solver selection, and global distributed
samples remain open. Matrix-free execution retains parameter-sized vectors and
the native action workspace; it is not a constant-memory solve.
The pinned Inductor build lowers tensor loops and conditionals through host
control flow, including scalar reads of CUDA predicates. The captured body stays
bounded, but device-resident control flow and its performance gate remain open.

Relative solves normalize both mean sample energy and damping while retaining a
unit right-hand side. Final reconstruction keeps scale exponents separate so a
representable direction survives extreme damping and subnormal observations.
Native SNAT normalization uses individual factor terms. When the resulting Gram
has zero energy, a coordinate check distinguishes zero atoms from a lost residual.
One-site, one-use linear statistics select `(D.square().T @ X.square()).sqrt()`
within its safe arithmetic range; indexed embeddings scatter-add squared
adjoints. Their Grams use `(D @ D.T) * (X @ X.T)` or index equality, and their
weighted lifts use the corresponding matrix product or index-add. A single
native source with distinct example identities binds directly, without a Python
object for each example. Multi-site and shared-use actions complete each example
before forming Gram products, using bounded parameter-coordinate tiles. Shared
atom accumulation retains product residuals and applies scale exponents before
materialization. General RSS and maximum statistics reconstruct coordinates in
registers. Frame rotations use
matrix multiplication in the contribution's compute dtype. There is no wider
replay path. Cancellation, exponent-range boundaries, and weak damping require
qualification in `benchmarks/matrix.py`; full-range accuracy is not established.

## Moving frames and SOAP

```python
opt = hb.SOAP(model, refresh=hb.Every(10), shampoo_beta=0.95)

# Choose the inner recipe independently of the frame lifecycle.
opt = hb.Optimizer(
    model,
    hb.in_frame(
        hb.soap_frame(refresh=hb.Every(10)),
        inner=hb.truegrad(),
        transport=hb.DiagonalTransport(),
    ),
    lr=0.003,
)
```

Public `Frame` supplies fitting, project/lift, history transport and observation
coordinate actions. Its order can apply before or after fitting; the same wrapper
retains transported fallback history until downstream readiness is known.
[The public extension example](../examples/extensions.py) uses a non-SOAP frame
that changes orientation and transports history. CPU checks cover both lifecycle
orders, downstream unready transforms, observations and checkpoint continuation.

Named SOAP follows upstream `a1e5535`: seed once, apply in the old frame, then fit
and refresh. Its first moment follows basis overlaps and its RMS history follows
the old-basis Rayleigh permutation before QR. HeavySOAP follows HB3.2.0 `24fce436`:
QR before new-basis sorting, squared-overlap diagonal transport, and its distinct
Gram and decay recurrence. Both seed without applying decay, including vectors.
See [algorithm definitions](algorithm-definitions.md) for formulas, defaults,
refresh clocks and intentional deviations.

Automatic axes are capped at 2048; logical dimension merging remains open. Gram
history uses a common root scale and normalized matrices. Current observations
are projected before contraction and cannot be replaced by diagonal transport.
Fit/refresh work remains conditional. A build-specific scalar CPU code-generation
workaround covers FP64 `frexp`; its performance is unqualified. Combined GPU/AMP,
distributed frame ownership, refresh budgets, degeneracy and full-range accuracy
remain release gates. Persistent mode iterates inside frames currently reject
until their coordinate policy is defined.

## Loss evaluations, SAM, and derivatives

```python
opt = hb.SAM(model, base=hb.adamw(), rho=0.05, lr=1e-3)
loss = opt.step(loss=lambda: criterion(model(x), y))

# AMP uses the same loss-only entry point.
loss = opt.step(loss=lambda: criterion(model(x), y), scaler=scaler)
scaler.update()
```

The zero-argument `loss=` function returns a scalar without calling backward.
The evaluator owns backward and the program owns the passes. SAM and adaptive
SAM use the shared numerical commit, retain the exact base parameter value,
and reject the whole update if any pass overflows. Trial failures restore the
saved point. Missing parameters do not acquire local updates or decay.
Repeated perturbations accumulate, while commit and rollback retain the original
base point. A paired transaction has one base evaluation.

Paired evaluations replay RNG state and preserve registered buffers from one
base evaluation. Buffer rebinding, initialization from `None`, and same-dtype
storage aliases are supported. Snapshots preserve full underlying buffer storage;
their peak-memory cost is not yet qualified. Mixed-dtype aliases and changes to
the module tree are rejected. Unregistered external side effects are not a
transactional model-buffer interface.

```python
@hb.program
def curvature_step(context):
    loss = context.evaluate("base")
    context.hvp()  # Base H*g; an explicit tuple supplies a fixed direction.
    context.commit()
    return loss

opt = hb.Optimizer(model, hb.sgd(beta=0.0), program=curvature_step())
opt.step(loss=lambda: criterion(model(x), y))
curvature = opt.last_hvp
```

The derivative boundary captures the actual loss and original parameter
dependencies, stages second-reverse differentiation, and removes the request
marker before Inductor. It does not differentiate a compiled backward or swap
model parameters for `functional_call`. Fresh loss/data bindings and ordinary
user-compiled models are covered. Probes preserve `.grad`, do not become TrueGrad
examples, and use the saved base gradient and point after a trial. Frozen
coordinates are constants with zero output. Loss-local `no_grad` boundaries are
preserved. FP16 directions are unscaled in FP32 or wider arithmetic.

For a smooth scalar objective this computes the Hessian-vector product. The
supported contract is ordinary second-reverse autograd semantics, not arbitrary
custom gradient rules. Custom `autograd.Function`/higher-order loss operators,
parameter writes, captured nonleaf dependencies, and external aliases of
parameter/base-point/buffer storage are rejected rather than silently
differentiated incorrectly. Recompute parameter-dependent intermediates inside
`loss=`. Compile-time and runtime metadata checks protect cached bindings.

Stochastic HVPs require `random_policy="native"` for a homogeneous eager Torch
RNG loss, or `random_policy="inductor"` for its default compiled RNG lowering.
These are explicit whole-loss contracts; wrapper metadata cannot establish them.
Unknown stochastic policies are rejected. Automatic mixed-policy replay remains
unimplemented. Parameter mutation during a base loss is not undone as an
optimizer update; the derivative rejects repeating it. `commit()` closes further
evaluations, perturbations, and probes.

Finite-difference/extragradient programs, general exact loss-vector VJPs,
distributed derivative execution, and derivative-consuming optimizer recipes
remain incomplete.

## Native distributed execution

Construct the optimizer after the user's FSDP2/HSDP configuration. Model parameters
and completed gradients must be CUDA DTensors on one participating DeviceMesh,
with matching `Shard`/`Replicate` placements. Mixed local/distributed parameters,
different meshes, and `Partial` placements are rejected. The adapter consumes the
completed gradient without averaging it again; FSDP's gradient division remains
part of the user's training configuration.

Pointwise AdamW, SGD, LaProp, momentum, and RMS recurrences keep parameter-shaped
histories on model shards. Scalar histories are replicated. Compatible chains and
weighted sums retain this execution; grafting and matrix-coupled recipes use full
logical computation rather than changing the recurrence to shardwise statistics.
Without execution sharding, coupled histories and work are replicated. Opt into
owner execution with `execution=hb.Shard(execution_mesh)` on `hb.Optimizer` or a
named native optimizer. The initial adapter requires an explicit one-dimensional
CUDA DeviceMesh contained in the model mesh and covering every coupled parameter.
For HSDP this can be a shard submesh or an explicitly flattened participating mesh.
Nonredundancy is relative to that chosen group, not the process world.

Each coupled parameter has one owner retaining its full logical histories and
performing its matrix phase. Nonowners allocate no histories for that parameter;
coordinatewise histories still use model shards. Compiled exchanges assemble the
required inputs only on owners and return update pieces to existing model storage.
Activity does not reassign owners, and adding parameter groups preserves existing
assignments. A global greedy assignment uses analytical persistent-byte, recurring
work, refresh-work, and workspace proxies. These are not measured hardware costs
or a qualified peak-memory budget. The initial implementation issues one exchange
pair per coupled parameter; packing and communication performance remain gates.

External transforms opt into shard-local execution with `@hb.transform(...,
shard_local=True)`. This is a mathematical contract: initialization and updates
must commute with slicing, and scalar history/readiness must agree even on empty
shards. Parameter-wide reductions and index-dependent initialization generally
do not satisfy it. An unmarked transform takes the correct full-logical path.

The ordinary step is one compiled numerical phase, including collective waits,
acceptance votes, matrix gathers when needed, and stores to existing model shards.
Uneven and empty shards participate. Presence must agree across every model-mesh
rank; inconsistent presence rejects the transaction and raises a fatal device
assertion, not a recoverable AMP skip. Input overflow on any rank rejects all
parameter and history updates. The adapter reports this mesh-wide result back to
GradScaler so replicas do not diverge in scale after an overflow, including after
explicit `scaler.unscale_(opt)`.

Distributed observation-consuming recipes, `loss=` evaluation programs, SAM,
and exact HVP remain rejected. This is an implementation gap, not a general
statement about PyTorch support. Two attempted DTensor derivative constructions
failed on the tested build; neither proves that all constructions must fail.

SOAP has a separate numerical limitation shared by local and distributed paths:
small gradient perturbations can rotate a poorly conditioned or degenerate seeded
basis. Projected adaptive normalization can amplify those changes into physical
updates. Matched-gradient tests distinguish lowering equivalence from this
recurrence sensitivity; arbitrary nullspace basis differences cannot simply be
dismissed as harmless state differences.

## Compilation and AMP

Each bound local plan uses `torch.compile(fullgraph=True, dynamic=False)` with
`max-autotune-no-cudagraphs` and `heavyball_backend`. The backend forwards the
mode settings and preserves precision-boundary casts locally. It does not change
global matmul precision or Inductor configuration.

Local optimizer phases enable Inductor's horizontal kernel grouping, with
separate block sizes so scalar assertions do not run on neighboring tensor
padding. The local core, geometry, state-dtype, and evaluation-program suites
passed 41 CUDA tests with these settings. This reduces launches in the measured
AdamW graph, but does not bound graph growth or guarantee lower startup time.

The installed PyTorch 2.13 CPU backend eliminated direct floating scalar stores
in a standalone reproduction. Terminal scalar stores therefore use a one-element
aliasing view. This is tested through the public optimizer path. Each bound plan
has its own code object so independent optimizers do not consume a shared
method's Dynamo specialization limit. These paths are exercised by CUDA tests.
The tested CUDA build also needs a narrowly version-gated workaround for an
Inductor generated-template cache key that omits input alias relationships.
The workaround disables that template cache, not fusion, autotuning, or fullgraph.

AOT and FX cache keys include allocation-independent tensor/storage relationships,
view offsets, storage extents, and base layouts. Tests cover the observed cache
collisions between fresh plans with different alias or view layouts, and confirm
cache reuse for equivalent layouts. This namespace also covers deferred backward
compilation. A native AOT mutation-analysis prepass identifies written leaves,
including wrapper inners and retained module tensors. Runtime guards check their
storage relationships with all captured tensors, while allowing unrelated
read-only tensors to share storage. This adds capture time and a host-side check;
ordinary fresh gradients are not specialized on allocation addresses, storage
capacity, or offsets. Storage-dependent view layouts still need invalidation.

The AMP adapter currently uses PyTorch's scaler-aware optimizer handshake, which
the installed build warns is deprecated. This preserves the original observation
scale after an explicit `scaler.unscale_(opt)`. Tests cover CUDA BF16 autocast,
`scaler.step(opt)`, explicit unscale, and rejected-window observation disposal.
The handshake must be version-qualified before release.

## Checkpoints and diagnostics

Checkpoints contain version, recipe, logical parameter identities, occurrence
paths, state kinds/shapes/dtypes, and each parameter's local update count and
initialization flag. Save/restore requires a closed
observation window. Current restore requires the same logical ordering and schema
and preserves history dtype independently of model dtype. Named identity
remapping, distributed streaming/resharding, correction storage, alternate
iterates, and RNG continuation are not yet implemented.

Distributed state checkpoints retain DTensor placement for shard-local fields.
Loading accepts same-mesh DTensors, redistributing them to the current state
placement, or full ordinary tensors. Foreign-mesh DTensors are rejected before
gathering, including scalar and coupled-state fields; relocate the checkpoint to
the target mesh first. Full-tensor loading is a compatibility path, not a streaming
or peak-memory-qualified distributed checkpoint implementation.

Every model-mesh rank must participate in `load_state_dict`, including ranks with
no owned histories. Before any state transfer or store, ranks agree on metadata
validity and collective transfer layouts across every model-mesh dimension.
Rank-local malformed input, foreign meshes, and differing redistribution layouts
are rejected collectively. This preflight does not promise fault tolerance for
allocation, communication, or device failures during the subsequent transfer.

Owner checkpoints currently require the same explicit participating ranks and
owner assignment. Owner-local histories are ordinary full tensors on their owners;
DTensor values for those fields are rejected before a collective can start on only
the owner. Moving owner histories or changing the owner mesh remains unsupported.

`opt.explain()` reports the recipe, identities, local and logical state bytes,
per-field placement, per-parameter execution, and compilation contract. Peak
memory and communication costs are explicitly unqualified.

## Verification and remaining release gates

Run the independent references, algebraic counterexamples, compiled primitives,
and public training-path tests with:

```bash
python -m unittest discover -s tests -p 'test_hb4_*.py' -v
```

HeavyBall execution checks run on CUDA, using four RTX 4080 SUPER devices,
Python 3.12.13, PyTorch `2.13.0+cu130` (revision
`cf30153c4c131c8164ee7798e5022d810682e2cb`), and Triton 3.7.1. NumPy FP64 code is
an independent mathematical oracle, not a CPU HeavyBall implementation or
performance target. No end-to-end throughput, peak-memory, or convergence claim
has been qualified. Independent adversarial reviews and GPU counterexamples
have driven the regression checks; they are not the requested final cold review
of a complete implementation.

The four-rank native adapter checks exercise the public FSDP2/HSDP training path,
global-gradient equivalence, whole-matrix SOAP, shard-local history placement,
empty/uneven shards, model-owned storage, rollback, checkpoint loading, and graph
count. Separate AMP checks cover scale agreement and recovery after overflow.
Run these on four CUDA devices:

```bash
torchrun --standalone --nproc-per-node=4 tests/check_hb4_distributed.py
HB4_MESH=fsdp torchrun --standalone --nproc-per-node=4 tests/check_hb4_distributed.py
torchrun --standalone --nproc-per-node=4 tests/check_hb4_distributed_amp.py
torchrun --standalone --nproc-per-node=4 tests/check_hb4_owners.py
HB4_MESH=hsdp torchrun --standalone --nproc-per-node=4 tests/check_hb4_owners.py
HB4_MESH=subgroup torchrun --standalone --nproc-per-node=4 tests/check_hb4_owners.py
```

Owner checks cover matched-gradient recurrence equivalence, owner-only state,
empty-shard owners, ranks without coupled work, rejection, fixed-owner checkpoint
continuation, and stable assignment when adding parameters. These checks do not
qualify every DeviceMesh mapping, tensor-parallel integration, owner movement,
performance, or distributed observation/evaluation combination.

| Design area | Current evidence | Work required before completion |
| --- | --- | --- |
| Executable contracts, sections 6/9-12/17 | Independent NumPy FP64 oracles, SNAT primal/dual/SVD comparisons, finite-polynomial versus polar targets, contribution and clock counterexamples | Complete references/defaults for every remaining method, correction encodings, programs, distribution, and combined lifecycles |
| Public contracts, sections 3-4 | Native named/composed methods, custom transforms/programs, declared state, routes and collection mapping, public moving frames, generated adaptive/orthogonal signatures | Logical views, general schedules, intentional sharing, remaining generated signatures/stubs and combined qualification |
| FX semantics and compiler, sections 1/5/8 | Full local numerical phase, pre-Inductor derivative staging, actual lowered-graph count, local precision settings | General semantic FX metadata, qualified rewrites/FMA instruction tests, matrix lowerings, full effect/domain validation |
| State and commits, section 6 | Missing/zero distinction, variable EMA mass, whole-window rejection, encoded overflow checks, frame fitting/refresh clocks, seed-only history retention | Averaging clocks, distributed skip agreement, alternate iterates, persistent RNG transactions |
| Storage and scale, sections 7/15 | Model-owned tensors, fresh gradients, noncontiguous parameters, preserved state on new groups, native local kernel grouping, storage-aware compiler cache keys and mutation-aware runtime alias guards | Storage-relative view/base-layout invalidation, bounded graph growth and observation/refresh variants, lifetime planner, measured memory budgets, direct distributed placement |
| Precision, sections 9/17 | RMS/hypot, finite-extreme clipping, FP64 retention, declared narrow histories | Correction bytes, stochastic stream continuation, boundary-complete codec checks, accuracy/time/memory qualification |
| Observations, section 10 | Linear/Embedding, shared uses, example identities, accumulation, autocast/scaling, current-row frame transforms | Native operator rules for convolution and custom modules, compiled producer backward, checkpoint recomputation, masks/capacity, distributed weighting |
| SNAT, section 11 | Uncentered relative/absolute direct solves, padding/zero behavior, implicit structured factors | Factor-Gram performance, global uneven sample populations, distributed operator implementation |
| Geometry and breadth, sections 12/16 | Distinct SOAP/HeavySOAP compositions, group PSGDLRA with compiled FP32/FP64 dense references, eight adaptive recipes with compiled FP64 references, six orthogonal recipes under qualification | Shampoo/KL/remaining PSGD/LATHER/SUDS, runtime coefficient repairs, frame degeneracy and full-range qualification, linked iterates, remaining constraints |
| Evaluation programs, section 13 | Loss-only protocol, SAM/adaptive SAM, qualified second-reverse HVP, paired restoration, multipass AMP, terminal commit guards | Finite differences/extragradient, general derivative operators/custom backward rules, automatic mixed-RNG replay, derivative-consuming recipes |
| Distribution, section 14 | Native FSDP2/HSDP adapter, shard-local pointwise history, explicit one-dimensional owner meshes with analytical global balancing, replicated fallback, compiled collectives, mesh-wide rejection and AMP feedback | Global observations/derivatives, measured owner balance, owner movement, broader placement/lifecycle qualification |
| Persistence, section 15 | Completed-window local and same-mesh/full-tensor distributed checkpoints preserving history dtype, collective metadata preflight, same-assignment owner restore | Named remapping, distributed checkpoint streaming, supported mesh/owner changes, retained operator versions and RNG |
| Release, sections 16-18 | Targeted GPU implementation tests and independent incremental reviews | Full implementation followed by cold read/review, cross-family extension conformance, all promised lifecycles, generated-code/body growth, repeated GPU performance/memory/communication/convergence qualification and explicit support matrix |

`HeavyBall-4-design.md` remains the implementation target. The unimplemented gates
above are part of that target, not optional follow-up work or a completed release.

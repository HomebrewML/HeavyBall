# HeavyBall 4

GPU-first optimizers and composable tensor programs for PyTorch.

HB4 targets a complete release. It replaces HB3's execution machinery with native
composable implementations of its optimizer algorithms. Superseded internals and
compatibility aliases are not retained; missing algorithms are release blockers.

## Design

[HeavyBall-4-design.md](HeavyBall-4-design.md) defines the target. HB4 preserves
ordinary PyTorch backward and model-owned parameter and gradient storage, and
compiles complete optimizer numerical phases rather than isolated updates.

The implementation currently includes AdamW, SGD, LaProp, TrueGrad, SNAT, SOAP,
HeavySOAP, SFAdamW, collection PSGDLRA, RMSprop, NAdam, AdEMAMix, UnscaledAdamW,
ADOPT, SignLaProp, Scion, AdamC, transform composition, declared groups and routes, public
proposals and moving frames, and evaluation programs including SAM. The full optimizer breadth
and the shared implementation requirements must be completed and verified before
release. See [the implementation ledger](docs/heavyball4.md) for current evidence
and remaining work.

Muon, MuonAdamW, MuonLaProp, OrthoLaProp, LaPropOrtho and HyperBallAdamW are
implemented through the same recipes. Their independent review and compiled
qualification are recorded in the worklist. [The composition example](examples/composition.py)
trains mixed parameter shapes and resumes a checkpoint using only public APIs.

### Current blockers

Storage-relative view/base-layout guards and checkpoint recomputation provenance
have targeted CPU checks; their combined GPU qualification remains open.
Repeated arithmetic bodies still grow with parameter count; horizontal kernel
grouping does not satisfy the bounded-growth requirement.
Observations now require native operators; unsupported compositions fail explicitly.
Factor-Gram performance, native precision, distributed observations/evaluations and
the remaining native methods also require completion. These are required release
work, not exclusions from HB4's scope.

## Ordinary training

```python
import heavyball as hb

optimizer = hb.AdamW(model.parameters(), lr=1e-3)
optimizer.zero_grad(set_to_none=True)
loss = loss_fn(model(inputs), targets)
loss.backward()
optimizer.step()
```

## Development

The current development environment uses Python 3.12/3.13, PyTorch 2.13.0,
and Triton 3.7.1. These requirements describe the development build, not a
completed platform-support matrix. HeavyBall execution checks run on CUDA;
NumPy is used for independent reference calculations.

The current implementation pass also runs CPU contract checks in fresh processes.
Limit compiler workers on memory-constrained development machines:

```bash
OMP_NUM_THREADS=1 TORCHINDUCTOR_COMPILE_THREADS=1 python -m benchmarks.matrix --device cpu --contracts all
```

[Algorithm definitions](docs/algorithm-definitions.md) record the pinned SOAP and
HeavySOAP lifecycles, the schedule-free recurrence, and adaptive and low-rank
migration contracts. CPU checks do not qualify
CUDA, distributed execution, memory, throughput, or convergence.

```bash
pip install -e '.[dev]'
python -m unittest discover -s tests -p 'test_hb4_*.py'
```

The old LightBench/HB3 GPU CI runner has been retired; an HB4 GPU CI replacement
is still required. Generic lint and release infrastructure remain.

`benchmarks/bench_optimizer_step.py` measures warmed optimizer-step latency.
It is not a convergence test or evidence of numerical correctness.

## License

BSD-2-Clause. See [LICENSE](LICENSE).

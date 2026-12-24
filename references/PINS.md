# Pinned outside code

The gates compare HeavyBall against code that is not HeavyBall. `heavyball/tests/references.sh` fetches
each at its pin into this directory; nothing here ships in a release.

| directory | what | pin | license |
| --- | --- | --- | --- |
| `hb32` | HeavyBall 3.2.0 from this repository's tag `v3.2.0`, as the package `heavyball32` | 24fce43 | BSD 2-Clause |
| `hbmain` | HeavyBall 3.2.1 from this repository's tag `v3.2.1`, as the package `heavyball_main`; its `get_orthogonal_matrix_QR` is the oracle for basis refresh | 44b4bb4 | BSD 2-Clause |
| `truegrad` | https://github.com/clashluke/truegrad | d7c458b | BSD 2-Clause |
| `kron_torch` | https://github.com/evanatyourservice/kron_torch | 884427c | CC BY 4.0 |
| `google-automl` | https://github.com/google/automl, `lion/lion_pytorch.py` | 6a54c87 | Apache 2.0 |
| `mars` | https://github.com/AGI-Arena/MARS, `MARS/optimizers/mars.py` | 4831e28 | Apache 2.0 |
| `c-optim` | https://github.com/kyleliang919/C-Optim, `c_adamw.py` | a506ee3 | MIT |
| `pytorch_optimizer` | https://github.com/kozistr/pytorch_optimizer, its `SignSGD` | b452a0f | Apache 2.0 |
| `adamuon` | https://github.com/Chongjie-Si/AdaMuon, `adamuon.py` | 9c1ba5b | Apache 2.0 |
| `normuon` | https://github.com/zichongli5/NorMuon, `normuon.py` | c6989a8 | MIT |
| `polargrad` | https://github.com/timlautk/polargrad, `polar_grad.py` | 79f3c6f | Apache 2.0 |
| `aurora` | https://github.com/tilde-research/aurora-release, `src/aurora.py` | 12e3081 | MIT |
| `emerging-optimizers` | https://github.com/NVIDIA-NeMo/Emerging-Optimizers, its `ObliqueAdam` and `Spel` | 02b6ec8 | Apache 2.0 |
| `adopt` | https://github.com/iShohei220/adopt | 6468572 | Apache 2.0 |
| `laprop-optimizer` | https://github.com/Z-T-WANG/LaProp-Optimizer | a419916 | MIT |
| `ml-ademamix` | https://github.com/apple/ml-ademamix | c3d73c0 | Apple ML |
| `scion` | https://github.com/LIONS-EPFL/scion | f58a393 | MIT |
| `orthograd` | https://github.com/LucasPrietoAl/grokking-at-the-edge-of-numerical-stability | 720d244 | MIT |
| `schedule_free` | https://github.com/facebookresearch/schedule_free | 70785b5 | Apache 2.0 |
| `SOAP` | https://github.com/nikhilvyas/SOAP | a1e5535 | MIT |
| `Muon` | https://github.com/KellerJordan/Muon | f98f1ca | MIT |
| `splus` | https://github.com/kvfrans/splus | d96bd16 | MIT |
| `Sophia` | https://github.com/Liuhong99/Sophia | a7e1572 | MIT |
| `online-kl-shampoo-release` | https://github.com/tilde-research/online-kl-shampoo-release | efe2bec | Apache 2.0 |
| `dion` | https://github.com/microsoft/dion | e730c60 | MIT |
| `adana` | https://github.com/mlexpos/adana, `src/optim/{adana,dana_star_mk4}.py` | 3eef26f | Apache 2.0 |
| `adan` | https://github.com/sail-sg/Adan, `adan.py` | 2c65bea | Apache 2.0 |
| `apollo` | https://github.com/zhuhanqing/APOLLO, `apollo_torch/apollo.py` | 830f764 | CC BY-NC 4.0 |
| `mano` | https://github.com/xie-lab-ml/Mano-Restriking-Manifold-Optimization-for-LLM-Training, `mano.py` | b78b952 | Apache 2.0 |

`heavyball/tests/oracles.py` contains independent fp64 mathematical oracles sharing zero code with
`heavyball/`. `test_reference.py` runs HeavyBall 3.2.0 itself, `test_basis.py` runs `origin/main`'s
basis refresh, and `test_upstream.py` runs the pinned upstream implementations above.
`emerging-optimizers` needs `absl-py` in the dev environment.

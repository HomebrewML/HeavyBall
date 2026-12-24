#!/bin/bash
# Fetch pinned outside reference repositories listed in references/PINS.md.
set -euo pipefail
root=$(cd "$(dirname "$0")/../.." && pwd)
refs=$root/references
fetch() {
  [ -d "$refs/$1/.git" ] && git -C "$refs/$1" rev-parse --verify HEAD >/dev/null 2>&1 && return 0
  rm -rf "$refs/$1"
  git init -q "$refs/$1" && git -C "$refs/$1" fetch -q --depth 1 "$2" "$3" && git -C "$refs/$1" checkout -q FETCH_HEAD
}
fetch truegrad https://github.com/clashluke/truegrad d7c458b1ffafe034fbcfa373095220e489a5803b
fetch kron_torch https://github.com/evanatyourservice/kron_torch 884427c32bc45e8293e20c26c85e4ccc4f68c9d1
fetch google-automl https://github.com/google/automl.git 6a54c8741e7c3265d4547c4f35f47a0391122dc5
fetch mars https://github.com/AGI-Arena/MARS.git 4831e28eba863a4e69d7e9474ff8e73bc1b410fe
fetch c-optim https://github.com/kyleliang919/C-Optim.git a506ee36dbcff48949f1924f31435d1da1a17b72
fetch pytorch_optimizer https://github.com/kozistr/pytorch_optimizer.git b452a0fac7eaa47045bb4661e0093585c65f2fcb
fetch adamuon https://github.com/Chongjie-Si/AdaMuon.git 9c1ba5be86ebd7dd7464a0bc43b28daccf40279e
fetch normuon https://github.com/zichongli5/NorMuon.git c6989a8354730695d9f5a9faa6c55eeb24865209
fetch polargrad https://github.com/timlautk/polargrad.git 79f3c6fc67c8b17af92fd2841509d75e04525887
fetch aurora https://github.com/tilde-research/aurora-release.git 12e30810e1a2226fba77dcb7d6e23f3c4c79726b
fetch emerging-optimizers https://github.com/NVIDIA-NeMo/Emerging-Optimizers.git 02b6ec843b392475a9dd29fc68dbdb27c48bea4c
fetch adopt https://github.com/iShohei220/adopt.git 6468572b4b3688a2f056b796b071da540568520e
fetch laprop-optimizer https://github.com/Z-T-WANG/LaProp-Optimizer.git a419916505bfb5d6a55f6b7b0ae14eb401b3be12
fetch ml-ademamix https://github.com/apple/ml-ademamix.git c3d73c09f1287e5c33b95189bb0aa7de0a5a7667
fetch scion https://github.com/LIONS-EPFL/scion.git f58a393e010395a5913176be5673d8839caa6285
fetch orthograd https://github.com/LucasPrietoAl/grokking-at-the-edge-of-numerical-stability.git 720d2444df12b851d6cb417ab08cf125c822b2ae
fetch schedule_free https://github.com/facebookresearch/schedule_free.git 70785b53e778d0e872c0bbb75ff4ee54ee10c291
fetch SOAP https://github.com/nikhilvyas/SOAP.git a1e553530fde97d0e6b307d7c82ac6d38b072340
fetch Muon https://github.com/KellerJordan/Muon.git f98f1cacc0263b04290753e32be8d498c1efc806
fetch splus https://github.com/kvfrans/splus.git d96bd16bc6c937256e2a28e5bf2cbd8c4984da68
fetch Sophia https://github.com/Liuhong99/Sophia.git a7e157229b71d58cf995d32854f1be15c265b350
fetch online-kl-shampoo-release https://github.com/tilde-research/online-kl-shampoo-release.git efe2bec83fa2b4e8d858cdaa8ddc26ab2e153346
fetch dion https://github.com/microsoft/dion.git e730c6090ed3c114841a3c0c5362d8608560a704
fetch adana https://github.com/mlexpos/adana.git 3eef26fcce6ea19b330439728eae7c5955def16a
fetch adan https://github.com/sail-sg/Adan.git 2c65beaf400775753b155da4082c3819fea689b9
fetch apollo https://github.com/zhuhanqing/APOLLO.git 830f7646472497c742ffd5863e18e5156a46a5cc
fetch mano https://github.com/xie-lab-ml/Mano-Restriking-Manifold-Optimization-for-LLM-Training.git b78b95216ff33ede4d3a2a4dfb61177fb69a95c5
hb32=24fce4364c7c73ae32bdd8bbcd5d6578f23c9758
if [ ! -d "$refs/hb32/heavyball32" ]; then
  git -C "$root" cat-file -e "$hb32^{commit}" 2>/dev/null || git -C "$root" fetch -q --depth 1 origin tag v3.2.0
  mkdir -p "$refs/hb32" && git -C "$root" archive "$hb32" heavyball | tar -x -C "$refs/hb32"
  mv "$refs/hb32/heavyball" "$refs/hb32/heavyball32"
  sed -i 's/^from heavyball\.utils import/from .utils import/' "$refs/hb32/heavyball32/helpers.py"
fi
hbmain=44b4bb46483da14d81f2417c2bb39e0c9da42fb3
if [ ! -d "$refs/hbmain/heavyball_main" ]; then
  git -C "$root" cat-file -e "$hbmain^{commit}" 2>/dev/null || git -C "$root" fetch -q --depth 1 origin tag v3.2.1
  mkdir -p "$refs/hbmain" && git -C "$root" archive "$hbmain" heavyball | tar -x -C "$refs/hbmain"
  mv "$refs/hbmain/heavyball" "$refs/hbmain/heavyball_main"
  sed -i 's/^from heavyball\.utils import/from .utils import/' "$refs/hbmain/heavyball_main/helpers.py"
fi

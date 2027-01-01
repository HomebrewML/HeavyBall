#!/bin/bash
# One lane of HeavyBall 4 GPU gates:
#   bash heavyball/tests/sweep.sh contracts [names...] | contracts_fast [names...] |
#                                 single [names...] | world4 [names...] | world4_part <tokens...>
# Needs references/ from references.sh. Exits with the number of gates that failed.
set -uo pipefail
root=$(cd "$(dirname "$0")/../.." && pwd)
export PYTHONPATH="$root:$root/references/hb32:$root/references/hbmain:$root/references/truegrad:$root/references/kron_torch${PYTHONPATH:+:$PYTHONPATH}"
failed=0
lane_cache="$PWD/.inductor_cache"
rm -rf "$lane_cache"
trap 'rm -rf "$lane_cache"' EXIT
gate() {
  local name=$1; shift
  echo "=== $name"
  TORCHINDUCTOR_CACHE_DIR="$lane_cache/r0" "$@" > "gate_$name.log" 2>&1
  local ec=$?
  grep -E "^(SUMMARY|FAIL|GAPS)" "gate_$name.log" || {
    echo "NO SUMMARY (exit $ec)"
    grep -v "^W0\|UserWarning\|return func\|^  check(\|FutureWarning" "gate_$name.log" | tail -25
  }
  if [ "$ec" -ne 0 ] || ! grep -q "^SUMMARY" "gate_$name.log" || grep -qE "^SUMMARY.* (failed|skipped)=[1-9]" "gate_$name.log"; then
    failed=$((failed + 1))
  fi
}
# Give each distributed rank its own Inductor cache subdir so concurrent ranks never contend on
# shared FileLock/PyCodeCache entries while still reusing warm caches across gates in the lane.
run_torchrun() {
  local nproc=$1; shift
  torchrun --nproc_per_node="$nproc" --no-python bash -c \
    'export TORCHINDUCTOR_CACHE_DIR="$1/r${LOCAL_RANK:-0}"; shift; exec python3 "$@"' _ "$lane_cache" "$@"
}
run_reshard_pair() {
  local opt=$1 dir=$2; shift 2
  run_torchrun 4 -m heavyball.tests.test_matrix_dist --optimizer "$opt" "$@" --reshard save "$dir" &&
    run_torchrun 2 -m heavyball.tests.test_matrix_dist --optimizer "$opt" "$@" --reshard load "$dir"
}
run_world4_token() {
  local tok=$1
  case "$tok" in
    sharding) gate sharding run_torchrun 4 -m heavyball.tests.test_sharding;;
    dist:*)
      local name=${tok#dist:}
      gate "dist_$name" run_torchrun 4 -m heavyball.tests.test_matrix_dist --optimizer "$name";;
    dist_smoke:*)
      local name=${tok#dist_smoke:}
      gate "dist_smoke_$name" run_torchrun 4 -m heavyball.tests.test_matrix_dist --optimizer "$name" --smoke;;
    reshard:*)
      local name=${tok#reshard:}
      gate "reshard_$name" run_reshard_pair "$name" "reshard_$name";;
    reshard_ecc:*)
      local name=${tok#reshard_ecc:}
      gate "reshard_${name}_bf16ecc" run_reshard_pair "$name" "reshard_${name}_ecc" --storage bfloat16+8;;
    reshard_mw:*)
      local name=${tok#reshard_mw:}
      gate "reshard_${name}_mw" run_reshard_pair "$name" "reshard_${name}_mw" --storage bfloat16+8 --master-weights true;;
    stats_fsdp) gate stats_fsdp run_torchrun 4 -m heavyball.tests.test_stats_and_summary --mesh 4;;
    stats_hsdp) gate stats_hsdp run_torchrun 4 -m heavyball.tests.test_stats_and_summary --mesh 2x2;;
    observe_fsdp) gate observe_fsdp run_torchrun 4 -m heavyball.tests.test_observe --mesh 4;;
    observe_hsdp) gate observe_hsdp run_torchrun 4 -m heavyball.tests.test_observe --mesh 2x2;;
    observe_lifecycle_fsdp) gate observe_lifecycle_fsdp run_torchrun 4 -m heavyball.tests.test_observe_lifecycle_dist 4;;
    observe_lifecycle_hsdp) gate observe_lifecycle_hsdp run_torchrun 4 -m heavyball.tests.test_observe_lifecycle_dist 2x2;;
    sam_fsdp) gate sam_fsdp run_torchrun 4 -m heavyball.tests.test_sam --mesh 4;;
    sam_hsdp) gate sam_hsdp run_torchrun 4 -m heavyball.tests.test_sam --mesh 2x2;;
    elegance_p2_dist) gate elegance_p2_dist run_torchrun 4 -m heavyball.tests.test_elegance_phase2_dist;;
    elegance_p3_dist) gate elegance_p3_dist run_torchrun 4 -m heavyball.tests.test_elegance_phase3_dist;;
    realworld_dist) gate realworld_dist run_torchrun 4 -m heavyball.tests.test_realworld --mode dist;;
    production_seams_dist) gate production_seams_dist run_torchrun 4 -m heavyball.tests.test_production_seams --mode dist --only fsdp4_AdamW_mw_compile,fsdp4_MuonAdamW_mw,dcp;;
    *) echo "unknown world4 token: $tok" >&2; failed=$((failed + 1));;
  esac
}
ALL_CONTRACTS=(AdamW SGD RMSprop LaProp NAdam AdEMAMix ADOPT AdamC UnscaledAdamW LaProp_sign LaProp_pre_orthograd LaProp_post_orthograd HyperBallAdamW Scion Muon MuonH MuonAdamW MuonLaProp SOAP SOAP_kl SOAP_trms SOAP_kl_trms_pinv SOLP SOLP_trms SOAPNAdam SOAPNAdam_trms SOAPAdEMAMix SOAPAdEMAMix_trms KLShampoo KLShampoo_pinv PSGDKron PSGDPRO QSGD PSGDLRA LATHER SUDSAdamW SFAdamW MSAMLaProp Lion SignSGD MSAM AdaMuon NorMuon PolarGrad Aurora Oblique SpEL Mano Shampoo SophiaG PSGDNS4 PSGDQuad OnlineKLShampoo SPlus Dion Dion2 Dion3 ADana DanaStarMK4 Adan SinkGD APOLLO)
ALL_DIST=(PSGDLRA Muon MuonH MuonAdamW MuonLaProp Scion SOAP SOAP_kl SOAP_trms SOAP_kl_trms_pinv SOLP SOLP_trms SOAPNAdam SOAPNAdam_trms SOAPAdEMAMix SOAPAdEMAMix_trms KLShampoo KLShampoo_pinv PSGDKron PSGDPRO QSGD LATHER SUDSAdamW SFAdamW MSAMLaProp MSAM HyperBallAdamW AdaMuon NorMuon PolarGrad Aurora Oblique SpEL Mano Shampoo PSGDNS4 PSGDQuad OnlineKLShampoo SPlus Dion Dion2 Dion3 SinkGD APOLLO)
case "${1:-}" in
contracts)
  names=("${@:2}")
  [ ${#names[@]} -eq 0 ] && names=("${ALL_CONTRACTS[@]}")
  flags=()
  [ "${HB_CONTRACT_FAST:-0}" = "1" ] && flags+=(--fast)
  for name in "${names[@]}"; do
    gate "contract_$name" python3 -m heavyball.tests.contract "$name" "${flags[@]}"
  done;;
contracts_fast)
  names=("${@:2}")
  [ ${#names[@]} -eq 0 ] && names=("${ALL_CONTRACTS[@]}")
  for name in "${names[@]}"; do
    gate "contract_fast_$name" python3 -m heavyball.tests.contract "$name" --fast
  done;;
single)
  names=("${@:2}")
  [ ${#names[@]} -eq 0 ] && names=(full_step rotation batching_clocks batching_bf16 amp observe observe_lifecycle stats_and_summary precision_and_hooks closure reference basis psgd modern_sota constraints sam realworld production_seams elegance_p2 elegance_p3 upstream training_tiny training_transformer_a training_transformer_b)
  for name in "${names[@]}"; do
    case "$name" in
      full_step) gate full_step python3 -m heavyball.tests.test_full_step;;
      rotation) gate rotation python3 -m heavyball.tests.test_rotation;;
      batching) gate batching python3 -m heavyball.tests.test_batching;;
      batching_clocks) gate batching_clocks python3 -m heavyball.tests.test_batching --part clocks;;
      batching_bf16) gate batching_bf16 python3 -m heavyball.tests.test_batching --part bf16;;
      amp) gate amp python3 -m heavyball.tests.test_amp;;
      observe) gate observe python3 -m heavyball.tests.test_observe;;
      observe_lifecycle) gate observe_lifecycle python3 -m heavyball.tests.test_observe_lifecycle;;
      stats_and_summary) gate stats_and_summary python3 -m heavyball.tests.test_stats_and_summary;;
      precision_and_hooks) gate precision_and_hooks python3 -m heavyball.tests.test_precision_and_hooks;;
      closure) gate closure python3 -m heavyball.tests.test_closure;;
      reference) gate reference python3 -m heavyball.tests.test_reference;;
      basis) gate basis python3 -m heavyball.tests.test_basis;;
      psgd) gate psgd python3 -m heavyball.tests.test_psgd;;
      modern_sota) gate modern_sota python3 -m heavyball.tests.test_modern_sota;;
      constraints) gate constraints python3 -m heavyball.tests.test_constraints;;
      sam) gate sam python3 -m heavyball.tests.test_sam;;
      realworld) gate realworld python3 -m heavyball.tests.test_realworld --mode single;;
      production_seams) gate production_seams python3 -m heavyball.tests.test_production_seams --mode single;;
      elegance_p2) gate elegance_p2 python3 -m heavyball.tests.test_elegance_phase2;;
      elegance_p3) gate elegance_p3 python3 -m heavyball.tests.test_elegance_phase3;;
      upstream) gate upstream python3 -m heavyball.tests.test_upstream;;
      training) gate training python3 -m heavyball.tests.test_training;;
      training_tiny) gate training_tiny python3 -m heavyball.tests.test_training --suite tiny;;
      training_transformer) gate training_transformer python3 -m heavyball.tests.test_training --suite transformer;;
      training_transformer_a) gate training_transformer_a python3 -m heavyball.tests.test_training --suite transformer_a;;
      training_transformer_b) gate training_transformer_b python3 -m heavyball.tests.test_training --suite transformer_b;;
      *) echo "unknown single gate: $name" >&2; failed=$((failed + 1));;
    esac
  done;;
dist_smoke)
  names=("${@:2}")
  [ ${#names[@]} -eq 0 ] && names=("${ALL_DIST[@]}")
  for name in "${names[@]}"; do
    run_world4_token "dist_smoke:$name"
  done;;
world4)
  run_world4_token sharding
  names=("${@:2}")
  [ ${#names[@]} -eq 0 ] && names=("${ALL_DIST[@]}")
  for name in "${names[@]}"; do
    run_world4_token "dist:$name"
  done
  for name in MuonAdamW SOAP PSGDKron QSGD SUDSAdamW; do
    run_world4_token "reshard:$name"
  done
  for name in SOAP SFAdamW; do
    run_world4_token "reshard_ecc:$name"
    run_world4_token "reshard_mw:$name"
  done
  for tok in stats_fsdp stats_hsdp observe_fsdp observe_hsdp observe_lifecycle_fsdp observe_lifecycle_hsdp sam_fsdp sam_hsdp elegance_p2_dist elegance_p3_dist realworld_dist production_seams_dist; do
    run_world4_token "$tok"
  done;;
world4_part)
  for tok in "${@:2}"; do
    run_world4_token "$tok"
  done;;
*) echo "usage: sweep.sh contracts|contracts_fast|single|dist_smoke|world4|world4_part [args...]" >&2; exit 2;;
esac
exit $failed

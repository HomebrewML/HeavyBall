#!/bin/bash
# Run HeavyBall 4 GPU gates in two non-overlapping phases per node:
#   bash heavyball/tests/all.sh [--tier pr|release] [--shard <idx>/<total>]
# Phase 1: single-GPU gates + contracts fanned out across GPUs 0..n-1.
# Phase 2: exclusive 4-GPU world-4 distributed gates across GPUs 0..3.
set -uo pipefail
root=$(cd "$(dirname "$0")/../.." && pwd)
tier=release
shard=0/1
while [ $# -gt 0 ]; do
  case "$1" in
    --tier) tier=$2; shift 2;;
    --shard) shard=$2; shift 2;;
    *) echo "usage: all.sh [--tier pr|release] [--shard <idx>/<total>]" >&2; exit 2;;
  esac
done
IFS=/ read -r shard_idx shard_total <<< "$shard"
if ! [[ "$shard_idx" =~ ^[0-9]+$ && "$shard_total" =~ ^[0-9]+$ ]] || [ "$shard_total" -lt 1 ] || [ "$shard_idx" -ge "$shard_total" ]; then
  echo "invalid --shard '$shard'" >&2
  exit 2
fi
if [ "$tier" != "pr" ] && [ "$tier" != "release" ]; then
  echo "invalid --tier '$tier' (expected pr|release)" >&2
  exit 2
fi

gpus=(${CUDA_VISIBLE_DEVICES+${CUDA_VISIBLE_DEVICES//,/ }})
[ ${#gpus[@]} -eq 0 ] && gpus=($(seq 0 $(($(nvidia-smi -L | wc -l) - 1))))
n=${#gpus[@]}
rm -rf runs && mkdir -p runs

lane() {
  local name=$1 devices=$2; shift 2
  mkdir -p "runs/$name"
  (cd "runs/$name" && CUDA_VISIBLE_DEVICES="$devices" bash "$root/heavyball/tests/sweep.sh" "$@" > log 2>&1; echo $? > exit) &
}

lane_multi() {
  local name=$1 devices=$2; shift 2
  mkdir -p "runs/$name"
  (
    cd "runs/$name"
    ec=0
    first=1
    while [ $# -gt 0 ]; do
      cmd=()
      while [ $# -gt 0 ] && [ "$1" != "--" ]; do cmd+=("$1"); shift; done
      [ $# -gt 0 ] && shift
      if [ "$first" -eq 1 ]; then
        CUDA_VISIBLE_DEVICES="$devices" bash "$root/heavyball/tests/sweep.sh" "${cmd[@]}" > log 2>&1
        first=0
      else
        CUDA_VISIBLE_DEVICES="$devices" bash "$root/heavyball/tests/sweep.sh" "${cmd[@]}" >> log 2>&1
      fi
      ec=$((ec + $?))
    done
    echo "$ec" > exit
  ) &
}

FULL_CONTRACTS=(AdamW SGD RMSprop LaProp NAdam AdEMAMix ADOPT HyperBallAdamW Lion SignSGD SFAdamW MSAM MSAMLaProp MuonAdamW Scion SOAP Shampoo PSGDKron PSGDLRA LATHER SUDSAdamW Aurora Oblique SpEL)
FAST_CONTRACTS=(AdamC UnscaledAdamW SignLaProp OrthoLaProp LaPropOrtho Muon MuonLaProp KLSOAP HeavySOAP HeavyKLSOAP SOLP HeavySOLP SOAPNAdam HeavySOAPNAdam SOAPAdEMAMix HeavySOAPAdEMAMix KLShampoo HeavyKLShampoo PSGDPRO QSGD AdaMuon NorMuon PolarGrad)
ALL_SINGLE=(training_tiny training_transformer_a training_transformer_b batching_clocks batching_bf16 rotation closure amp observe_lifecycle reference upstream observe stats_and_summary sam full_step basis psgd)
WORLD4_ALL=(
  dist:PSGDLRA dist:SOAP dist:PSGDKron dist:LATHER dist:SpEL sharding stats_fsdp stats_hsdp
  dist:Muon dist:MuonAdamW dist:Scion dist:KLSOAP dist:KLShampoo
  dist_smoke:MuonLaProp dist_smoke:HeavySOAP dist_smoke:HeavyKLSOAP dist_smoke:SOLP
  reshard:MuonAdamW reshard:SOAP reshard:PSGDKron
  dist:Shampoo dist:PSGDPRO dist:QSGD dist:SUDSAdamW dist:SFAdamW
  dist_smoke:HeavySOLP dist_smoke:SOAPNAdam dist_smoke:HeavySOAPNAdam dist_smoke:SOAPAdEMAMix
  observe_fsdp observe_hsdp observe_lifecycle_fsdp observe_lifecycle_hsdp
  dist:MSAMLaProp dist:HyperBallAdamW dist:Aurora dist:Oblique dist:AdaMuon
  dist_smoke:HeavySOAPAdEMAMix dist_smoke:HeavyKLShampoo dist_smoke:MSAM dist_smoke:NorMuon dist_smoke:PolarGrad
  reshard:QSGD reshard:SUDSAdamW reshard_ecc:SOAP reshard_ecc:SFAdamW
  sam_fsdp sam_hsdp
)

if [ "$tier" = "pr" ]; then
  if [ "$n" -ge 4 ]; then
    lane p1_fast "${gpus[0]}" single full_step basis psgd sam stats_and_summary
    lane p1_obs "${gpus[1]}" single reference upstream observe
    lane p1_heavy "${gpus[2]}" single amp closure observe_lifecycle
    lane_multi p1_tf_contracts "${gpus[3]}" single training_transformer_a -- contracts_fast AdamW MuonAdamW SOAP PSGDKron LATHER SFAdamW
    wait
    lane world4 "${gpus[0]},${gpus[1]},${gpus[2]},${gpus[3]}" world4_part \
      sharding stats_fsdp stats_hsdp dist_smoke:MuonAdamW dist_smoke:SOAP dist_smoke:PSGDKron dist_smoke:LATHER reshard_ecc:SOAP observe_fsdp sam_fsdp
    wait
  else
    lane single "${gpus[0]}" single full_step basis psgd sam stats_and_summary reference upstream observe amp closure observe_lifecycle training_transformer_a
    lane contracts_fast "${gpus[$((n > 1 ? 1 : 0))]}" contracts_fast AdamW MuonAdamW SOAP PSGDKron LATHER SFAdamW
    wait
    echo "world4: needs four GPUs, this machine has $n"
    mkdir -p runs/world4
    echo 1 > runs/world4/exit
  fi
elif [ "$shard_total" -eq 4 ] && [ "$n" -ge 4 ]; then
  # Balanced 4x 4-GPU release sweep (zero overlap, zero omissions).
  case "$shard_idx" in
    0)
      lane train_tiny "${gpus[0]}" single training_tiny
      lane rotation "${gpus[1]}" single rotation
      lane contracts_full_0 "${gpus[2]}" contracts "${FULL_CONTRACTS[@]:0:6}"
      lane contracts_full_1 "${gpus[3]}" contracts "${FULL_CONTRACTS[@]:6:6}"
      wait
      lane world4 "${gpus[0]},${gpus[1]},${gpus[2]},${gpus[3]}" world4_part \
        dist:PSGDLRA dist:SOAP dist:PSGDKron dist:LATHER dist:SpEL sharding stats_fsdp stats_hsdp
      wait;;
    1)
      lane batching_clocks "${gpus[0]}" single batching_clocks
      lane mid_single "${gpus[1]}" single closure amp observe_lifecycle
      lane contracts_full_2 "${gpus[2]}" contracts "${FULL_CONTRACTS[@]:12:6}"
      lane contracts_full_3 "${gpus[3]}" contracts "${FULL_CONTRACTS[@]:18:6}"
      wait
      lane world4 "${gpus[0]},${gpus[1]},${gpus[2]},${gpus[3]}" world4_part \
        dist:Muon dist:MuonAdamW dist:Scion dist:KLSOAP dist:KLShampoo \
        dist_smoke:MuonLaProp dist_smoke:HeavySOAP dist_smoke:HeavyKLSOAP dist_smoke:SOLP \
        reshard:MuonAdamW reshard:SOAP reshard:PSGDKron
      wait;;
    2)
      lane batching_bf16 "${gpus[0]}" single batching_bf16
      lane ref_single "${gpus[1]}" single reference upstream observe stats_and_summary
      lane contracts_fast_0 "${gpus[2]}" contracts_fast "${FAST_CONTRACTS[@]:0:8}"
      lane contracts_fast_1 "${gpus[3]}" contracts_fast "${FAST_CONTRACTS[@]:8:8}"
      wait
      lane world4 "${gpus[0]},${gpus[1]},${gpus[2]},${gpus[3]}" world4_part \
        dist:Shampoo dist:PSGDPRO dist:QSGD dist:SUDSAdamW dist:SFAdamW \
        dist_smoke:HeavySOLP dist_smoke:SOAPNAdam dist_smoke:HeavySOAPNAdam dist_smoke:SOAPAdEMAMix \
        observe_fsdp observe_hsdp observe_lifecycle_fsdp observe_lifecycle_hsdp
      wait;;
    3)
      lane train_tf_a "${gpus[0]}" single training_transformer_a
      lane quick_single "${gpus[1]}" single sam full_step basis psgd
      lane contracts_fast_2 "${gpus[2]}" contracts_fast "${FAST_CONTRACTS[@]:16:7}"
      lane train_tf_b "${gpus[3]}" single training_transformer_b
      wait
      lane world4 "${gpus[0]},${gpus[1]},${gpus[2]},${gpus[3]}" world4_part \
        dist:MSAMLaProp dist:HyperBallAdamW dist:Aurora dist:Oblique dist:AdaMuon \
        dist_smoke:HeavySOAPAdEMAMix dist_smoke:HeavyKLShampoo dist_smoke:MSAM dist_smoke:NorMuon dist_smoke:PolarGrad \
        reshard:QSGD reshard:SUDSAdamW reshard_ecc:SOAP reshard_ecc:SFAdamW sam_fsdp sam_hsdp
      wait;;
  esac
else
  # Generic round-robin sharding for shard_total != 4 (including 0/1 single-node run).
  my_single=(); my_full=(); my_fast=(); my_w4=()
  for ((i = shard_idx; i < ${#ALL_SINGLE[@]}; i += shard_total)); do my_single+=("${ALL_SINGLE[i]}"); done
  for ((i = shard_idx; i < ${#FULL_CONTRACTS[@]}; i += shard_total)); do my_full+=("${FULL_CONTRACTS[i]}"); done
  for ((i = shard_idx; i < ${#FAST_CONTRACTS[@]}; i += shard_total)); do my_fast+=("${FAST_CONTRACTS[i]}"); done
  for ((i = shard_idx; i < ${#WORLD4_ALL[@]}; i += shard_total)); do my_w4+=("${WORLD4_ALL[i]}"); done
  if [ "$n" -ge 4 ]; then
    [ ${#my_single[@]} -gt 0 ] && lane single_0 "${gpus[0]}" single "${my_single[@]}"
    if [ ${#my_full[@]} -gt 0 ]; then
      mid=$(( (${#my_full[@]} + 1) / 2 ))
      lane contracts_full_0 "${gpus[1]}" contracts "${my_full[@]:0:$mid}"
      [ "$mid" -lt ${#my_full[@]} ] && lane contracts_full_1 "${gpus[2]}" contracts "${my_full[@]:$mid}"
    fi
    [ ${#my_fast[@]} -gt 0 ] && lane contracts_fast "${gpus[3]}" contracts_fast "${my_fast[@]}"
    wait
    if [ ${#my_w4[@]} -gt 0 ]; then
      lane world4 "${gpus[0]},${gpus[1]},${gpus[2]},${gpus[3]}" world4_part "${my_w4[@]}"
      wait
    fi
  else
    [ ${#my_single[@]} -gt 0 ] && lane single "${gpus[0]}" single "${my_single[@]}"
    [ ${#my_full[@]} -gt 0 ] && lane contracts_full "${gpus[$((n > 1 ? 1 : 0))]}" contracts "${my_full[@]}"
    [ ${#my_fast[@]} -gt 0 ] && lane contracts_fast "${gpus[$((n > 2 ? 2 : 0))]}" contracts_fast "${my_fast[@]}"
    wait
    if [ ${#my_w4[@]} -gt 0 ]; then
      echo "world4: needs four GPUs, this machine has $n"
      mkdir -p runs/world4
      echo 1 > runs/world4/exit
    fi
  fi
fi

failed=0
for run in runs/*/; do
  echo "--- ${run%/}"
  grep -E "^(===|SUMMARY|FAIL|GAPS|NO SUMMARY)" "$run/log" 2>/dev/null || true
  failed=$((failed + $(cat "$run/exit" 2>/dev/null || echo 1)))
done
echo "GATES tier=$tier shard=$shard failed=$failed"
exit $failed

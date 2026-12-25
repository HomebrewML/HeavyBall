"""Run the HeavyBall 4 cu135 GPU gate suite on ephemeral Vast.ai 4-GPU instance(s)."""

import argparse
import contextlib
import json
import os
import signal
import sys
import time
import uuid

import requests

API_BASE = "https://console.vast.ai/api/v0"
API_KEY = os.environ.get("VASTAI_API_KEY") or os.environ.get("VAST_AI_API_KEY", "")
IMAGE = os.environ.get("HB_CI_IMAGE", "pytorch/pytorch:2.16.0-cuda13.5-cudnn9-runtime")
STATE_FILE = ".ci_vast_instances.json"
RUN_LABEL = (
    f"hb-ci-{os.environ['GITHUB_RUN_ID']}-{os.environ.get('GITHUB_RUN_ATTEMPT', '1')}"
    if os.environ.get("GITHUB_RUN_ID")
    else f"hb-ci-local-{uuid.uuid4().hex[:10]}"
)


def _detect_repo_and_branch():
    repo = os.environ.get("REPO_URL")
    branch = os.environ.get("BRANCH")
    if repo and branch:
        return repo, branch, None
    merge_sha = None
    event_path = os.environ.get("GITHUB_EVENT_PATH")
    if event_path and os.path.isfile(event_path):
        try:
            with open(event_path) as handle:
                event = json.load(handle)
            pull_request = event["pull_request"]
            merge_sha = pull_request.get("merge_commit_sha")
            if merge_sha:
                base_repo = pull_request.get("base", {}).get("repo") or {}
                repo = base_repo.get("clone_url") or event.get("repository", {}).get("clone_url") or repo
                branch = merge_sha
            else:
                head = pull_request.get("head", {})
                if not repo:
                    repo = (head.get("repo") or {}).get("clone_url")
                if not branch:
                    branch = head.get("ref")
        except (json.JSONDecodeError, KeyError):
            pass
    fallback_repo = (
        f"{os.environ.get('GITHUB_SERVER_URL', 'https://github.com')}/"
        f"{os.environ.get('GITHUB_REPOSITORY', 'HomebrewML/HeavyBall')}"
    )
    return (
        repo or fallback_repo,
        branch or os.environ.get("GITHUB_HEAD_REF") or os.environ.get("GITHUB_REF_NAME", "main"),
        merge_sha,
    )


REPO_URL, BRANCH, MERGE_SHA = _detect_repo_and_branch()
GATES = "heavyball/tests/all.sh"
GATES_GPUS = 4
GATES_TIMEOUT = 10800
GATES_DISK = 60
GATES_REMOTE_ARTIFACT = "/w/gates.log"
GATES_ARTIFACT = "gates.log"
GATES_ARTIFACT_BEGIN = "HEAVYBALL_GATES_BEGIN"
GATES_ARTIFACT_END = "HEAVYBALL_GATES_END"
POLL_INTERVAL = 5
MAX_DPH = float(os.environ.get("HB_CI_MAX_DPH", "3.00"))
STUCK_TIMEOUT = 300
MAX_RETRIES = 3


def api(method, path, **kwargs):
    headers = kwargs.setdefault("headers", {})
    headers["Authorization"] = f"Bearer {API_KEY}"
    for attempt in range(3):
        response = requests.request(method, f"{API_BASE}{path}", **kwargs)
        if response.status_code != 429:
            break
        time.sleep(2 * (attempt + 1))
    response.raise_for_status()
    return response


def find_offers(n, num_gpus=GATES_GPUS, max_dph=MAX_DPH):
    query = {
        "gpu_ram": {"gte": 20000},
        "num_gpus": {"eq": num_gpus},
        "inet_down": {"gte": 200},
        "disk_space": {"gte": GATES_DISK},
        "disk_bw": {"gte": 500},
        "dph_total": {"lte": max_dph},
        "cuda_max_good": {"gte": 13.5},
        "rentable": {"eq": True},
        "rented": {"eq": False},
        "order": [["dph_total", "asc"]],
        "type": "on-demand",
        "limit": max(n * 4, 12),
    }
    response = api("POST", "/bundles/", json=query)
    offers = response.json().get("offers", [])
    if len(offers) < n:
        print(f"Found only {len(offers)} GPU offers matching criteria, need {n}", file=sys.stderr)
        raise SystemExit(1)
    print(f"Found {len(offers)} offers, need {n}")
    return offers


def _gates_command(tier, shard):
    return (
        f"bash heavyball/tests/references.sh && "
        f"bash {GATES} --tier {tier} --shard {shard} > {GATES_REMOTE_ARTIFACT} 2>&1"
    )


def _artifact_capture():
    return f"""if [ -f {GATES_REMOTE_ARTIFACT} ]; then
  echo {GATES_ARTIFACT_BEGIN}
  cat {GATES_REMOTE_ARTIFACT}
  echo {GATES_ARTIFACT_END}
fi"""


ONSTART_SCRIPT = """#!/bin/bash
timeout {timeout} bash -c '
set -o pipefail
export PIP_BREAK_SYSTEM_PACKAGES=1 &&
nvidia-smi -L 2>/dev/null | grep -q . || {{ echo "no CUDA devices visible, failing closed"; echo HEAVYBALL_EXIT=1; exit 1; }} &&
python3 -c "import torch; assert tuple(int(x) for x in torch.__version__.split(chr(43))[0].split(chr(46))[:2]) >= (2, 16), torch.__version__" &&
if ! command -v g++ &>/dev/null; then apt-get update -qq && apt-get install -y -qq --no-install-recommends g++ git; fi &&
if ! python3 -c "import absl, opt_einsum, numpy" 2>/dev/null; then pip install -q --no-cache-dir --break-system-packages absl-py opt-einsum "numpy>=2.3.4"; fi &&
if [ -n "$HB_MERGE_SHA" ]; then
  cd / && git clone --depth 1 "$HB_REPO" /w &&
  cd /w && git fetch --depth 1 origin "$HB_BRANCH" && git checkout "$HB_BRANCH"
else
  cd / && git clone --depth 1 -b "$HB_BRANCH" "$HB_REPO" /w && cd /w
fi &&
pip install -e . --no-deps --no-build-isolation -q --break-system-packages 2>&1 &&
{gates_command} 2>&1
HB_EXIT=$?
{artifact_capture}
echo HEAVYBALL_EXIT=$HB_EXIT
'
sleep 120
curl -s -X DELETE "https://console.vast.ai/api/v0/instances/$CONTAINER_ID/" \
  -H "Authorization: Bearer $CONTAINER_API_KEY" \
  -H "Content-Type: application/json" || true
"""


def _load_tracked_ids():
    try:
        with open(STATE_FILE, encoding="utf-8") as handle:
            data = json.load(handle)
        return set(data.get("instance_ids", ())), data.get("label")
    except (OSError, json.JSONDecodeError):
        return set(), None


def _save_tracked_ids(instance_ids, label=RUN_LABEL):
    try:
        with open(STATE_FILE, "w", encoding="utf-8") as handle:
            json.dump({"label": label, "instance_ids": sorted(instance_ids)}, handle)
    except OSError:
        pass


def create_instance(offer_id, tier, shard):
    payload = {
        "client_id": "me",
        "image": IMAGE,
        "disk": GATES_DISK,
        "label": RUN_LABEL,
        "onstart": ONSTART_SCRIPT.format(
            timeout=GATES_TIMEOUT,
            gates_command=_gates_command(tier, shard),
            artifact_capture=_artifact_capture(),
        ),
        "env": {
            "HB_BRANCH": BRANCH,
            "HB_MERGE_SHA": MERGE_SHA or "",
            "HB_REPO": REPO_URL,
        },
        "runtype": "ssh_direc ssh_proxy",
    }
    response = api("PUT", f"/asks/{offer_id}/", json=payload)
    body = response.json()
    if not body.get("success"):
        return None
    instance_id = body["new_contract"]
    tracked, label = _load_tracked_ids()
    tracked.add(instance_id)
    _save_tracked_ids(tracked, label or RUN_LABEL)
    print(
        f"  Created instance {instance_id} ({RUN_LABEL}) for {GATES} --tier {tier} --shard {shard} on offer {offer_id}"
    )
    return instance_id


def get_instances():
    try:
        response = api("GET", "/instances", params={"owner": "me"})
        return {instance["id"]: instance for instance in response.json().get("instances", [])}
    except Exception:
        return {}


def get_logs(instance_id):
    try:
        response = api("PUT", f"/instances/request_logs/{instance_id}/")
        url = response.json().get("result_url")
        if not url:
            return ""
        for _ in range(10):
            time.sleep(1)
            log_response = requests.get(url)
            if log_response.status_code == 200 and log_response.text.strip():
                return log_response.text
        return ""
    except Exception:
        return ""


def destroy(instance_id):
    try:
        api("DELETE", f"/instances/{instance_id}/")
        return True
    except Exception:
        return False


def destroy_all(extra_ids=()):
    to_destroy = set(extra_ids)
    while to_destroy:
        for instance_id in to_destroy:
            destroy(instance_id)
        time.sleep(3)
        to_destroy &= get_instances().keys()


def teardown():
    """Destroy only Vast.ai instances created by this CI run (by tracked ID or exact run label)."""
    if not API_KEY:
        return
    tracked_ids, tracked_label = _load_tracked_ids()
    target_label = tracked_label or (RUN_LABEL if os.environ.get("GITHUB_RUN_ID") else None)
    live = get_instances()
    owned = set(tracked_ids) & live.keys()
    if target_label:
        owned |= {iid for iid, info in live.items() if info.get("label") == target_label}
    if not owned:
        print("Teardown: no CI-owned Vast instances found.")
        return
    print(f"Teardown: destroying CI-owned Vast instances {sorted(owned)} (label={target_label})")
    destroy_all(owned)
    with contextlib.suppress(OSError):
        os.remove(STATE_FILE)


def _instance_elapsed(instance):
    start = instance.get("start_date")
    if start:
        return round(time.time() - start)
    return 0


def parse_exit_code(log):
    for line in reversed(log.splitlines()):
        if line.startswith("HEAVYBALL_EXIT="):
            return int(line.split("=", 1)[1])
    return None


def _marked_payload(log, begin_marker, end_marker, label):
    lines = log.splitlines()
    try:
        start = lines.index(begin_marker)
        end = lines.index(end_marker, start + 1)
    except ValueError:
        return None, f"{label} artifact markers were not found"
    payload = "\n".join(line for line in lines[start + 1 : end] if line.strip())
    if not payload:
        return None, f"{label} artifact was empty"
    return payload + "\n", None


def _capture_artifacts(log, shard_idx):
    payload, error = _marked_payload(log, GATES_ARTIFACT_BEGIN, GATES_ARTIFACT_END, f"gates shard {shard_idx}")
    if error is not None:
        return None, None, error
    shard_file = f"gates_shard_{shard_idx}.log"
    with open(shard_file, "w", encoding="utf-8") as handle:
        handle.write(payload)
    return [shard_file], payload, None


def _make_result(label, shard_idx, exit_code, instance, log):
    if exit_code is None:
        status, exit_code = "error", -1
    elif exit_code == 0:
        status = "pass"
    else:
        status = "fail"
    result = {
        "file": label,
        "status": status,
        "exit_code": exit_code,
        "duration": _instance_elapsed(instance),
        "log": log or "",
    }
    artifacts, payload, artifact_error = _capture_artifacts(log, shard_idx)
    if artifacts is not None:
        result["artifacts"] = artifacts
        result["_payload"] = payload
    elif artifact_error is not None:
        result["status"] = "fail"
        if result["exit_code"] == 0:
            result["exit_code"] = -1
        result["log"] = f"{result['log']}\n{artifact_error}".strip()
    return result


def _error_result(label, log=""):
    return {"file": label, "status": "error", "exit_code": -1, "duration": 0, "log": log}


def _is_infra_error(instance):
    message = (instance.get("status_msg") or "").lower()
    return (
        "error response from daemon" in message
        or "oci runtime" in message
        or "not running" in message
        or "error writing" in message
    )


def _recycle(label, tier, shard, instance_id, reason, spare_offers, active_ids, retry):
    destroy(instance_id)
    active_ids.discard(instance_id)
    if retry > MAX_RETRIES:
        return None, f"{reason}, max retries"
    while spare_offers:
        offer = spare_offers.pop(0)
        try:
            replacement = create_instance(offer["id"], tier, shard)
        except Exception:
            continue
        if replacement:
            active_ids.add(replacement)
            print(f"  [!] {label}: {reason}, retry {retry}/{MAX_RETRIES}")
            return replacement, None
    return None, f"{reason}, no spare offers"


def wait_and_collect_many(tasks, spare_offers, active_ids, timeout=GATES_TIMEOUT):
    deadline = time.time() + timeout
    pending = dict(tasks)
    results = {}
    while pending and time.time() < deadline:
        time.sleep(POLL_INTERVAL)
        instances = get_instances()
        for shard_idx in list(pending):
            entry = pending[shard_idx]
            instance_id = entry["instance_id"]
            label = entry["label"]
            shard = entry["shard"]
            tier = entry["tier"]
            instance = instances.get(instance_id)
            recycle_reason = None
            if instance is None:
                recycle_reason = "disappeared"
            elif _is_infra_error(instance):
                recycle_reason = f"docker error: {instance.get('status_msg', '')}"

            if recycle_reason is not None:
                entry["retry"] += 1
                new_id, error = _recycle(
                    label, tier, shard, instance_id, recycle_reason, spare_offers, active_ids, entry["retry"]
                )
                if new_id is None:
                    results[shard_idx] = _error_result(label, error)
                    del pending[shard_idx]
                else:
                    entry["instance_id"] = new_id
                    entry["created_at"] = time.time()
                continue

            status = instance.get("actual_status", "")
            done = status in ("exited", "error", "offline", "stopped")
            age = time.time() - entry["created_at"]
            should_fetch = done or (status == "running" and _instance_elapsed(instance) >= 20) or age >= STUCK_TIMEOUT
            if not should_fetch:
                continue

            log = get_logs(instance_id)
            exit_code = parse_exit_code(log)
            if done or exit_code is not None:
                result = _make_result(label, shard_idx, exit_code, instance, log)
                destroy(instance_id)
                active_ids.discard(instance_id)
                print(f"  [{result['status']}] {label}: {result['status']} ({result['duration']}s)")
                results[shard_idx] = result
                del pending[shard_idx]
            elif age >= STUCK_TIMEOUT and not log.strip():
                entry["retry"] += 1
                reason = f"no logs after {int(age)}s"
                new_id, error = _recycle(
                    label, tier, shard, instance_id, reason, spare_offers, active_ids, entry["retry"]
                )
                if new_id is None:
                    results[shard_idx] = _error_result(label, error)
                    del pending[shard_idx]
                else:
                    entry["instance_id"] = new_id
                    entry["created_at"] = time.time()

    for shard_idx, entry in pending.items():
        log = get_logs(entry["instance_id"])
        destroy(entry["instance_id"])
        active_ids.discard(entry["instance_id"])
        print(f"  [timeout] {entry['label']}: timeout ({timeout}s)")
        results[shard_idx] = {
            "file": entry["label"],
            "status": "timeout",
            "exit_code": -1,
            "duration": timeout,
            "log": log[-4000:] if log else "Timed out",
        }
    return [results[i] for i in sorted(results)]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--tier", choices=("pr", "release"), default=os.environ.get("HB_GATE_TIER", "release"))
    parser.add_argument("--nodes", type=int, default=None)
    args = parser.parse_args()
    nodes = args.nodes if args.nodes is not None else (1 if args.tier == "pr" else 4)

    if not API_KEY:
        print("Set VASTAI_API_KEY or VAST_AI_API_KEY", file=sys.stderr)
        raise SystemExit(1)

    active_ids = set()

    def cleanup_on_signal(signum, _frame):
        print("\nCleaning up after signal...")
        destroy_all(active_ids)
        raise SystemExit(128 + signum)

    signal.signal(signal.SIGTERM, cleanup_on_signal)
    signal.signal(signal.SIGINT, cleanup_on_signal)

    offers = find_offers(nodes)
    tasks = {}
    pre_results = []
    for idx in range(nodes):
        shard = f"{idx}/{nodes}"
        label = f"{GATES} --tier {args.tier} --shard {shard}"
        instance_id = None
        while offers and instance_id is None:
            offer = offers.pop(0)
            try:
                instance_id = create_instance(offer["id"], args.tier, shard)
            except Exception as error:
                print(f"  Failed to create for {label}: {error}")
        if instance_id is None:
            pre_results.append(_error_result(label, "Instance creation failed"))
        else:
            active_ids.add(instance_id)
            tasks[idx] = {
                "instance_id": instance_id,
                "label": label,
                "tier": args.tier,
                "shard": shard,
                "retry": 0,
                "created_at": time.time(),
            }

    try:
        print(f"\nWaiting for {len(tasks)} shard(s) of {GATES} --tier {args.tier} (timeout={GATES_TIMEOUT}s)...")
        results = pre_results + wait_and_collect_many(tasks, offers, active_ids)
    finally:
        print("\nCleaning up...")
        destroy_all(active_ids)

    combined = []
    for result in results:
        payload = result.pop("_payload", None)
        if payload:
            combined.append(f"===== {result['file']} =====\n{payload}")
    if combined:
        with open(GATES_ARTIFACT, "w", encoding="utf-8") as handle:
            handle.write("\n".join(combined))

    with open("gpu-results.json", "w", encoding="utf-8") as handle:
        json.dump(results, handle, indent=2)

    passed = sum(1 for r in results if r["status"] == "pass")
    print(f"\nResult: {passed}/{len(results)} shards passed")
    raise SystemExit(0 if passed == len(results) else 1)


if __name__ == "__main__":
    if sys.argv[1:] == ["teardown"]:
        teardown()
    else:
        main()

#!/usr/bin/env bash
# Resumable GCP Spot VM Launcher for KJ-66 Phase 2 Core Campaign
# Enforces all 4 mandatory Spot cost & auto-kill safeguards:
#   1. Hypervisor hard cap (--provisioning-model=SPOT --instance-termination-action=STOP --max-run-duration)
#   2. Guest OS watchdog (sudo shutdown -h +<cap-10min>) immediately on first SSH
#   3. Trap teardown deleting VM on EXIT + verifying 'Listed 0 items.'
#   4. Resumable milestone tracking skipping completed outputs & incremental scp back to artifacts/phase2_results/
#
# Usage:
#   bash cloud/gcp/launch_run.sh <run0|run1|run2a|run3> [--dry-run] [--machine-type=n2-standard-64]

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/../.." && pwd)"
source "${SCRIPT_DIR}/env.sh"

if [[ $# -lt 1 ]]; then
  echo "Usage: $0 <run0|run1|run2a|run3> [--dry-run] [--machine-type=<type>]" >&2
  exit 1
fi

RUN_STAGE="$1"
shift

DRY_RUN=0
MACHINE_OVERRIDE=""
for arg in "$@"; do
  case "$arg" in
    --dry-run) DRY_RUN=1 ;;
    --machine-type=*) MACHINE_OVERRIDE="${arg#*=}" ;;
    *) echo "Unknown argument: $arg" >&2; exit 1 ;;
  esac
done

case "$RUN_STAGE" in
  run0)
    MACHINE_TYPE="${MACHINE_OVERRIDE:-n2-standard-8}"
    MAX_DUR="1h"
    WATCHDOG_MIN=50
    NPROCS=8
    SERVICES=("calculix" "elmer" "su2" "openfoam")
    ;;
  run1)
    MACHINE_TYPE="${MACHINE_OVERRIDE:-n2-standard-32}"
    MAX_DUR="1h"
    WATCHDOG_MIN=50
    NPROCS=32
    SERVICES=("calculix" "elmer")
    ;;
  run2a)
    MACHINE_TYPE="${MACHINE_OVERRIDE:-n2-standard-64}"
    MAX_DUR="3h"
    WATCHDOG_MIN=170
    NPROCS=64
    SERVICES=("su2")
    ;;
  run2b)
    MACHINE_TYPE="${MACHINE_OVERRIDE:-n2-standard-64}"
    MAX_DUR="3h"
    WATCHDOG_MIN=170
    NPROCS=64
    SERVICES=("su2")
    ;;
  run2c)
    MACHINE_TYPE="${MACHINE_OVERRIDE:-n2-standard-64}"
    MAX_DUR="1h"
    WATCHDOG_MIN=50
    NPROCS=64
    SERVICES=("su2")
    ;;
  run3)
    MACHINE_TYPE="${MACHINE_OVERRIDE:-n2-standard-64}"
    MAX_DUR="3h"
    WATCHDOG_MIN=170
    NPROCS=64
    SERVICES=("openfoam")
    ;;
  *)
    echo "Unsupported stage '$RUN_STAGE'. Expected one of: run0, run1, run2a, run3" >&2
    exit 1
    ;;
esac

VM="kj66-${RUN_STAGE}-$(date +%Y%m%d-%H%M%S)"
RESULTS_DIR="${REPO_ROOT}/artifacts/phase2_results/${RUN_STAGE}"
mkdir -p "${RESULTS_DIR}"

if [[ "$DRY_RUN" -eq 0 && -f "${RESULTS_DIR}/.done" ]]; then
  echo "[SKIP] ${RUN_STAGE} already completed (${RESULTS_DIR}/.done exists). Delete .done to re-run."
  exit 0
fi

# Safeguard 3: Guaranteed VM teardown & zero-active-VM verification on EXIT
cleanup() {
  if [[ "$DRY_RUN" -eq 1 ]]; then
    echo "[DRY-RUN] trap cleanup: ${GCLOUD} compute instances delete ${VM} --project=${GCP_PROJECT} --zone=${GCP_ZONE} --quiet"
    echo "[DRY-RUN] verify 0 active VMs: ${GCLOUD} compute instances list --project=${GCP_PROJECT}"
    return 0
  fi
  echo "[CLEANUP] Deleting Spot VM ${VM}..."
  "${GCLOUD}" compute instances delete "${VM}" \
    --project="${GCP_PROJECT}" \
    --zone="${GCP_ZONE}" \
    --quiet || true
  echo "[CLEANUP] Verifying zero remaining VMs:"
  "${GCLOUD}" compute instances list --project="${GCP_PROJECT}"
}
trap cleanup EXIT

echo "=== KJ-66 Phase 2 GCP Spot Launcher ==="
echo "  Stage        : ${RUN_STAGE}"
echo "  Project/Zone : ${GCP_PROJECT} / ${GCP_ZONE}"
echo "  VM / Machine : ${VM} (${MACHINE_TYPE}, SPOT)"
echo "  Safeguards   : max-run-duration=${MAX_DUR}, guest-watchdog=+${WATCHDOG_MIN}m, trap-delete"
echo "  Services     : ${SERVICES[*]} (NPROCS=${NPROCS})"

CREATE_CMD=(
  "${GCLOUD}" compute instances create "${VM}"
  --project="${GCP_PROJECT}"
  --zone="${GCP_ZONE}"
  --machine-type="${MACHINE_TYPE}"
  --provisioning-model=SPOT
  --instance-termination-action=STOP
  --max-run-duration="${MAX_DUR}"
  --image-family="${GCP_IMAGE_FAMILY}"
  --image-project="${GCP_IMAGE_PROJECT}"
  --boot-disk-size="${GCP_BOOT_DISK_SIZE}"
)

if [[ "$DRY_RUN" -eq 1 ]]; then
  echo "[DRY-RUN] Create command:"
  printf '  %q' "${CREATE_CMD[@]}"
  echo ""
  echo "[DRY-RUN] Safeguard 2 guest watchdog: sudo shutdown -h +${WATCHDOG_MIN}"
  echo "[DRY-RUN] Upload decks: artifacts/phase2_decks/ + artifacts/mesh/ + cloud/gcp/docker-compose.yml"
  for svc in "${SERVICES[@]}"; do
    echo "[DRY-RUN] Milestone '${svc}': docker compose run --rm -e NPROCS=${NPROCS} ${svc} && incremental scp -> ${RESULTS_DIR}/${svc}/"
  done
  exit 0
fi

# Ensure local artifacts exist before spending cloud time
if [[ ! -d "${REPO_ROOT}/artifacts/phase2_decks" || ! -d "${REPO_ROOT}/artifacts/mesh" ]]; then
  echo "ERROR: Run '.venv/bin/python -m kj66.pipeline' locally first to generate artifacts/phase2_decks and artifacts/mesh." >&2
  exit 1
fi

# Safeguard 1: Create Spot VM with hard hypervisor cap
"${CREATE_CMD[@]}"

# Wait for SSH readiness (retry up to 12x) and immediately arm Safeguard 2 (guest OS watchdog)
echo "[SSH] Waiting for VM SSH and arming guest OS watchdog (sudo shutdown -h +${WATCHDOG_MIN})..."
SSH_READY=0
for attempt in $(seq 1 12); do
  if "${GCLOUD}" compute ssh "${VM}" \
    --project="${GCP_PROJECT}" \
    --zone="${GCP_ZONE}" \
    --ssh-flag="-o ConnectTimeout=10" \
    --command="sudo shutdown -h +${WATCHDOG_MIN} && mkdir -p ~/kj66/work/phase2_decks ~/kj66/work/mesh ~/kj66/work/results"; then
    SSH_READY=1
    break
  fi
  echo "  SSH not ready yet (attempt ${attempt}/12); retrying in 10s..."
  sleep 10
done
if [[ "$SSH_READY" -ne 1 ]]; then
  echo "ERROR: Could not establish SSH to ${VM} after 12 attempts." >&2
  exit 1
fi

echo "[DOCKER] Ensuring Docker & Compose plugin are installed on ${VM}..."
"${GCLOUD}" compute ssh "${VM}" \
  --project="${GCP_PROJECT}" \
  --zone="${GCP_ZONE}" \
  --command="command -v docker >/dev/null || (curl -fsSL https://get.docker.com | sudo sh)"

# Upload Docker Compose, Dockerfiles, Phase 2 decks, and SI-meter meshes
"${GCLOUD}" compute scp --recurse \
  --project="${GCP_PROJECT}" \
  --zone="${GCP_ZONE}" \
  "${SCRIPT_DIR}/docker-compose.yml" \
  "${SCRIPT_DIR}/docker" \
  "${VM}:~/kj66/"

"${GCLOUD}" compute scp --recurse \
  --project="${GCP_PROJECT}" \
  --zone="${GCP_ZONE}" \
  "${REPO_ROOT}/artifacts/phase2_decks" \
  "${REPO_ROOT}/artifacts/mesh" \
  "${VM}:~/kj66/work/"

# Copy matching real bladed/combustor/360-wheel SI meshes into each solver's working folder on VM
"${GCLOUD}" compute ssh "${VM}" \
  --project="${GCP_PROJECT}" \
  --zone="${GCP_ZONE}" \
  --command="cp ~/kj66/work/mesh/*.su2 ~/kj66/work/phase2_decks/su2/ && cp ~/kj66/work/mesh/fluid_combustor_60deg_v2.msh ~/kj66/work/phase2_decks/openfoam/ && cp ~/kj66/work/mesh/turbine_wheel.inp ~/kj66/work/phase2_decks/calculix/ && cp ~/kj66/work/mesh/shaft_v2.msh ~/kj66/work/phase2_decks/elmer/"

# Safeguard 4: Execute each solver milestone resumably & scp outputs back incrementally
FAILED_SVCS=()
for svc in "${SERVICES[@]}"; do
  SVC_OUT="${RESULTS_DIR}/${svc}"
  mkdir -p "${SVC_OUT}"
  if [[ -f "${SVC_OUT}/.done" ]]; then
    echo "[SKIP] Milestone ${svc} already synced (${SVC_OUT}/.done)."
    continue
  fi
  echo "[RUN] Executing service '${svc}' on ${VM} (NPROCS=${NPROCS})..."
  if "${GCLOUD}" compute ssh "${VM}" \
    --project="${GCP_PROJECT}" \
    --zone="${GCP_ZONE}" \
    --command="cd ~/kj66 && sudo docker compose run --build --rm -e NPROCS=${NPROCS} ${svc} 2>&1 | tee ~/kj66/work/phase2_decks/${svc}/solver.log; exit \${PIPESTATUS[0]}"; then
    SVC_STATUS="PASS"
  else
    SVC_STATUS="FAIL"
    FAILED_SVCS+=("${svc}")
  fi
  echo "[SYNC] Downloading outputs for '${svc}' (${SVC_STATUS}) -> ${SVC_OUT}/"
  "${GCLOUD}" compute scp --recurse \
    --project="${GCP_PROJECT}" \
    --zone="${GCP_ZONE}" \
    "${VM}:~/kj66/work/phase2_decks/${svc}/*" \
    "${SVC_OUT}/" || true
  echo "${SVC_STATUS}" > "${SVC_OUT}/.status"
  if [[ "${SVC_STATUS}" == "PASS" ]]; then
    touch "${SVC_OUT}/.done"
  fi
done

if [[ ${#FAILED_SVCS[@]} -gt 0 ]]; then
  echo "[WARN] Stage ${RUN_STAGE} finished with failed services: ${FAILED_SVCS[*]}" >&2
  exit 1
fi

touch "${RESULTS_DIR}/.done"
echo "[DONE] Stage ${RUN_STAGE} completed and synced to ${RESULTS_DIR}."

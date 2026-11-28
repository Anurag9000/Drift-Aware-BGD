#!/usr/bin/env bash
set -euo pipefail
# Usage: bash scripts/run_source_first_pipeline.sh verify|calibrate|pilot|primary|paper
# Environment: DEVICE=auto|cpu|cuda; default pilot LIMIT=1, primary LIMIT=0 (all jobs).
MODE="${1:-verify}"
DEVICE="${DEVICE:-auto}"
LIMIT="${LIMIT:-}"
ROOT="results"
PROJECT_PYTHON="${PROJECT_PYTHON:-$PWD/.venv/bin/python}"
if [[ ! -x "$PROJECT_PYTHON" ]]; then
  PROJECT_PYTHON="$(command -v python3)"
fi
python() { "$PROJECT_PYTHON" "$@"; }
python -c 'import sys; assert sys.version_info >= (3, 10), sys.version'
CUSUM="$ROOT/calibration/proposal_cusum.json"
THRESHOLD_ROOT="$ROOT/proposal_stationary_threshold_validation"
THRESHOLD_ROOT_2="$ROOT/proposal_stationary_threshold_9704"
THRESHOLD_ROOT_3="$ROOT/proposal_stationary_threshold_9705"
BUDGET="$ROOT/calibration/constant_budget.json"
AUDIT="$ROOT/calibration/proposal_cusum_independent_audit.json"
CLOSED_LOOP="$ROOT/calibration/proposal_closed_loop_audit.json"

verify() {
  python scripts/verify_upstream_integrity.py
  python scripts/verify_foo_vb_integrity.py
  python scripts/verify_vbs_integrity.py
  python -m compileall -q src tests scripts
  python -m pytest -q
  local SOURCE_HASH
  SOURCE_HASH="$(python -c 'from drift_aware_bgd.provenance import source_fingerprint; print(source_fingerprint()[:12])')"
  mkdir -p "$ROOT/requirement_audit"
  python -m drift_aware_bgd audit-requirements \
    --root . --output "$ROOT/requirement_audit/${SOURCE_HASH}.json" \
    --reuse-if-valid
  # Keep legacy smoke artifacts immutable and use a fresh versioned namespace.
  python scripts/smoke_suite.py --output "$ROOT/source_first_smoke/${SOURCE_HASH}_checkpointed_v2"
  python scripts/smoke_foo_vb_matrix.py --output "$ROOT/source_first_foo_smoke/${SOURCE_HASH}_checkpointed_v2"
}

calibrate() {
  verify
  python -m drift_aware_bgd ensure-run \
    --config configs/proposal_stationary_calibration.json \
    --device "$DEVICE" --eval-split validation
  python -m drift_aware_bgd validate "$ROOT/proposal_stationary_calibration"
  python -m drift_aware_bgd ensure-run \
    --config configs/proposal_stationary_threshold.json \
    --device "$DEVICE" --eval-split validation
  python -m drift_aware_bgd validate "$THRESHOLD_ROOT"
  python -m drift_aware_bgd ensure-run \
    --config configs/proposal_stationary_threshold_9704.json \
    --device "$DEVICE" --eval-split validation
  python -m drift_aware_bgd validate "$THRESHOLD_ROOT_2"
  python -m drift_aware_bgd ensure-run \
    --config configs/proposal_stationary_threshold_9705.json \
    --device "$DEVICE" --eval-split validation
  python -m drift_aware_bgd validate "$THRESHOLD_ROOT_3"
  python -m drift_aware_bgd calibrate-cusum \
    --run-dir "$ROOT/proposal_stationary_calibration" \
    --threshold-run-dir "$THRESHOLD_ROOT" \
    --threshold-run-dir "$THRESHOLD_ROOT_2" \
    --threshold-run-dir "$THRESHOLD_ROOT_3" --target-fpr 1 \
    --min-observations 500 --output "$CUSUM" --reuse-if-valid
  python -m drift_aware_bgd ensure-run \
    --config configs/proposal_stationary_audit_9706.json \
    --device "$DEVICE" --eval-split validation
  python -m drift_aware_bgd validate "$ROOT/proposal_stationary_audit_9706"
  python -m drift_aware_bgd ensure-run \
    --config configs/proposal_stationary_audit_9707.json \
    --device "$DEVICE" --eval-split validation
  python -m drift_aware_bgd validate "$ROOT/proposal_stationary_audit_9707"
  python -m drift_aware_bgd audit-cusum \
    --calibration "$CUSUM" \
    --run-dir "$ROOT/proposal_stationary_audit_9706" \
    --run-dir "$ROOT/proposal_stationary_audit_9707" \
    --min-runs 2 --min-steps 2000 --output "$AUDIT" --reuse-if-valid
  python -m drift_aware_bgd ensure-run \
    --config configs/proposal_stationary_closed_loop_9720.json \
    --method proposal_selective --cusum-calibration "$CUSUM" --cusum-audit "$AUDIT" \
    --device "$DEVICE" --eval-split validation
  python -m drift_aware_bgd validate "$ROOT/proposal_stationary_closed_loop_9720"
  python -m drift_aware_bgd ensure-run \
    --config configs/proposal_stationary_closed_loop_9721.json \
    --method proposal_selective --cusum-calibration "$CUSUM" --cusum-audit "$AUDIT" \
    --device "$DEVICE" --eval-split validation
  python -m drift_aware_bgd validate "$ROOT/proposal_stationary_closed_loop_9721"
  python -m drift_aware_bgd audit-closed-loop \
    --calibration "$CUSUM" --passive-audit "$AUDIT" \
    --run-dir "$ROOT/proposal_stationary_closed_loop_9720" \
    --run-dir "$ROOT/proposal_stationary_closed_loop_9721" \
    --min-runs 2 --min-steps 2000 --max-normalized-q 0.05 \
    --output "$CLOSED_LOOP" --reuse-if-valid
  python -m drift_aware_bgd ensure-run \
    --config configs/proposal_budget_validation.json \
    --method proposal_selective --cusum-calibration "$CUSUM" --cusum-audit "$AUDIT" \
    --closed-loop-audit "$CLOSED_LOOP" \
    --device "$DEVICE" --eval-split validation
  python -m drift_aware_bgd validate "$ROOT/proposal_budget_validation"
  python -m drift_aware_bgd ensure-run \
    --config configs/proposal_budget_validation_9710.json \
    --method proposal_selective --cusum-calibration "$CUSUM" --cusum-audit "$AUDIT" \
    --closed-loop-audit "$CLOSED_LOOP" \
    --device "$DEVICE" --eval-split validation
  python -m drift_aware_bgd validate "$ROOT/proposal_budget_validation_9710"
  python -m drift_aware_bgd ensure-run \
    --config configs/proposal_budget_validation_9711.json \
    --method proposal_selective --cusum-calibration "$CUSUM" --cusum-audit "$AUDIT" \
    --closed-loop-audit "$CLOSED_LOOP" \
    --device "$DEVICE" --eval-split validation
  python -m drift_aware_bgd validate "$ROOT/proposal_budget_validation_9711"
  python -m drift_aware_bgd calibrate-proposal-constant \
    --run-dir "$ROOT/proposal_budget_validation" \
    --run-dir "$ROOT/proposal_budget_validation_9710" \
    --run-dir "$ROOT/proposal_budget_validation_9711" \
    --min-steps 6000 --output "$BUDGET" --reuse-if-valid
}

plan_and_run() {
  local STAGE="$1"
  local SEEDS="$2"
  local PLAN="$ROOT/plans/${STAGE}.jsonl"
  local STAGE_LIMIT="${LIMIT:-}"
  if [[ -z "$STAGE_LIMIT" ]]; then
    if [[ "$STAGE" == "proposal" ]]; then
      STAGE_LIMIT=0
    else
      STAGE_LIMIT=1
    fi
  fi
  if [[ ! "$STAGE_LIMIT" =~ ^[0-9]+$ ]]; then
    echo "LIMIT must be a nonnegative integer (0 means all planned jobs)" >&2
    exit 2
  fi
  if [[ "$STAGE" == "proposal" ]]; then
    # This is a scientific feasibility check only: no model training or
    # held-out test outcome is consulted. The five-seed registered design
    # cannot attain an exact two-sided p<=.05 under sign-flip inference.
    local -a PRIMARY_SEEDS
    IFS=',' read -r -a PRIMARY_SEEDS <<< "$SEEDS"
    local -a RESOLUTION_OPTIONS=(
      --paired-seeds "${#PRIMARY_SEEDS[@]}"
      --hypotheses "${RESOLUTION_HYPOTHESES:-30}" --alpha 0.05
    )
    if [[ "${STRICT_HOLM_FEASIBILITY:-0}" == "1" ]]; then
      RESOLUTION_OPTIONS+=(--strict-holm)
    fi
    python -m drift_aware_bgd signflip-resolution "${RESOLUTION_OPTIONS[@]}"
  fi
  verify
  test -s "$CUSUM" || { echo "Missing frozen CUSUM: run calibrate"; exit 2; }
  test -s "$BUDGET" || { echo "Missing frozen injected-Q budget: run calibrate"; exit 2; }
  test -s "$AUDIT" || { echo "Missing independently passed CUSUM audit: run calibrate"; exit 2; }
  test -s "$CLOSED_LOOP" || { echo "Missing passed VG-BGD feedback audit: run calibrate"; exit 2; }
  python -m drift_aware_bgd plan \
    --config configs/original_bgd_balanced_reference.json \
    --cusum-calibration "$CUSUM" --cusum-audit "$AUDIT" \
    --closed-loop-audit "$CLOSED_LOOP" --constant-budget "$BUDGET" \
    --stage "$STAGE" --seeds "$SEEDS" \
    --output "$ROOT/$STAGE" --device "$DEVICE" \
    --plan-path "$PLAN"
  if [[ "$STAGE" == "proposal" ]]; then
    # The initial arithmetic check runs before model/source verification.
    # This second check reads the actual frozen plan, validates matching
    # method/seed cells and refuses missing whole factor levels.
    local PRIMARY_TREATMENTS
    case "${RESOLUTION_HYPOTHESES:-30}" in
      30) PRIMARY_TREATMENTS="proposal_selective" ;;
      90) PRIMARY_TREATMENTS="proposal_constant,proposal_global,proposal_selective" ;;
      *) echo "RESOLUTION_HYPOTHESES must be 30 or 90 for this frozen primary family" >&2
         exit 2 ;;
    esac
    local -a PLAN_RESOLUTION_OPTIONS=(
      --plan-path "$PLAN" --control none
      --treatments "$PRIMARY_TREATMENTS"
      --metrics prequential_nll,final_mean_accuracy
      --expected-jobs 300 --expected-conditions 15
      --expected-hypotheses "${RESOLUTION_HYPOTHESES:-30}"
    )
    if [[ "${STRICT_HOLM_FEASIBILITY:-0}" == "1" ]]; then
      PLAN_RESOLUTION_OPTIONS+=(--strict-holm)
    fi
    python -m drift_aware_bgd signflip-plan-preflight "${PLAN_RESOLUTION_OPTIONS[@]}"
    # Independently verify the COMPLETE 5 rates x 3 severities x
    # 5 reserved seeds x 4 methods factorial, not just 300 total jobs.
    mkdir -p "$ROOT/factorial"
    python -m drift_aware_bgd audit-factorial \
      --plan-path "$PLAN" \
      --output "$ROOT/factorial/proposal_300_primary.json" \
      --reuse-if-valid
  fi
  local EVAL_SPLIT="validation"
  if [[ "$STAGE" == "proposal" ]]; then
    # Confirmatory evaluation is kept separate from calibration/selection.
    EVAL_SPLIT="test"
  fi
  if [[ -n "${PARALLEL_GPU_IDS:-}" ]]; then
    if [[ "$STAGE_LIMIT" != "0" ]]; then
      echo "Parallel research mode requires LIMIT=0 (full predeclared plan)" >&2
      exit 2
    fi
    if [[ "$DEVICE" != "auto" && "$DEVICE" != "cuda" ]]; then
      echo "Parallel GPU mode requires DEVICE=auto or DEVICE=cuda" >&2
      exit 2
    fi
    # Reuse a receipt only for the same source revision AND exact plan bytes.
    local CODE_SHA PLAN_SHA PREPARED SCHEDULES DISPATCH_OUTPUT
    CODE_SHA="$(python -c 'from drift_aware_bgd.provenance import source_fingerprint; print(source_fingerprint()[:12])')"
    PLAN_SHA="$(sha256sum "$PLAN" | cut -c1-12)"
    mkdir -p "$ROOT/prepared"
    PREPARED="$ROOT/prepared/${STAGE}_${CODE_SHA}_${PLAN_SHA}.json"
    if [[ ! -e "$PREPARED" ]]; then
      python -m drift_aware_bgd prepare-plan-data \
        --plan-path "$PLAN" --data-root data --output "$PREPARED"
    fi
    python -m drift_aware_bgd verify-plan-data \
      --plan-path "$PLAN" --data-root data --receipt "$PREPARED"
    mkdir -p "$ROOT/schedules"
    SCHEDULES="$ROOT/schedules/${STAGE}_${CODE_SHA}_${PLAN_SHA}.json"
    if [[ ! -e "$SCHEDULES" ]]; then
      python -m drift_aware_bgd freeze-schedules \
        --plan-path "$PLAN" --output "$SCHEDULES"
    fi
    python -m drift_aware_bgd verify-schedules \
      --plan-path "$PLAN" --receipt "$SCHEDULES"
    DISPATCH_OUTPUT="${PARALLEL_DISPATCH_OUTPUT:-$ROOT/dispatch/${STAGE}_${CODE_SHA}_${PLAN_SHA}}"
    python -m drift_aware_bgd dispatch-parallel \
      --plan-path "$PLAN" --data-root data \
      --dataset-receipt "$PREPARED" \
      --schedule-receipt "$SCHEDULES" \
      --device cuda --gpu-ids "$PARALLEL_GPU_IDS" \
      --max-jobs-per-device "${PARALLEL_JOBS_PER_GPU:-1}" \
      --expected-jobs "$(python -c 'from drift_aware_bgd.experiments import read_plan; import sys; print(len(read_plan(sys.argv[1])))' "$PLAN")" \
      --eval-split "$EVAL_SPLIT" --output "$DISPATCH_OUTPUT"
  else
    python -m drift_aware_bgd run-plan \
      --plan-path "$PLAN" --limit "$STAGE_LIMIT" --eval-split "$EVAL_SPLIT"
  fi
}

case "$MODE" in
  verify) verify ;;
  calibrate) calibrate ;;
  pilot) plan_and_run proposal_pilot "901" ;;
  primary) plan_and_run proposal "41,42,43,44,45" ;;
  paper)
    verify
    python -m drift_aware_bgd ensure-run \
      --config configs/original_paper_continuous_10domain.json \
      --device "$DEVICE" --eval-split test
    python -m drift_aware_bgd validate "$ROOT/historical_original_10domain_2019"
    ;;
  *) echo "Unsupported mode: $MODE"; exit 2 ;;
esac

#!/usr/bin/env bash
#
# Full mhcflurry release pipeline: affinity → processing → presentation,
# end-to-end at full architecture-sweep size.
#
# Composition:
#   - Stage 1 (affinity) delegates to pan_allele_release_affinity.sh,
#     which carries the heartbeat / write_snapshot / log_release_event
#     instrumentation, --continue-incomplete resume logic, and the
#     calibrate + eval-against-public-release phases.
#   - Stages 2-3 (processing + presentation) are inlined here, with
#     the full architecture sweep (no truncation).
#
# Each stage writes to its own subdirectory under MHCFLURRY_OUT so
# artifacts don't collide (affinity/, processing/, presentation/). The
# downstream eval step in stage 3 uses all three predictors together.
#
# Resumption: re-running this script reuses incomplete affinity and processing
# training directories via --continue-incomplete. Selection, presentation, and
# evaluation are deterministic and may be regenerated after training completes.
#
# Env (caller-tunable; all have sensible defaults):
#   MHCFLURRY_OUT              required — root for all artifacts
#   REPO                       path to the mhcflurry repo
#                              (default: this checkout)
#   MAX_WORKERS_PER_GPU        default per-GPU worker cap for shared stages
#   AFFINITY_MAX_WORKERS_PER_GPU
#                              affinity per-GPU worker cap (default auto)
#   DATALOADER_NUM_WORKERS     'auto' (default) lets the orchestrator pick
#   PROCESSING_NUM_JOBS        processing worker count (default auto)
#   PROCESSING_MAX_WORKERS_PER_GPU
#                              processing per-GPU worker cap (default auto)
#   PROCESSING_HELD_OUT_SAMPLES  processing fold holdout (default 10)
#   PRESENTATION_DECOYS_PER_HIT presentation decoys per hit (default 2)
#   PRESENTATION_SAMPLE_FRACTION presentation row subsample (default 0.1)
#   TRAINING_MINIBATCH_SIZE    affinity training default (default 128)
#   AFFINITY_MINIBATCH_SIZE    affinity minibatch (default 128)
#   PROCESSING_MINIBATCH_SIZE  processing minibatch (default 512)
#   PROCESSING_VARIANTS        space-separated variants to train
#                              (default "with_flanks no_flank short_flanks")
#   PROCESSING_SHORT_FLANK_BOUNDARY_RADIUS
#                              0 disables the optional cleavage-boundary family
#                              (default); 1-15 adds one large-ReLU architecture
#                              over four folds and forms a fixed 50/50 hybrid
#                              with one selected legacy short-flank model/fold
#   PRESENTATION_PROCESSING_WITH_FLANKS_KIND
#                              processing variant used as presentation's
#                              with-flanks predictor (default short_flanks)
#   RELEASE_RANDOM_SEED        master seed for data generation, folds, fits,
#                              random negatives, and calibration (default 42)
#   MHCFLURRY_GPU_TELEMETRY    0 disables processing/presentation GPU CSVs
#   MHCFLURRY_GPU_TELEMETRY_SECONDS
#                              telemetry sampling interval (default 30)
#   MHCFLURRY_RELEASE_RECIPE   optional shared recipe preset; currently
#                              final-2.3.0-candidate
set -euo pipefail
set -x

: "${MHCFLURRY_OUT:?MHCFLURRY_OUT must be set}"
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
RECIPE_DIR="$SCRIPT_DIR/release_exact"
: "${REPO:=$(cd "$SCRIPT_DIR/../.." && pwd)}"
# shellcheck disable=SC1091
source "$SCRIPT_DIR/gpu_telemetry.sh"
# shellcheck disable=SC1091
source "$SCRIPT_DIR/release_recipes.sh"
GPU_TELEMETRY_PID=""
# The status writer is independent of the model bundle and existing CSV logs.
training_status() {
    python "$REPO/mhcflurry/training_status.py" "$MHCFLURRY_STATUS_DIR" "$@" ||
        echo "Warning: could not update training status." >&2
}

finish_training_status() {
    local code=$?
    stop_gpu_telemetry
    kill "$STATUS_PID" 2>/dev/null || true
    wait "$STATUS_PID" 2>/dev/null || true
    training_status --exit-code "$code"
}

export PYTHONUNBUFFERED=1
# Same eager/full-FP32 release defaults as the affinity stage.
export MHCFLURRY_TORCH_COMPILE="${MHCFLURRY_TORCH_COMPILE:-0}"
export MHCFLURRY_TORCH_COMPILE_LOSS="${MHCFLURRY_TORCH_COMPILE_LOSS:-0}"
export MHCFLURRY_MATMUL_PRECISION="${MHCFLURRY_MATMUL_PRECISION:-highest}"
# Preserve the configured optimization problem for release weights. Affinity
# training must fail rather than silently shrink its effective minibatch.
export MHCFLURRY_FAIL_ON_TRAINING_BATCH_SHRINK="${MHCFLURRY_FAIL_ON_TRAINING_BATCH_SHRINK:-1}"

# Training-data vintage. "current" keeps the 2.2.0 download label: October
# 2023 curated affinity data and the 2023 pseudosequence table. "public-2020"
# selects the 2.0.0 label, the June 2020 data behind the public 2.1.5 and 2.2
# weights. Mass spec hits are the same December 2019 annotations under both
# labels, and every other download URL is identical, so this changes the
# affinity training rows and the allele sequence table and nothing else.
MHCFLURRY_RELEASE_DATA_VINTAGE="${MHCFLURRY_RELEASE_DATA_VINTAGE:-current}"
case "$MHCFLURRY_RELEASE_DATA_VINTAGE" in
    current) ;;
    public-2020) export MHCFLURRY_DOWNLOADS_CURRENT_RELEASE=2.0.0 ;;
    *)
        echo "MHCFLURRY_RELEASE_DATA_VINTAGE must be current or public-2020." >&2
        exit 2
        ;;
esac
echo "training-data vintage: $MHCFLURRY_RELEASE_DATA_VINTAGE (download label ${MHCFLURRY_DOWNLOADS_CURRENT_RELEASE:-default})"

BASE_OUT="$MHCFLURRY_OUT"
mkdir -p "$BASE_OUT/affinity" "$BASE_OUT/processing" "$BASE_OUT/presentation"
export MHCFLURRY_STATUS_DIR="$(cd "$BASE_OUT" && pwd)"
export MHCFLURRY_STATUS_BACKEND="${MHCFLURRY_STATUS_BACKEND:-local}"
training_status --stage preparation
python "$REPO/mhcflurry/training_status.py" "$MHCFLURRY_STATUS_DIR" --watch-pid "$$" &
STATUS_PID=$!
trap finish_training_status EXIT
trap 'exit 129' HUP
trap 'exit 130' INT
trap 'exit 143' TERM

# Freeze the final evaluation boundary before any training work. The public
# data_evaluation bundle is train-excluded relative to the old public models;
# these generated manifests remove the candidate-training pMHC intersection
# and select the independent multiallelic source-study holdout.
mhcflurry-downloads fetch data_evaluation data_curated data_mass_spec_annotated allele_sequences
mkdir -p "$BASE_OUT/config"
VINTAGE_ALLELE_DIR="$(mhcflurry-downloads path allele_sequences)"
VINTAGE_ALLELE_CSV="$(mhcflurry pseudosequences path --directory "$VINTAGE_ALLELE_DIR" --length 39 --fallback-legacy)"
python - "$BASE_OUT/config/data_vintage.json" \
        "$MHCFLURRY_RELEASE_DATA_VINTAGE" \
        "$(mhcflurry-downloads path data_curated)/curated_training_data.csv.bz2" \
        "$(mhcflurry-downloads path data_mass_spec_annotated)/annotated_ms.csv.bz2" \
        "$VINTAGE_ALLELE_DIR" "$VINTAGE_ALLELE_CSV" <<'PYVINTAGE'
import hashlib, json, os, sys
out, vintage, curated, mass_spec, allele_dir, allele_csv = sys.argv[1:7]
def digest(path):
    hasher = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            hasher.update(chunk)
    return hasher.hexdigest()
record = {"vintage": vintage,
          "downloads_label": os.environ.get("MHCFLURRY_DOWNLOADS_CURRENT_RELEASE", "default"),
          "curated_training_data": {"path": curated, "sha256": digest(curated)},
          "annotated_ms": {"path": mass_spec, "sha256": digest(mass_spec)},
          "allele_sequences_dir": allele_dir,
          "allele_sequences": {"path": allele_csv, "sha256": digest(allele_csv)}}
with open(out, "w") as handle:
    json.dump(record, handle, indent=2)
    handle.write("\n")
print("recorded data vintage:", json.dumps(record["curated_training_data"]))
PYVINTAGE
RELEASE_HOLDOUT_DIR="$BASE_OUT/release_holdout"
mhcflurry train release-holdout build \
    --data-dir "$(mhcflurry-downloads path data_evaluation)" \
    --training-data "$(mhcflurry-downloads path data_curated)/curated_training_data.csv.bz2" \
    --mass-spec-data "$(mhcflurry-downloads path data_mass_spec_annotated)/annotated_ms.csv.bz2" \
    --out-dir "$RELEASE_HOLDOUT_DIR"
export RELEASE_HOLDOUT_DIR

# Detect GPU count once; reuse for all stages.
if command -v nvidia-smi >/dev/null 2>&1; then
    GPUS=$(nvidia-smi -L 2>/dev/null | wc -l | tr -d ' ')
else
    GPUS=0
fi
# Default to auto so each training command exercises the orchestrator's
# workload-aware resolver. Affinity training in particular has a
# minibatch-sensitive validation footprint; leave worker packing to the
# in-process training command, which sees the hyperparameters and row count.
MAX_WORKERS_PER_GPU="${MAX_WORKERS_PER_GPU:-auto}"
DATALOADER_NUM_WORKERS="${DATALOADER_NUM_WORKERS:-auto}"
PROCESSING_HELD_OUT_SAMPLES="${PROCESSING_HELD_OUT_SAMPLES:-10}"
PRESENTATION_DECOYS_PER_HIT="${PRESENTATION_DECOYS_PER_HIT:-2}"
PRESENTATION_SAMPLE_FRACTION="${PRESENTATION_SAMPLE_FRACTION:-0.1}"
PRESENTATION_FEATURE_CHUNK_SIZE="${PRESENTATION_FEATURE_CHUNK_SIZE:-250000}"
TRAINING_MINIBATCH_SIZE="${TRAINING_MINIBATCH_SIZE:-128}"
AFFINITY_MINIBATCH_SIZE="${AFFINITY_MINIBATCH_SIZE:-$TRAINING_MINIBATCH_SIZE}"
AFFINITY_MAX_WORKERS_PER_GPU="${AFFINITY_MAX_WORKERS_PER_GPU:-auto}"
PROCESSING_MINIBATCH_SIZE="${PROCESSING_MINIBATCH_SIZE:-512}"
PROCESSING_WITH_FLANKS_OPTIMIZER_IMPLEMENTATION="${PROCESSING_WITH_FLANKS_OPTIMIZER_IMPLEMENTATION:-keras}"
PROCESSING_WITH_FLANKS_INIT="${PROCESSING_WITH_FLANKS_INIT:-glorot_uniform}"
PROCESSING_VARIANTS="${PROCESSING_VARIANTS:-with_flanks no_flank short_flanks}"
PROCESSING_SHORT_FLANK_BOUNDARY_RADIUS="${PROCESSING_SHORT_FLANK_BOUNDARY_RADIUS:-0}"
PRESENTATION_PROCESSING_WITH_FLANKS_KIND="${PRESENTATION_PROCESSING_WITH_FLANKS_KIND:-short_flanks}"
PROCESSING_SHORT_FLANKS_HYPERPARAMETERS="${PROCESSING_SHORT_FLANKS_HYPERPARAMETERS:-grid}"
RELEASE_RANDOM_SEED="${RELEASE_RANDOM_SEED:-42}"
case "${MHCFLURRY_RELEASE_RECIPE:-}" in
    '') ;;
    final-2.3.0-candidate) apply_final_230_candidate_recipe ;;
    final-2.3.0-candidate-v2) apply_final_230_candidate_v2_recipe ;;
    *)
        echo "Unknown MHCFLURRY_RELEASE_RECIPE: $MHCFLURRY_RELEASE_RECIPE" >&2
        exit 2
        ;;
esac
# Smoke mode shrinks scale only; every stage and code path still runs. Its
# outputs are never release artifacts: the launcher requires a smoke path.
SMOKE_HELPER="$SCRIPT_DIR/release_smoke.py"
PRESENTATION_CALIBRATION_PEPTIDES_PER_LENGTH="${PRESENTATION_CALIBRATION_PEPTIDES_PER_LENGTH:-10000}"
PRESENTATION_CALIBRATION_GENOTYPES="${PRESENTATION_CALIBRATION_GENOTYPES:-50}"
if [ "${MHCFLURRY_RELEASE_SMOKE:-0}" = "1" ]; then
    PRESENTATION_SAMPLE_FRACTION=0.01
    PRESENTATION_CALIBRATION_PEPTIDES_PER_LENGTH=500
    PRESENTATION_CALIBRATION_GENOTYPES=5
    SMOKE_PROCESSING_SAMPLES="${SMOKE_PROCESSING_SAMPLES:-20}"
    # Folds hold out samples from the reduced pool, so the release value of 10
    # would leave too few training samples for the matched inner stopping split.
    PROCESSING_HELD_OUT_SAMPLES=4
    echo "MHCFLURRY_RELEASE_SMOKE=1: reduced-scale run, not a release artifact." >&2
fi
case "$PROCESSING_SHORT_FLANKS_HYPERPARAMETERS" in
    grid|confirmed-ranking-candidate) ;;
    *)
        echo "PROCESSING_SHORT_FLANKS_HYPERPARAMETERS must be grid or confirmed-ranking-candidate." >&2
        exit 2
        ;;
esac

mkdir -p "$BASE_OUT/config"
case "${MHCFLURRY_RELEASE_RECIPE:-}" in
    final-2.3.0-candidate)
        cp "$SCRIPT_DIR/final_230_candidate_recipe.json" \
            "$BASE_OUT/config/final_architecture_decision.json"
        ;;
    final-2.3.0-candidate-v2)
        cp "$SCRIPT_DIR/final_230_candidate_v2_recipe.json" \
            "$BASE_OUT/config/final_architecture_decision.json"
        ;;
esac

processing_variant_enabled() {
    case " $PROCESSING_VARIANTS " in
        *" $1 "*) return 0 ;;
        *) return 1 ;;
    esac
}

seen_processing_variants=" "
for processing_variant in $PROCESSING_VARIANTS; do
    case "$processing_variant" in
        with_flanks|no_flank|short_flanks) ;;
        *)
            echo "Unknown PROCESSING_VARIANTS entry: $processing_variant" >&2
            exit 2
            ;;
    esac
    case "$seen_processing_variants" in
        *" $processing_variant "*)
            echo "Duplicate PROCESSING_VARIANTS entry: $processing_variant" >&2
            exit 2
            ;;
    esac
    seen_processing_variants="$seen_processing_variants$processing_variant "
done
processing_variant_enabled no_flank || {
    echo "PROCESSING_VARIANTS must include no_flank for presentation training." >&2
    exit 2
}
case "$PRESENTATION_PROCESSING_WITH_FLANKS_KIND" in
    with_flanks|short_flanks) ;;
    *)
        echo "PRESENTATION_PROCESSING_WITH_FLANKS_KIND must be with_flanks or short_flanks." >&2
        exit 2
        ;;
esac
processing_variant_enabled "$PRESENTATION_PROCESSING_WITH_FLANKS_KIND" || {
    echo "PROCESSING_VARIANTS must include PRESENTATION_PROCESSING_WITH_FLANKS_KIND=$PRESENTATION_PROCESSING_WITH_FLANKS_KIND." >&2
    exit 2
}
case "$PROCESSING_SHORT_FLANK_BOUNDARY_RADIUS" in
    0) ;;
    *[!0-9]*|'')
        echo "PROCESSING_SHORT_FLANK_BOUNDARY_RADIUS must be 0 or an integer from 1 to 15." >&2
        exit 2
        ;;
    *)
        if [ "$PROCESSING_SHORT_FLANK_BOUNDARY_RADIUS" -lt 1 ] || \
                [ "$PROCESSING_SHORT_FLANK_BOUNDARY_RADIUS" -gt 15 ]; then
            echo "PROCESSING_SHORT_FLANK_BOUNDARY_RADIUS must be 0 or an integer from 1 to 15." >&2
            exit 2
        fi
        processing_variant_enabled short_flanks || {
            echo "Boundary hybrid requires short_flanks in PROCESSING_VARIANTS." >&2
            exit 2
        }
        if [ "$PRESENTATION_PROCESSING_WITH_FLANKS_KIND" != short_flanks ]; then
            echo "Boundary hybrid requires PRESENTATION_PROCESSING_WITH_FLANKS_KIND=short_flanks." >&2
            exit 2
        fi
        if [ "$PROCESSING_MINIBATCH_SIZE" -ne 512 ]; then
            echo "Boundary hybrid is frozen at PROCESSING_MINIBATCH_SIZE=512." >&2
            exit 2
        fi
        ;;
esac

if [ "$GPUS" -eq 0 ]; then
    NUM_JOBS=1
    MAX_WORKERS_PER_GPU=1
else
    NUM_JOBS="${NUM_JOBS:-auto}"
    case "$NUM_JOBS" in
        auto) ;;
        *[!0-9]*)
            echo "NUM_JOBS must be auto or an integer; got '$NUM_JOBS'." >&2
            exit 2
            ;;
        *)
            if [ "$NUM_JOBS" -lt 1 ]; then
                echo "NUM_JOBS must be at least 1; got '$NUM_JOBS'." >&2
                exit 2
            fi
            ;;
    esac
fi

DATALOADER_NUM_WORKERS_REQUESTED="$DATALOADER_NUM_WORKERS"

# Shared parallelism args for the later stages. The affinity stage uses its own
# worker cap and job count below.
COMMON_PARALLELISM_ARGS=(
    --num-jobs "$NUM_JOBS"
    --max-tasks-per-worker 1000
    --gpus "$GPUS"
    --max-workers-per-gpu "$MAX_WORKERS_PER_GPU"
    --dataloader-num-workers "$DATALOADER_NUM_WORKERS"
    --torch-compile "${TORCH_COMPILE_CLI:-0}"
    --matmul-precision "${MATMUL_PRECISION:-highest}"
)
if [ "${MHCFLURRY_ENABLE_TIMING:-0}" = "1" ]; then
    COMMON_PARALLELISM_ARGS+=(--enable-timing)
fi

# Processing has a different VRAM profile from affinity training: Conv1d
# flank models keep encoded sequence tensors resident and run post-fit AUC
# prediction over large fold splits. Leave worker packing as "auto" here so
# mhcflurry class1-train-processing-models can resolve it from the processing
# data + hyperparameter sweep instead of inheriting affinity's resolved value.
PROCESSING_NUM_JOBS="${PROCESSING_NUM_JOBS:-auto}"
PROCESSING_MAX_WORKERS_PER_GPU="${PROCESSING_MAX_WORKERS_PER_GPU:-auto}"
PROCESSING_PARALLELISM_ARGS=(
    --num-jobs "$PROCESSING_NUM_JOBS"
    --max-tasks-per-worker 1000
    --gpus "$GPUS"
    --max-workers-per-gpu "$PROCESSING_MAX_WORKERS_PER_GPU"
    --dataloader-num-workers "$DATALOADER_NUM_WORKERS"
    --torch-compile "${TORCH_COMPILE_CLI:-0}"
    --matmul-precision "${MATMUL_PRECISION:-highest}"
)
if [ "${MHCFLURRY_ENABLE_TIMING:-0}" = "1" ]; then
    PROCESSING_PARALLELISM_ARGS+=(--enable-timing)
fi

# Presentation training is mostly feature generation over a large
# presentation CSV. Each worker loads the merged affinity predictor plus the
PRESENTATION_NUM_JOBS="${PRESENTATION_NUM_JOBS:-auto}"
PRESENTATION_MAX_WORKERS_PER_GPU="${PRESENTATION_MAX_WORKERS_PER_GPU:-auto}"
PRESENTATION_PARALLELISM_ARGS=(
    --num-jobs "$PRESENTATION_NUM_JOBS"
    --max-tasks-per-worker 1000
    --gpus "$GPUS"
    --max-workers-per-gpu "$PRESENTATION_MAX_WORKERS_PER_GPU"
    --dataloader-num-workers "$DATALOADER_NUM_WORKERS"
    --torch-compile "${TORCH_COMPILE_CLI:-0}"
    --matmul-precision "${MATMUL_PRECISION:-highest}"
)
if [ "${MHCFLURRY_ENABLE_TIMING:-0}" = "1" ]; then
    PRESENTATION_PARALLELISM_ARGS+=(--enable-timing)
fi

# Presentation percentile calibration has the same resident predictor stack as
# presentation feature generation, but a different transient memory profile.
# Leave its worker packing and prediction batch size as auto by default so the
# calibrate command's workload-specific VRAM hint can resolve both together.
PRESENTATION_CALIBRATION_NUM_JOBS="${PRESENTATION_CALIBRATION_NUM_JOBS:-auto}"
PRESENTATION_CALIBRATION_MAX_WORKERS_PER_GPU="${PRESENTATION_CALIBRATION_MAX_WORKERS_PER_GPU:-auto}"
PRESENTATION_CALIBRATION_PREDICTION_BATCH_SIZE="${PRESENTATION_CALIBRATION_PREDICTION_BATCH_SIZE:-auto}"
PRESENTATION_CALIBRATION_PARALLELISM_ARGS=(
    --num-jobs "$PRESENTATION_CALIBRATION_NUM_JOBS"
    --max-tasks-per-worker 1000
    --gpus "$GPUS"
    --max-workers-per-gpu "$PRESENTATION_CALIBRATION_MAX_WORKERS_PER_GPU"
    --dataloader-num-workers "$DATALOADER_NUM_WORKERS"
    --torch-compile "${TORCH_COMPILE_CLI:-0}"
    --matmul-precision "${MATMUL_PRECISION:-highest}"
)
if [ "${MHCFLURRY_ENABLE_TIMING:-0}" = "1" ]; then
    PRESENTATION_CALIBRATION_PARALLELISM_ARGS+=(--enable-timing)
fi

compress_csv_bzip2() {
    local path="$1"
    if command -v lbzip2 >/dev/null 2>&1; then
        lbzip2 -f "$path"
    elif command -v pbzip2 >/dev/null 2>&1; then
        pbzip2 -f "$path"
    else
        bzip2 -f "$path"
    fi
}

# ============================================================
# STAGE 1 — AFFINITY
# ============================================================
echo "=== STAGE 1: AFFINITY ==="
training_status --stage affinity
STAGE1_START=$(date +%s)
AFFINITY_NUM_JOBS="${AFFINITY_NUM_JOBS:-}"
if [ -z "$AFFINITY_NUM_JOBS" ] && [ "$GPUS" -eq 0 ]; then
    AFFINITY_NUM_JOBS=1
elif [ -z "$AFFINITY_NUM_JOBS" ] && \
        [ "$AFFINITY_MAX_WORKERS_PER_GPU" != "auto" ]; then
    AFFINITY_NUM_JOBS="$(( GPUS * AFFINITY_MAX_WORKERS_PER_GPU ))"
fi
AFFINITY_ENV=(
    "MHCFLURRY_OUT=$BASE_OUT/affinity"
    "GPUS=$GPUS"
    "MAX_WORKERS_PER_GPU=$AFFINITY_MAX_WORKERS_PER_GPU"
    "DATALOADER_NUM_WORKERS=${AFFINITY_DATALOADER_NUM_WORKERS:-$DATALOADER_NUM_WORKERS_REQUESTED}"
    "SKIP_EVAL=${SKIP_EVAL:-0}"
    "SKIP_PLOTS=${SKIP_PLOTS:-0}"
    "TRAINING_MINIBATCH_SIZE=$TRAINING_MINIBATCH_SIZE"
    "AFFINITY_MINIBATCH_SIZE=$AFFINITY_MINIBATCH_SIZE"
    "AFFINITY_OPTIMIZER_IMPLEMENTATION=${AFFINITY_OPTIMIZER_IMPLEMENTATION:-keras}"
    "AFFINITY_LSUV_TARGET=${AFFINITY_LSUV_TARGET:-post_activation}"
    "AFFINITY_INIT=${AFFINITY_INIT:-glorot_uniform}"
)
if [ -n "$AFFINITY_NUM_JOBS" ]; then
    AFFINITY_ENV+=("NUM_JOBS=$AFFINITY_NUM_JOBS")
fi
env "${AFFINITY_ENV[@]}" bash "$SCRIPT_DIR/pan_allele_release_affinity.sh"
AFFINITY_PREDICTOR="$BASE_OUT/affinity/models.combined"
echo "STAGE 1 duration: $(( $(date +%s) - STAGE1_START )) sec"
echo "affinity predictor: $AFFINITY_PREDICTOR"

# ============================================================
# STAGE 2 — PROCESSING
# Trains the configured processing variants. Presentation consumes no_flank and
# the configured with-flanks source (short_flanks by default).
# ============================================================
echo "=== STAGE 2: PROCESSING ==="
training_status --stage processing
STAGE2_START=$(date +%s)
start_gpu_telemetry "$BASE_OUT/processing/gpu_occupancy.csv"
cd "$BASE_OUT/processing"

mhcflurry-downloads fetch data_mass_spec_annotated data_references

cp "$REPO/downloads-generation/models_class1_processing/annotate_hits_with_expression.py" .
cp "$RECIPE_DIR/make_train_data.processing.py" .

# Matched preparation records the hash of this file, so a relaunch after the
# function time cap must present the same bytes to resume its scored pools.
# Parallel bzip2 output can depend on the worker count, so reuse the readable
# table this run already wrote instead of recompressing it.
if [ -s "$(pwd)/hits_with_tpm.csv.bz2" ] && \
        bzip2 -t "$(pwd)/hits_with_tpm.csv.bz2" 2>/dev/null; then
    python annotate_hits_with_expression.py \
        --hits "$(mhcflurry-downloads path data_mass_spec_annotated)/annotated_ms.csv.bz2" \
        --expression "$(mhcflurry-downloads path data_curated)/rna_expression.csv.bz2" \
        --random-seed "$RELEASE_RANDOM_SEED" \
        --provenance "$(pwd)/hits_with_tpm.provenance.json" \
        --out "$(pwd)/hits_with_tpm.csv.bz2" --validate-existing
    echo "Reusing annotated hits: $(pwd)/hits_with_tpm.csv.bz2"
else
    python annotate_hits_with_expression.py \
        --hits "$(mhcflurry-downloads path data_mass_spec_annotated)/annotated_ms.csv.bz2" \
        --expression "$(mhcflurry-downloads path data_curated)/rna_expression.csv.bz2" \
        --random-seed "$RELEASE_RANDOM_SEED" \
        --provenance "$(pwd)/hits_with_tpm.provenance.json" \
        --out "$(pwd)/hits_with_tpm.csv"
    compress_csv_bzip2 "$(pwd)/hits_with_tpm.csv"
fi

# Freeze the matching reference independently of the new affinity candidate.
if [ -z "${PROCESSING_AFFINITY_REFERENCE:-}" ]; then
    mhcflurry-downloads fetch models_class1_pan
fi
PROCESSING_AFFINITY_REFERENCE="${PROCESSING_AFFINITY_REFERENCE:-$(mhcflurry-downloads path models_class1_pan)/models.combined}"
PROCESSING_EXCLUDE_SAMPLES="$RELEASE_HOLDOUT_DIR/processing_samples.csv"
if [ "${MHCFLURRY_RELEASE_SMOKE:-0}" = "1" ]; then
    python "$SMOKE_HELPER" sample-exclusions \
        --hits "$(pwd)/hits_with_tpm.csv.bz2" \
        --holdout "$RELEASE_HOLDOUT_DIR/processing_samples.csv" \
        --keep "$SMOKE_PROCESSING_SAMPLES" --seed "$RELEASE_RANDOM_SEED" \
        --out "$(pwd)/smoke_excluded_samples.csv"
    PROCESSING_EXCLUDE_SAMPLES="$(pwd)/smoke_excluded_samples.csv"
fi
# A relaunch after the function time cap reuses a table that passes the
# maintained validator, so variants trained before and after the relaunch share
# one negative set. Output directories are per-run, so a table here is this run's.
if [ -s "$(pwd)/train_data.csv.bz2" ] && \
        mhcflurry train validate-processing-data --data "$(pwd)/train_data.csv.bz2"; then
    echo "Reusing validated processing training data: $(pwd)/train_data.csv.bz2"
else
    # Preparation preserves its scored candidate pools under
    # train_data.csv.matching and refuses to overwrite them. A relaunch resumes
    # from them: completed samples are reused and provenance hashes are checked.
    PROCESSING_DATA_RESUME_ARGS=()
    if [ -f "$(pwd)/train_data.csv.matching/experiment.json" ]; then
        echo "Resuming matched processing preparation from saved candidate pools"
        PROCESSING_DATA_RESUME_ARGS=(--resume)
    elif [ -d "$(pwd)/train_data.csv.matching" ]; then
        # An interrupted launch can leave the directory without provenance, and
        # then there is nothing to resume from. rmdir refuses to discard scored
        # pools: it only removes the directory when it is empty.
        rmdir "$(pwd)/train_data.csv.matching"
    fi
    mhcflurry train processing-data \
        ${PROCESSING_DATA_RESUME_ARGS[@]+"${PROCESSING_DATA_RESUME_ARGS[@]}"} \
        --hits "$(pwd)/hits_with_tpm.csv.bz2" \
        --affinity-predictor "$PROCESSING_AFFINITY_REFERENCE" \
        --proteome-reference-csv "$(mhcflurry-downloads path data_references)/uniprot_proteins.csv.bz2" \
        --ppv-multiplier 100 \
        --negative-policy matched --decoys-per-hit 1 --max-affinity-distance 0.25 \
        --exclude-samples-file "$PROCESSING_EXCLUDE_SAMPLES" \
        --random-seed "$RELEASE_RANDOM_SEED" \
        --out "$(pwd)/train_data.csv" \
        "${COMMON_PARALLELISM_ARGS[@]}"
    compress_csv_bzip2 "$(pwd)/train_data.csv"
fi

mhcflurry class1-generate-training-hyperparameters processing-base \
    --minibatch-size "$PROCESSING_MINIBATCH_SIZE" \
    --optimizer-implementation keras \
    --init glorot_uniform \
    > hyperparameters.base.yaml

export MHCFLURRY_STATUS_HELD_OUT="$PROCESSING_HELD_OUT_SAMPLES"
for kind in $PROCESSING_VARIANTS; do
    training_status --stage processing --variant "$kind"
    PROCESSING_VARIANT_HYPERPARAMETER_ARGS=(
        --optimizer-implementation keras
        --init glorot_uniform
    )
    if [[ "$kind" == "with_flanks" ]]; then
        PROCESSING_VARIANT_HYPERPARAMETER_ARGS=(
            --optimizer-implementation "$PROCESSING_WITH_FLANKS_OPTIMIZER_IMPLEMENTATION"
            --init "$PROCESSING_WITH_FLANKS_INIT"
        )
    fi
    if [[ "$kind" == "short_flanks" && \
            "$PROCESSING_SHORT_FLANKS_HYPERPARAMETERS" == "confirmed-ranking-candidate" ]]; then
        # The named 2026-09-10 confirmation winner; see
        # notes/processing_hyperparameter_campaign.md. Matched training data
        # supplies the sample-disjoint inner stopping split its ranking
        # checkpoint requires.
        python "$SCRIPT_DIR/generate_processing_recipe.py" --confirmed-candidate \
            > "hyperparameters.$kind.yaml"
    else
        mhcflurry class1-generate-training-hyperparameters processing-variant \
            hyperparameters.base.yaml "$kind" \
            "${PROCESSING_VARIANT_HYPERPARAMETER_ARGS[@]}" \
            > "hyperparameters.$kind.yaml"
    fi
    if [ "${MHCFLURRY_RELEASE_SMOKE:-0}" = "1" ]; then
        python "$SMOKE_HELPER" cap-hyperparameters "hyperparameters.$kind.yaml" --max-architectures 2 --max-epochs 2
    fi
    ARCH_COUNT=$(python -c \
        "import yaml; print(len(yaml.safe_load(open('hyperparameters.$kind.yaml'))))")
    echo "processing.$kind: using $ARCH_COUNT architectures"

    if [ -f "$(pwd)/models.unselected.$kind/manifest.csv" ]; then
        mhcflurry class1-train-processing-models \
            --out-models-dir "$(pwd)/models.unselected.$kind" \
            --continue-incomplete \
            "${PROCESSING_PARALLELISM_ARGS[@]}"
    else
        mhcflurry class1-train-processing-models \
            --data "$(pwd)/train_data.csv.bz2" \
            --held-out-samples "$PROCESSING_HELD_OUT_SAMPLES" \
            --num-folds 4 \
            --random-seed "$RELEASE_RANDOM_SEED" \
            --hyperparameters "hyperparameters.$kind.yaml" \
            --out-models-dir "$(pwd)/models.unselected.$kind" \
            --worker-log-dir "$BASE_OUT/processing" \
            "${PROCESSING_PARALLELISM_ARGS[@]}"
    fi

    mhcflurry class1-select-processing-models \
        --data "$(pwd)/models.unselected.$kind/train_data.csv.bz2" \
        --models-dir "$(pwd)/models.unselected.$kind" \
        --out-models-dir "$(pwd)/models.selected.$kind" \
        --min-models-per-fold 1 \
        --max-models-per-fold 2 \
        --save-validation-predictions \
        "${PROCESSING_PARALLELISM_ARGS[@]}"
    cp "$(pwd)/models.unselected.$kind/train_data.csv.bz2" \
        "$(pwd)/models.selected.$kind/train_data.csv.bz2"
done

PRESENTATION_PROCESSING_WITH_FLANKS_PATH="$BASE_OUT/processing/models.selected.$PRESENTATION_PROCESSING_WITH_FLANKS_KIND"
if [ "$PROCESSING_SHORT_FLANK_BOUNDARY_RADIUS" -ne 0 ]; then
    BOUNDARY_RADIUS="$PROCESSING_SHORT_FLANK_BOUNDARY_RADIUS"
    BOUNDARY_ROOT="$BASE_OUT/processing/boundary-radius-$BOUNDARY_RADIUS"
    mkdir -p "$BOUNDARY_ROOT"
    python "$SCRIPT_DIR/generate_processing_cleavage_boundaries.py" \
        "$BOUNDARY_ROOT" \
        --architectures large_relu \
        --peptide-context-lengths "$BOUNDARY_RADIUS" \
        --no-controls \
        --design final-2.3.0-processing-boundary \
        > "$BOUNDARY_ROOT/manifest.stdout.json"
    BOUNDARY_CONDITION=$(python - "$BOUNDARY_ROOT/manifest.json" <<'PY'
import json
import sys

with open(sys.argv[1]) as fd:
    manifest = json.load(fd)
(record,) = manifest["records"]
print(record["condition"])
PY
)
    BOUNDARY_HYPERPARAMETERS="$BOUNDARY_ROOT/conditions/$BOUNDARY_CONDITION.yaml"
    if [ "${MHCFLURRY_RELEASE_SMOKE:-0}" = "1" ]; then
        python "$SMOKE_HELPER" cap-hyperparameters "$BOUNDARY_HYPERPARAMETERS" --max-architectures 1 --max-epochs 2
    fi
    python - "$BOUNDARY_HYPERPARAMETERS" "$BOUNDARY_RADIUS" <<'PY'
import sys
import yaml

with open(sys.argv[1]) as fd:
    (item,) = yaml.safe_load(fd)
assert item["minibatch_size"] == 512, item
assert item["optimizer_implementation"] == "keras", item
assert item["init"] == "glorot_uniform", item
assert item["cleavage_boundary_flank_length"] == 5, item
assert item["cleavage_boundary_peptide_length"] == int(sys.argv[2]), item
assert item["cleavage_boundary_context_dropout"] == 0.25, item
PY

    BOUNDARY_UNSELECTED="$BASE_OUT/processing/models.unselected.boundary-radius-$BOUNDARY_RADIUS"
    BOUNDARY_SELECTED="$BASE_OUT/processing/models.selected.boundary-radius-$BOUNDARY_RADIUS"
    if [ -f "$BOUNDARY_UNSELECTED/manifest.csv" ]; then
        mhcflurry class1-train-processing-models \
            --out-models-dir "$BOUNDARY_UNSELECTED" \
            --continue-incomplete \
            "${PROCESSING_PARALLELISM_ARGS[@]}"
    else
        mhcflurry class1-train-processing-models \
            --data "$BASE_OUT/processing/train_data.csv.bz2" \
            --held-out-samples "$PROCESSING_HELD_OUT_SAMPLES" \
            --num-folds 4 \
            --random-seed "$RELEASE_RANDOM_SEED" \
            --hyperparameters "$BOUNDARY_HYPERPARAMETERS" \
            --out-models-dir "$BOUNDARY_UNSELECTED" \
            --worker-log-dir "$BASE_OUT/processing" \
            "${PROCESSING_PARALLELISM_ARGS[@]}"
    fi
    mhcflurry class1-select-processing-models \
        --data "$BOUNDARY_UNSELECTED/train_data.csv.bz2" \
        --models-dir "$BOUNDARY_UNSELECTED" \
        --out-models-dir "$BOUNDARY_SELECTED" \
        --min-models-per-fold 1 \
        --max-models-per-fold 1 \
        --save-validation-predictions \
        "${PROCESSING_PARALLELISM_ARGS[@]}"
    cp "$BOUNDARY_UNSELECTED/train_data.csv.bz2" \
        "$BOUNDARY_SELECTED/train_data.csv.bz2"

    LEGACY_FOUR="$BASE_OUT/processing/models.selected.short_flanks.legacy-four"
    mhcflurry class1-select-processing-models \
        --data "$BASE_OUT/processing/models.unselected.short_flanks/train_data.csv.bz2" \
        --models-dir "$BASE_OUT/processing/models.unselected.short_flanks" \
        --out-models-dir "$LEGACY_FOUR" \
        --min-models-per-fold 1 \
        --max-models-per-fold 1 \
        --save-validation-predictions \
        "${PROCESSING_PARALLELISM_ARGS[@]}"
    cp "$BASE_OUT/processing/models.unselected.short_flanks/train_data.csv.bz2" \
        "$LEGACY_FOUR/train_data.csv.bz2"

    PROCESSING_HYBRID="$BASE_OUT/processing/models.selected.short_flanks-boundary-radius-$BOUNDARY_RADIUS"
    if [ ! -f "$PROCESSING_HYBRID/ensemble_provenance.json" ]; then
        python "$SCRIPT_DIR/compose_processing_ensemble.py" \
            --predictor "legacy=$LEGACY_FOUR" \
            --predictor "boundary=$BOUNDARY_SELECTED" \
            --require-equal-counts \
            --out "$PROCESSING_HYBRID"
    fi
    cp "$BASE_OUT/processing/train_data.csv.bz2" \
        "$PROCESSING_HYBRID/train_data.csv.bz2"
    PRESENTATION_PROCESSING_WITH_FLANKS_PATH="$PROCESSING_HYBRID"
fi

stop_gpu_telemetry
echo "STAGE 2 duration: $(( $(date +%s) - STAGE2_START )) sec"

# ============================================================
# STAGE 3 — PRESENTATION (Class1PresentationPredictor)
# ============================================================
echo "=== STAGE 3: PRESENTATION ==="
training_status --stage presentation
STAGE3_START=$(date +%s)
start_gpu_telemetry "$BASE_OUT/presentation/gpu_occupancy.csv"
cd "$BASE_OUT/presentation"

cp "$RECIPE_DIR/make_train_data.presentation.py" \
    make_train_data.presentation.py

python make_train_data.presentation.py \
    --hits "$BASE_OUT/processing/hits_with_tpm.csv.bz2" \
    --proteome-reference-csv "$(mhcflurry-downloads path data_references)/uniprot_proteins.csv.bz2" \
    --decoys-per-hit "$PRESENTATION_DECOYS_PER_HIT" \
    --exclude-pmid 31844290 31495665 31154438 \
    --exclude-samples-file "$RELEASE_HOLDOUT_DIR/presentation_samples.csv" \
    --only-format MULTIALLELIC \
    --sample-fraction "$PRESENTATION_SAMPLE_FRACTION" \
    --random-seed "$RELEASE_RANDOM_SEED" \
    --out "$(pwd)/train_data.csv"
compress_csv_bzip2 "$(pwd)/train_data.csv"

mhcflurry class1-train-presentation-models \
    --data "$(pwd)/train_data.csv.bz2" \
    --affinity-predictor "$AFFINITY_PREDICTOR" \
    --processing-predictor-with-flanks "$PRESENTATION_PROCESSING_WITH_FLANKS_PATH" \
    --processing-predictor-without-flanks "$BASE_OUT/processing/models.selected.no_flank" \
    --out-models-dir "$(pwd)/models" \
    --random-seed "$RELEASE_RANDOM_SEED" \
    --feature-chunk-size "$PRESENTATION_FEATURE_CHUNK_SIZE" \
    "${PRESENTATION_PARALLELISM_ARGS[@]}"

training_status --stage calibration
mhcflurry calibrate-percentile-ranks \
    --models-dir "$(pwd)/models" \
    --match-amino-acid-distribution-data "$AFFINITY_PREDICTOR/train_data.csv.bz2" \
    --alleles-file "$AFFINITY_PREDICTOR/train_data.csv.bz2" \
    --predictor-kind class1_presentation \
    --num-peptides-per-length "$PRESENTATION_CALIBRATION_PEPTIDES_PER_LENGTH" \
    --alleles-per-genotype 1 \
    --num-genotypes "$PRESENTATION_CALIBRATION_GENOTYPES" \
    --prediction-batch-size "$PRESENTATION_CALIBRATION_PREDICTION_BATCH_SIZE" \
    --random-seed "$RELEASE_RANDOM_SEED" \
    --verbosity 1 \
    "${PRESENTATION_CALIBRATION_PARALLELISM_ARGS[@]}"

# Bundle training-data CSVs into the final presentation predictor dir
# so it's self-contained for distribution.
cp "$AFFINITY_PREDICTOR/train_data.csv.bz2" \
    "$(pwd)/models/affinity_predictor_train_data.csv.bz2"
cp "$PRESENTATION_PROCESSING_WITH_FLANKS_PATH/train_data.csv.bz2" \
    "$(pwd)/models/processing_predictor_with_flanks_train_data.csv.bz2"
cp "$BASE_OUT/processing/models.selected.no_flank/train_data.csv.bz2" \
    "$(pwd)/models/processing_predictor_no_flank_train_data.csv.bz2"

training_status --stage validation
mhcflurry train release-holdout validate \
    --holdout-dir "$RELEASE_HOLDOUT_DIR" \
    --affinity-training-data "$AFFINITY_PREDICTOR/train_data.csv.bz2" \
    --processing-training-data "$BASE_OUT/processing/train_data.csv.bz2" \
    --presentation-training-data "$(pwd)/train_data.csv.bz2" \
    --out "$RELEASE_HOLDOUT_DIR/validation.json"

stop_gpu_telemetry
echo "STAGE 3 duration: $(( $(date +%s) - STAGE3_START )) sec"

echo "=== DONE ==="
echo "affinity:     $AFFINITY_PREDICTOR"
echo "processing:   $BASE_OUT/processing/models.selected.{${PROCESSING_VARIANTS// /,}}"
echo "presentation with-flank processing: $PRESENTATION_PROCESSING_WITH_FLANKS_PATH"
echo "presentation: $BASE_OUT/presentation/models"
ls -la "$BASE_OUT/presentation/models" | head -20

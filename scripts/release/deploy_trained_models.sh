#!/usr/bin/env bash
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

set -euo pipefail

# Do not add macOS extended attributes or AppleDouble files to model archives.
export COPYFILE_DISABLE=1

usage() {
    cat <<'EOF'
Package trained MHCflurry release models and upload them to GitHub.

Usage:
  scripts/release/deploy_trained_models.sh \
      --run-dir /path/to/release-run \
      --release 2.3.0 \
      --github-release 2.3.0 \
      [--processing-variants "no_flank with_flanks [short_flanks]"] \
      [--repo /path/to/mhcflurry] [--allow-dirty-repo] \
      [--allow-artifact-source-mismatch] [--allow-processing-with-flanks-mismatch] \
      [--training-package-version VERSION] \
      [--presentation-only] \
      [--date YYYYMMDD] \
      [--assets-dir /path/to/assets] \
      [--dry-run | --package-only | --draft | --publish | --mode MODE]

Modes:
  --dry-run   Validate paths and print planned assets. This is the default.
  --package-only  Build and checksum assets locally without uploading.
  --draft     Build assets and upload them to a draft GitHub release, creating
              the draft if needed.
  --publish   Build assets and upload them to an existing GitHub release. This
              script does not publish a release because publishing also triggers
              package-release workflows.

Single-source packaging:
  --presentation-only
              Package and upload ONLY models_class1_presentation.<date>.tar.bz2
              (skipping duplicate standalone pan-affinity and processing
              tarballs) and emit downloads.yml alias entries pointing
              models_class1_pan and models_class1_processing to the embedded
              components inside models_class1_presentation. Provenance and
              component weight SHA-256 checks still run before packaging.

Expected run layout:
  <run-dir>/affinity/models.combined
  <run-dir>/processing/models.selected.no_flank
  <run-dir>/processing/models.selected.with_flanks
  <run-dir>/processing/models.selected.short_flanks  (when requested)
  <run-dir>/presentation/models

The script writes SHA256SUMS and a downloads.yml snippet beside the assets.
Commit the downloads.yml update after the GitHub assets are uploaded and their
final URLs are known.
EOF
}

die() {
    echo "ERROR: $*" >&2
    exit 2
}

note() {
    echo "$*" >&2
}

require_command() {
    command -v "$1" >/dev/null 2>&1 || die "Required command not found: $1"
}

require_dir() {
    [ -d "$1" ] || die "Missing directory: $1"
}

require_file() {
    [ -f "$1" ] || die "Missing file: $1"
}

require_one_file() {
    local label=$1
    shift
    local candidate
    for candidate in "$@"; do
        if [ -f "$candidate" ]; then
            return 0
        fi
    done
    die "Missing ${label}; tried: $*"
}

checksum_assets() {
    if command -v sha256sum >/dev/null 2>&1; then
        sha256sum "$@"
    elif command -v shasum >/dev/null 2>&1; then
        shasum -a 256 "$@"
    else
        die "Required command not found: sha256sum or shasum"
    fi
}

quote_cmd() {
    local arg
    printf '+'
    for arg in "$@"; do
        printf ' %q' "$arg"
    done
    printf '\n'
}

RUN_DIR=
RELEASE=
GITHUB_RELEASE=
ASSETS_DIR=
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO="${REPO:-$(cd "$SCRIPT_DIR/../.." && pwd)}"
ALLOW_DIRTY_REPO=0
ALLOW_ARTIFACT_SOURCE_MISMATCH=0
ALLOW_PROCESSING_WITH_FLANKS_MISMATCH=0
PRESENTATION_ONLY=0
TRAINING_PACKAGE_VERSION=
ASSET_DATE=$(date -u +%Y%m%d)
MODE=dry-run
PROCESSING_VARIANTS="no_flank with_flanks"

while [ $# -gt 0 ]; do
    case "$1" in
        --run-dir)
            RUN_DIR=$2
            shift 2
            ;;
        --release)
            RELEASE=$2
            shift 2
            ;;
        --github-release)
            GITHUB_RELEASE=$2
            shift 2
            ;;
        --assets-dir)
            ASSETS_DIR=$2
            shift 2
            ;;
        --date)
            ASSET_DATE=$2
            shift 2
            ;;
        --processing-variants)
            PROCESSING_VARIANTS=$2
            shift 2
            ;;
        --repo)
            REPO=$2
            shift 2
            ;;
        --allow-dirty-repo)
            ALLOW_DIRTY_REPO=1
            shift
            ;;
        --allow-artifact-source-mismatch)
            ALLOW_ARTIFACT_SOURCE_MISMATCH=1
            shift
            ;;
        --allow-processing-with-flanks-mismatch)
            ALLOW_PROCESSING_WITH_FLANKS_MISMATCH=1
            shift
            ;;
        --presentation-only)
            PRESENTATION_ONLY=1
            shift
            ;;
        --training-package-version)
            TRAINING_PACKAGE_VERSION=$2
            shift 2
            ;;
        --package-only)
            MODE=package-only
            shift
            ;;
        --dry-run)
            MODE=dry-run
            shift
            ;;
        --draft)
            MODE=draft
            shift
            ;;
        --publish)
            MODE=publish
            shift
            ;;
        --mode)
            case "$2" in
                dry-run|package-only|draft|publish)
                    MODE=$2
                    ;;
                *)
                    die "--mode must be one of: dry-run, package-only, draft, publish"
                    ;;
            esac
            shift 2
            ;;
        -h|--help)
            usage
            exit 0
            ;;
        *)
            die "Unknown argument: $1"
            ;;
    esac
done

[ -n "$RUN_DIR" ] || die "--run-dir is required"
[ -n "$RELEASE" ] || die "--release is required"
if [ -z "$GITHUB_RELEASE" ]; then
    GITHUB_RELEASE=$RELEASE
fi
if [ -z "$ASSETS_DIR" ]; then
    ASSETS_DIR="$RUN_DIR/release-assets"
fi

NORMALIZED_PROCESSING_VARIANTS=
for kind in $PROCESSING_VARIANTS; do
    case "$kind" in
        no_flank|with_flanks|short_flanks) ;;
        *)
            die "--processing-variants contains unsupported variant: $kind"
            ;;
    esac
    case " $NORMALIZED_PROCESSING_VARIANTS " in
        *" $kind "*)
            die "--processing-variants contains duplicate variant: $kind"
            ;;
    esac
    NORMALIZED_PROCESSING_VARIANTS="${NORMALIZED_PROCESSING_VARIANTS:+$NORMALIZED_PROCESSING_VARIANTS }$kind"
done
PROCESSING_VARIANTS=$NORMALIZED_PROCESSING_VARIANTS
case " $PROCESSING_VARIANTS " in
    *" no_flank "*) ;;
    *) die "--processing-variants must include no_flank" ;;
esac
case " $PROCESSING_VARIANTS " in
    *" with_flanks "*) ;;
    *) die "--processing-variants must include with_flanks" ;;
esac

require_dir "$RUN_DIR"
RUN_DIR=$(cd "$RUN_DIR" && pwd)
case "$ASSETS_DIR" in
    /*) ;;
    *) ASSETS_DIR="$(pwd)/$ASSETS_DIR" ;;
esac
ASSETS_DIR=${ASSETS_DIR%/}

AFFINITY_DIR="$RUN_DIR/affinity"
PROCESSING_DIR="$RUN_DIR/processing"
PRESENTATION_DIR="$RUN_DIR/presentation"
AFFINITY_MODELS="$AFFINITY_DIR/models.combined"
PRESENTATION_MODELS="$PRESENTATION_DIR/models"

PAN_ASSET="models_class1_pan.selected.${ASSET_DATE}.tar.bz2"
PROCESSING_ASSET="models_class1_processing.selected.${ASSET_DATE}.tar.bz2"
PRESENTATION_ASSET="models_class1_presentation.${ASSET_DATE}.tar.bz2"
SHA_FILE="SHA256SUMS"
SNIPPET_FILE="downloads.${RELEASE}.snippet.yml"
RELEASE_NOTES_FILE="$REPO/release-notes/${RELEASE}.md"

require_command tar
require_command python3
if [ "$MODE" = "draft" ] || [ "$MODE" = "publish" ]; then
    require_command gh
fi

PROVENANCE_ARGS=(
    python3 "$REPO/scripts/release/validate_release_provenance.py"
    --repo "$REPO"
    --run-dir "$RUN_DIR"
    --release "$RELEASE"
    --processing-variants "$PROCESSING_VARIANTS"
    --require-artifacts
)
if [ "$ALLOW_DIRTY_REPO" = "1" ]; then
    PROVENANCE_ARGS+=(--allow-dirty-repo)
fi
if [ "$ALLOW_ARTIFACT_SOURCE_MISMATCH" = "1" ]; then
    PROVENANCE_ARGS+=(--allow-artifact-source-mismatch)
fi
if [ "$ALLOW_PROCESSING_WITH_FLANKS_MISMATCH" = "1" ]; then
    PROVENANCE_ARGS+=(--allow-processing-with-flanks-mismatch)
fi
if [ -n "$TRAINING_PACKAGE_VERSION" ]; then
    PROVENANCE_ARGS+=(--training-package-version "$TRAINING_PACKAGE_VERSION")
fi
# Keep validation before any archive construction.
PROVENANCE_JSON=$("${PROVENANCE_ARGS[@]}")

require_dir "$AFFINITY_MODELS"
require_file "$AFFINITY_MODELS/manifest.csv"
require_one_file "affinity percent ranks" \
    "$AFFINITY_MODELS/percent_ranks.csv" \
    "$AFFINITY_MODELS/percent_ranks.csv.bz2" \
    "$AFFINITY_MODELS/percent_ranks.json"

PROCESSING_ARCHIVE_DIRS=()
for kind in $PROCESSING_VARIANTS; do
    processing_models="$PROCESSING_DIR/models.selected.$kind"
    require_dir "$processing_models"
    require_file "$processing_models/manifest.csv"
    PROCESSING_ARCHIVE_DIRS+=("models.selected.$kind")
done

require_dir "$PRESENTATION_MODELS"
require_file "$PRESENTATION_MODELS/weights.csv"
require_one_file "presentation percent ranks" \
    "$PRESENTATION_MODELS/percent_ranks.csv" \
    "$PRESENTATION_MODELS/percent_ranks.csv.bz2" \
    "$PRESENTATION_MODELS/percent_ranks.json"

note "Release:          $RELEASE"
note "GitHub release:   $GITHUB_RELEASE"
note "Run directory:    $RUN_DIR"
note "Assets directory: $ASSETS_DIR"
note "Mode:             $MODE"
note "Packaging:        $( [ "$PRESENTATION_ONLY" = "1" ] && echo "presentation-only (single source)" || echo "full (presentation + standalone components)" )"
note "Processing:       $PROCESSING_VARIANTS"
note ""
note "Assets:"
if [ "$PRESENTATION_ONLY" != "1" ]; then
    note "  $PAN_ASSET"
    note "  $PROCESSING_ASSET"
fi
note "  $PRESENTATION_ASSET"

if [ "$MODE" = "dry-run" ]; then
    note ""
    note "Dry run only. Commands that would run:"
    note "Selected inference copies are staged before the tar commands below."
    quote_cmd mkdir -p "$ASSETS_DIR"
    if [ "$PRESENTATION_ONLY" != "1" ]; then
        quote_cmd tar --no-xattrs -C "$AFFINITY_DIR" -cjf "$ASSETS_DIR/$PAN_ASSET" models.combined
        quote_cmd tar --no-xattrs -C "$PROCESSING_DIR" -cjf "$ASSETS_DIR/$PROCESSING_ASSET" \
            "${PROCESSING_ARCHIVE_DIRS[@]}"
    fi
    quote_cmd tar --no-xattrs -C "$PRESENTATION_DIR" -cjf "$ASSETS_DIR/$PRESENTATION_ASSET" models
    if [ "$PRESENTATION_ONLY" = "1" ]; then
        quote_cmd gh release upload "$GITHUB_RELEASE" \
            "$ASSETS_DIR/$PRESENTATION_ASSET" \
            "$ASSETS_DIR/$SHA_FILE" \
            --clobber
    else
        quote_cmd gh release upload "$GITHUB_RELEASE" \
            "$ASSETS_DIR/$PAN_ASSET" \
            "$ASSETS_DIR/$PROCESSING_ASSET" \
            "$ASSETS_DIR/$PRESENTATION_ASSET" \
            "$ASSETS_DIR/$SHA_FILE" \
            --clobber
    fi
    exit 0
fi

mkdir -p "$ASSETS_DIR"
printf '%s\n' "$PROVENANCE_JSON" > "$ASSETS_DIR/provenance.json"
STAGING_DIR=$(mktemp -d "${TMPDIR:-/tmp}/mhcflurry-export.XXXXXX")
trap 'rm -rf "$STAGING_DIR"' EXIT
python3 "$SCRIPT_DIR/export_inference_models.py" "$PRESENTATION_MODELS" "$STAGING_DIR/presentation/models"
PRESENTATION_DIR="$STAGING_DIR/presentation"
tar --no-xattrs -C "$PRESENTATION_DIR" -cjf "$ASSETS_DIR/$PRESENTATION_ASSET" models

if [ "$PRESENTATION_ONLY" = "1" ]; then
    (
        cd "$ASSETS_DIR"
        checksum_assets "$PRESENTATION_ASSET" > "$SHA_FILE"
    )
    cat > "$ASSETS_DIR/$SNIPPET_FILE" <<EOF
  ${RELEASE}:
    compatibility-version: 2
    downloads:
      - name: models_class1_pan
        alias_of: models_class1_presentation
        alias_subdir: models/affinity_predictor
        default: false

      - name: models_class1_processing
        alias_of: models_class1_presentation
        alias_subdir: models/processing_predictor_with_flanks
        default: false

      - name: models_class1_presentation
        url: https://github.com/openvax/mhcflurry/releases/download/${GITHUB_RELEASE}/${PRESENTATION_ASSET}
        default: true
EOF
else
    python3 "$SCRIPT_DIR/export_inference_models.py" "$AFFINITY_MODELS" "$STAGING_DIR/affinity/models.combined"
    for kind in $PROCESSING_VARIANTS; do
        python3 "$SCRIPT_DIR/export_inference_models.py" \
            "$PROCESSING_DIR/models.selected.$kind" "$STAGING_DIR/processing/models.selected.$kind"
    done
    AFFINITY_DIR="$STAGING_DIR/affinity"
    PROCESSING_DIR="$STAGING_DIR/processing"
    tar --no-xattrs -C "$AFFINITY_DIR" -cjf "$ASSETS_DIR/$PAN_ASSET" models.combined
    tar --no-xattrs -C "$PROCESSING_DIR" -cjf "$ASSETS_DIR/$PROCESSING_ASSET" \
        "${PROCESSING_ARCHIVE_DIRS[@]}"
    (
        cd "$ASSETS_DIR"
        checksum_assets "$PAN_ASSET" "$PROCESSING_ASSET" "$PRESENTATION_ASSET" \
            > "$SHA_FILE"
    )
    cat > "$ASSETS_DIR/$SNIPPET_FILE" <<EOF
  ${RELEASE}:
    compatibility-version: 2
    downloads:
      - name: models_class1_pan
        url: https://github.com/openvax/mhcflurry/releases/download/${GITHUB_RELEASE}/${PAN_ASSET}
        default: false

      - name: models_class1_processing
        url: https://github.com/openvax/mhcflurry/releases/download/${GITHUB_RELEASE}/${PROCESSING_ASSET}
        default: false

      - name: models_class1_presentation
        url: https://github.com/openvax/mhcflurry/releases/download/${GITHUB_RELEASE}/${PRESENTATION_ASSET}
        default: true
EOF
fi

if [ "$MODE" = "package-only" ]; then
    note "Built local release assets in $ASSETS_DIR"
    exit 0
elif [ "$MODE" = "draft" ]; then
    if ! gh release view "$GITHUB_RELEASE" >/dev/null 2>&1; then
        RELEASE_NOTES_ARGS=(--notes "")
        if [ -f "$RELEASE_NOTES_FILE" ]; then
            RELEASE_NOTES_ARGS=(--notes-file "$RELEASE_NOTES_FILE")
        fi
        gh release create "$GITHUB_RELEASE" --draft \
            --title "MHCflurry $RELEASE" "${RELEASE_NOTES_ARGS[@]}"
    fi
elif [ "$MODE" = "publish" ]; then
    gh release view "$GITHUB_RELEASE" >/dev/null 2>&1 || \
        die "--publish requires an existing GitHub release: $GITHUB_RELEASE"
else
    die "Unsupported mode: $MODE"
fi

if [ "$PRESENTATION_ONLY" = "1" ]; then
    gh release upload "$GITHUB_RELEASE" \
        "$ASSETS_DIR/$PRESENTATION_ASSET" \
        "$ASSETS_DIR/$SHA_FILE" \
        "$ASSETS_DIR/provenance.json" \
        --clobber
else
    gh release upload "$GITHUB_RELEASE" \
        "$ASSETS_DIR/$PAN_ASSET" \
        "$ASSETS_DIR/$PROCESSING_ASSET" \
        "$ASSETS_DIR/$PRESENTATION_ASSET" \
        "$ASSETS_DIR/$SHA_FILE" \
        "$ASSETS_DIR/provenance.json" \
        --clobber
fi

note ""
note "Wrote:"
note "  $ASSETS_DIR/$SHA_FILE"
note "  $ASSETS_DIR/$SNIPPET_FILE"

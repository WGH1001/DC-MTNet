#!/usr/bin/env bash
# Prepare & Extract 5 Industrial Dataset ZIPs to /home/featurize/data and Verify Split Reachability
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/../.." && pwd)"

ZIP_DIR="${ZIP_DIR:-/home/featurize/data}"
DATA_ROOT="${DATA_ROOT:-/home/featurize/data}"
STRICT_ALL="${STRICT_ALL:-0}"

while [[ $# -gt 0 ]]; do
  case "$1" in
    --zip-dir) ZIP_DIR="$2"; shift 2 ;;
    --data-root) DATA_ROOT="$2"; shift 2 ;;
    --strict-all) STRICT_ALL=1; shift 1 ;;
    *) echo "Unknown arg: $1"; exit 1 ;;
  esac
done

mkdir -p "${DATA_ROOT}"

extract_if_needed() {
  local zip_name="$1"
  local target_folder="$2"
  local zip_path="${ZIP_DIR}/${zip_name}"
  local out_dir="${DATA_ROOT}/${target_folder}"

  if [[ -d "${out_dir}" ]] && [[ -n "$(ls -A "${out_dir}" 2>/dev/null)" ]]; then
    echo "[prepare] SKIP already extracted: ${out_dir}"
    return 0
  fi

  if [[ -f "${zip_path}" ]]; then
    echo "[prepare] Extracting ${zip_path} -> ${out_dir} ..."
    mkdir -p "${out_dir}"
    unzip -q -o "${zip_path}" -d "${out_dir}"
    echo "[prepare] Done: ${out_dir}"
  else
    echo "[prepare] WARN zip not found (skipping): ${zip_path}"
  fi
}

extract_if_needed "NEU-Seg.zip" "NEU-Seg"
extract_if_needed "Magnetic-Tile.zip" "Magnetic-Tile"
extract_if_needed "KolektorSDD2.zip" "KolektorSDD2"
extract_if_needed "severstal-steel-defect-detection.zip" "severstal-steel-defect-detection"
extract_if_needed "PKU-Market-PCB.zip" "PKU-Market-PCB"

echo "[prepare] Verifying 100% file reachability against data/splits/*.json ..."
cd "${REPO_ROOT}"
if [[ "${STRICT_ALL}" == "1" ]]; then
  python3 scripts/verify_cloud_data.py --data-root "${DATA_ROOT}" --strict-all
else
  python3 scripts/verify_cloud_data.py --data-root "${DATA_ROOT}"
fi

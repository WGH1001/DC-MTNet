#!/usr/bin/env bash
# Wave 1 (Phase 5 Reality-Check & 2x2 Factorial Validation): Seed 42 on NEU-Seg + KolektorSDD2
# Runs STL(cls/seg/det) + STL-Seg Postproc (->Cls/Det) + 2x2 Matrix (Hard-Sharing / PCGrad /
# HS+LCGR+RPW / FODA+Equal / FODA+PCGrad / DC-MTNet) + E3 Diagnostics + Sample-Level Aggregation
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/../.." && pwd)"
cd "${REPO_ROOT}"

DATA_ROOT="${DATA_ROOT:-/home/featurize/data}"
SEED="${SEED:-42}"
OUT_BASE="${OUT_BASE:-outputs}"

run_exp() {
  local exp_name="$1"
  local cfg_path="$2"
  local ds_cfg="$3"
  local ds_root="$4"
  shift 4
  local extra_ov=("$@")
  local run_dir="${OUT_BASE}/${exp_name}/seed_${SEED}"

  if [[ -f "${run_dir}/test_summary.json" ]]; then
    echo "[Wave1] SKIP-IF-DONE: ${run_dir}/test_summary.json already exists."
    return 0
  fi

  local resume_args=()
  if [[ -f "${run_dir}/last.pth" ]]; then
    echo "[Wave1] AUTO-RESUME from ${run_dir}/last.pth"
    resume_args=(--resume "${run_dir}/last.pth")
  fi

  local ds_args=()
  if [[ -n "${ds_cfg}" ]]; then
    ds_args=(--dataset-config "${ds_cfg}")
  fi

  echo "------------------------------------------------------------"
  echo "[Wave1] Running ${exp_name} (seed=${SEED})"
  echo "------------------------------------------------------------"
  python3 train.py \
    --config "${cfg_path}" \
    ${ds_args[@]+"${ds_args[@]}"} \
    --data-root "${ds_root}" \
    --output-dir "${run_dir}" \
    --override "experiment.name=${exp_name}" "train.seed=${SEED}" ${extra_ov[@]+"${extra_ov[@]}"} \
    ${resume_args[@]+"${resume_args[@]}"}
}

run_seg_postproc() {
  local exp_name="$1"
  local ds_root="$2"
  local run_dir="${OUT_BASE}/${exp_name}/seed_${SEED}"
  if [[ -f "${run_dir}/seg_postproc_summary.json" ]]; then
    echo "[Wave1] SKIP-IF-DONE: ${run_dir}/seg_postproc_summary.json already exists."
    return 0
  fi
  echo "[Wave1] Running zero-training STL-Seg + Mask Post-Processing (->Cls/Det) on ${exp_name}..."
  python3 eval.py \
    --config "${run_dir}/config_resolved.yaml" \
    --checkpoint "${run_dir}/best.pth" \
    --data-root "${ds_root}" \
    --output-dir "${run_dir}" \
    --seg-postproc-eval
}

echo "==================== WAVE 1A: NEU-Seg (Seed ${SEED}) ===================="
NEU_ROOT="${DATA_ROOT}/NEU-Seg"
run_exp "e1_neu_seg_stl_cls"               "configs/experiments/e1_stl_cls.yaml"           "" "${NEU_ROOT}"
run_exp "e1_neu_seg_stl_seg"               "configs/experiments/e1_stl_seg.yaml"           "" "${NEU_ROOT}"
run_seg_postproc "e1_neu_seg_stl_seg"      "${NEU_ROOT}"
run_exp "e1_neu_seg_stl_det"               "configs/experiments/e1_stl_det.yaml"           "" "${NEU_ROOT}"
# 2x2 Factorial Controls: (Hard-Sharing vs FODA) x (Equal / PCGrad / LCGR+RPW)
run_exp "e1_neu_seg_hard_sharing"          "configs/experiments/e1_mtl_hard_sharing.yaml"  "" "${NEU_ROOT}"
run_exp "e1_neu_seg_opt_pcgrad"            "configs/experiments/e1_opt_pcgrad.yaml"        "" "${NEU_ROOT}"
run_exp "e1_neu_seg_hard_sharing_lcgr_rpw" "configs/experiments/e1_mtl_hard_sharing.yaml"  "" "${NEU_ROOT}" \
  "optim.weighting.method=rpw" "optim.grad_rectifier.method=lcgr" "optim.grad_rectifier.log_grad_conflicts=true"
run_exp "e1_neu_seg_foda_equal"            "configs/experiments/e1_neu_seg_dc_mtnet.yaml"  "" "${NEU_ROOT}" \
  "optim.weighting.method=equal" "optim.grad_rectifier.method=none" "optim.grad_rectifier.log_grad_conflicts=true"
run_exp "e1_neu_seg_foda_pcgrad"           "configs/experiments/e1_neu_seg_dc_mtnet.yaml"  "" "${NEU_ROOT}" \
  "optim.weighting.method=equal" "optim.grad_rectifier.method=pcgrad"
run_exp "e1_neu_seg_dc_mtnet"              "configs/experiments/e1_neu_seg_dc_mtnet.yaml"  "" "${NEU_ROOT}"

echo "[Wave1] Running E3/E7 Mechanism Diagnostics on NEU-Seg..."
python3 diagnose.py \
  --config configs/experiments/e1_neu_seg_dc_mtnet.yaml \
  --checkpoint "${OUT_BASE}/e1_neu_seg_dc_mtnet/seed_${SEED}/best.pth" \
  --baseline-config configs/experiments/e1_mtl_hard_sharing.yaml \
  --baseline-checkpoint "${OUT_BASE}/e1_neu_seg_hard_sharing/seed_${SEED}/best.pth" \
  --grad-csv \
    "Hard-Sharing=${OUT_BASE}/e1_neu_seg_hard_sharing/seed_${SEED}/grad_conflicts.csv" \
    "PCGrad=${OUT_BASE}/e1_neu_seg_opt_pcgrad/seed_${SEED}/grad_conflicts.csv" \
    "HS+LCGR+RPW=${OUT_BASE}/e1_neu_seg_hard_sharing_lcgr_rpw/seed_${SEED}/grad_conflicts.csv" \
    "FODA+Equal=${OUT_BASE}/e1_neu_seg_foda_equal/seed_${SEED}/grad_conflicts.csv" \
    "DC-MTNet=${OUT_BASE}/e1_neu_seg_dc_mtnet/seed_${SEED}/grad_conflicts.csv" \
  --data-root "${NEU_ROOT}" \
  --output-dir "${OUT_BASE}/wave1_diagnostics_neu_seg"

echo "==================== WAVE 1B: KolektorSDD2 (Seed ${SEED}) ===================="
KSD_ROOT="${DATA_ROOT}/KolektorSDD2"
KSD_DS="configs/datasets/kolektor_sdd2.yaml"
run_exp "e1_kolektor_sdd2_stl_cls"               "configs/experiments/e1_stl_cls.yaml"               "${KSD_DS}" "${KSD_ROOT}"
run_exp "e1_kolektor_sdd2_stl_seg"               "configs/experiments/e1_stl_seg.yaml"               "${KSD_DS}" "${KSD_ROOT}"
run_seg_postproc "e1_kolektor_sdd2_stl_seg"      "${KSD_ROOT}"
run_exp "e1_kolektor_sdd2_stl_det"               "configs/experiments/e1_stl_det.yaml"               "${KSD_DS}" "${KSD_ROOT}"
# 2x2 Factorial Controls: (Hard-Sharing vs FODA) x (Equal / PCGrad / LCGR+RPW)
run_exp "e1_kolektor_sdd2_hard_sharing"          "configs/experiments/e1_mtl_hard_sharing.yaml"      "${KSD_DS}" "${KSD_ROOT}"
run_exp "e1_kolektor_sdd2_opt_pcgrad"            "configs/experiments/e1_opt_pcgrad.yaml"            "${KSD_DS}" "${KSD_ROOT}"
run_exp "e1_kolektor_sdd2_hard_sharing_lcgr_rpw" "configs/experiments/e1_mtl_hard_sharing.yaml"      "${KSD_DS}" "${KSD_ROOT}" \
  "optim.weighting.method=rpw" "optim.grad_rectifier.method=lcgr" "optim.grad_rectifier.log_grad_conflicts=true"
run_exp "e1_kolektor_sdd2_foda_equal"            "configs/experiments/e1_kolektor_sdd2_dc_mtnet.yaml" ""       "${KSD_ROOT}" \
  "optim.weighting.method=equal" "optim.grad_rectifier.method=none" "optim.grad_rectifier.log_grad_conflicts=true"
run_exp "e1_kolektor_sdd2_foda_pcgrad"           "configs/experiments/e1_kolektor_sdd2_dc_mtnet.yaml" ""       "${KSD_ROOT}" \
  "optim.weighting.method=equal" "optim.grad_rectifier.method=pcgrad"
run_exp "e1_kolektor_sdd2_dc_mtnet"              "configs/experiments/e1_kolektor_sdd2_dc_mtnet.yaml" ""       "${KSD_ROOT}"

echo "[Wave1] Running E3/E7 Mechanism Diagnostics on KolektorSDD2..."
python3 diagnose.py \
  --config configs/experiments/e1_kolektor_sdd2_dc_mtnet.yaml \
  --checkpoint "${OUT_BASE}/e1_kolektor_sdd2_dc_mtnet/seed_${SEED}/best.pth" \
  --baseline-config configs/experiments/e1_mtl_hard_sharing.yaml \
  --baseline-checkpoint "${OUT_BASE}/e1_kolektor_sdd2_hard_sharing/seed_${SEED}/best.pth" \
  --dataset-config "${KSD_DS}" \
  --grad-csv \
    "Hard-Sharing=${OUT_BASE}/e1_kolektor_sdd2_hard_sharing/seed_${SEED}/grad_conflicts.csv" \
    "PCGrad=${OUT_BASE}/e1_kolektor_sdd2_opt_pcgrad/seed_${SEED}/grad_conflicts.csv" \
    "HS+LCGR+RPW=${OUT_BASE}/e1_kolektor_sdd2_hard_sharing_lcgr_rpw/seed_${SEED}/grad_conflicts.csv" \
    "FODA+Equal=${OUT_BASE}/e1_kolektor_sdd2_foda_equal/seed_${SEED}/grad_conflicts.csv" \
    "DC-MTNet=${OUT_BASE}/e1_kolektor_sdd2_dc_mtnet/seed_${SEED}/grad_conflicts.csv" \
  --data-root "${KSD_ROOT}" \
  --output-dir "${OUT_BASE}/wave1_diagnostics_kolektor_sdd2"

echo "[Wave1] Aggregating Wave 1 Summary, Delta_m & Sample-Level Statistics..."
python3 aggregate_results.py --outputs-dir "${OUT_BASE}" --save-dir "${OUT_BASE}/summary_wave1" --seeds "${SEED}"
echo "[Wave1] COMPLETED. Check ${OUT_BASE}/summary_wave1/paper_table.md"

#!/usr/bin/env bash
# Wave 2 (Full SCI Q1 Publication Matrix): 3-Seed E1-E7 with Skip-if-Done, Auto-Resume, and Per-Block Aggregation
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/../.." && pwd)"
cd "${REPO_ROOT}"

DATA_ROOT="${DATA_ROOT:-/home/featurize/data}"
OUT_BASE="${OUT_BASE:-outputs}"
SEEDS=(42 3407 2026)
INCLUDE_PCB="${INCLUDE_PCB:-0}"

run_train_guarded() {
  local exp_name="$1"
  local cfg_path="$2"
  local ds_cfg="$3"
  local ds_root="$4"
  local seed="$5"
  shift 5
  local run_dir="${OUT_BASE}/${exp_name}/seed_${seed}"

  if [[ -f "${run_dir}/test_summary.json" ]]; then
    echo "[Wave2] SKIP-IF-DONE: ${run_dir}/test_summary.json"
    return 0
  fi

  local resume_args=()
  local extra_args=()
  if [[ -f "${run_dir}/last.pth" ]]; then
    echo "[Wave2] AUTO-RESUME: ${run_dir}/last.pth"
    resume_args=(--resume "${run_dir}/last.pth")
    # Filter out --init-from / --init-skip-heads when resuming to avoid mutual-exclusion ValueError
    while [[ $# -gt 0 ]]; do
      case "$1" in
        --init-from)
          shift 2
          ;;
        --init-from=*)
          shift 1
          ;;
        --init-skip-heads)
          shift 1
          ;;
        *)
          extra_args+=("$1")
          shift 1
          ;;
      esac
    done
  else
    extra_args=("$@")
  fi

  local ds_args=()
  if [[ -n "${ds_cfg}" ]]; then
    ds_args=(--dataset-config "${ds_cfg}")
  fi

  python3 train.py \
    --config "${cfg_path}" \
    ${ds_args[@]+"${ds_args[@]}"} \
    --data-root "${ds_root}" \
    --output-dir "${run_dir}" \
    --override "experiment.name=${exp_name}" "train.seed=${seed}" \
    ${resume_args[@]+"${resume_args[@]}"} \
    ${extra_args[@]+"${extra_args[@]}"}
}

refresh_summary() {
  local tag="$1"
  echo "[Wave2] Refreshing multi-seed aggregated tables after ${tag}..."
  python3 aggregate_results.py --outputs-dir "${OUT_BASE}" --save-dir "${OUT_BASE}/summary" --seeds "${SEEDS[@]}"
}

# ==============================================================================
# BLOCK E1: Main SOTA Comparison (4 Core Datasets + Optional PKU-Market-PCB) & 4 Backbones
# ==============================================================================
declare -A DS_YAML=(
  ["neu_seg"]="configs/datasets/neu_seg.yaml"
  ["kolektor_sdd2"]="configs/datasets/kolektor_sdd2.yaml"
  ["magnetic_tile"]="configs/datasets/magnetic_tile.yaml"
  ["severstal"]="configs/datasets/severstal.yaml"
)
declare -A DS_FOLDER=(
  ["neu_seg"]="NEU-Seg"
  ["kolektor_sdd2"]="KolektorSDD2"
  ["magnetic_tile"]="Magnetic-Tile"
  ["severstal"]="severstal-steel-defect-detection"
)

CORE_DATASETS=("neu_seg" "kolektor_sdd2" "magnetic_tile" "severstal")
E1_BASELINES=(
  "stl_cls:configs/experiments/e1_stl_cls.yaml"
  "stl_seg:configs/experiments/e1_stl_seg.yaml"
  "stl_det:configs/experiments/e1_stl_det.yaml"
  "hard_sharing:configs/experiments/e1_mtl_hard_sharing.yaml"
  "cross_stitch:configs/experiments/e1_mtl_cross_stitch.yaml"
  "mtan:configs/experiments/e1_mtl_mtan.yaml"
  "residual_adapters:configs/experiments/e1_mtl_residual_adapters.yaml"
  "polyhistor:configs/experiments/e1_mtl_polyhistor.yaml"
  "opt_uw:configs/experiments/e1_opt_uw.yaml"
  "opt_dwa:configs/experiments/e1_opt_dwa.yaml"
  "opt_gradnorm:configs/experiments/e1_opt_gradnorm.yaml"
  "opt_pcgrad:configs/experiments/e1_opt_pcgrad.yaml"
  "opt_cagrad:configs/experiments/e1_opt_cagrad.yaml"
)

for ds in "${CORE_DATASETS[@]}"; do
  ds_cfg="${DS_YAML[${ds}]}"
  ds_root="${DATA_ROOT}/${DS_FOLDER[${ds}]}"
  for seed in "${SEEDS[@]}"; do
    for pair in "${E1_BASELINES[@]}"; do
      tag="${pair%%:*}"
      cfg="${pair#*:}"
      # Keep effective BS=16 for 3x-backbone Cross-Stitch to prevent 24GB VRAM OOM
      cs_ov=()
      if [[ "${tag}" == "cross_stitch" ]]; then
        case "${ds}" in
          neu_seg|magnetic_tile)
            cs_ov=(--override "train.batch_size=8" "train.grad_accum_steps=2")
            ;;
          kolektor_sdd2)
            cs_ov=(--override "train.batch_size=4" "train.grad_accum_steps=4")
            ;;
          severstal)
            cs_ov=(--override "train.batch_size=2" "train.grad_accum_steps=8")
            ;;
        esac
      fi
      run_train_guarded "e1_${ds}_${tag}" "${cfg}" "${ds_cfg}" "${ds_root}" "${seed}" \
        ${cs_ov[@]+"${cs_ov[@]}"}
    done
    # Zero-training hard baseline: STL-Seg + morphological Mask->Cls/Det post-processing
    seg_dir="${OUT_BASE}/e1_${ds}_stl_seg/seed_${seed}"
    if [[ -f "${seg_dir}/best.pth" ]] && [[ -f "${seg_dir}/config_resolved.yaml" ]] && [[ ! -f "${seg_dir}/seg_postproc_summary.json" ]]; then
      python3 eval.py \
        --config "${seg_dir}/config_resolved.yaml" \
        --checkpoint "${seg_dir}/best.pth" \
        --data-root "${ds_root}" \
        --output-dir "${seg_dir}" \
        --seg-postproc-eval
    fi
    run_train_guarded "e1_${ds}_dc_mtnet" "configs/experiments/e1_${ds}_dc_mtnet.yaml" "" "${ds_root}" "${seed}"
  done
  refresh_summary "E1_${ds}"
done

# Cross-Backbone Generalization on NEU-Seg (Swin-Tiny, ResNet34, MobileNetV3-Large)
# Includes same-backbone STL (cls/seg/det) & Hard-Sharing baselines so aggregate_results.py computes exact Delta_m
NEU_ROOT="${DATA_ROOT}/NEU-Seg"
for bb_spec in \
  "swin_tiny:swin_tiny:configs/experiments/e1_backbone_swin_tiny.yaml:" \
  "resnet34:resnet34:configs/experiments/e1_backbone_resnet34.yaml:" \
  "mobilenet_v3:mobilenet_v3_large:configs/experiments/e1_backbone_mobilenet_v3.yaml:model.adapter.rank=16"; do
  IFS=":" read -r bb_tag bb_name dc_cfg rank_ov <<< "${bb_spec}"
  bb_ov=("model.backbone=${bb_name}")
  if [[ -n "${rank_ov}" ]]; then
    bb_ov+=("${rank_ov}")
  fi
  for seed in "${SEEDS[@]}"; do
    run_train_guarded "e1_neu_seg_${bb_tag}_stl_cls"      "configs/experiments/e1_stl_cls.yaml"          "" "${NEU_ROOT}" "${seed}" --override "${bb_ov[@]}"
    run_train_guarded "e1_neu_seg_${bb_tag}_stl_seg"      "configs/experiments/e1_stl_seg.yaml"          "" "${NEU_ROOT}" "${seed}" --override "${bb_ov[@]}"
    run_train_guarded "e1_neu_seg_${bb_tag}_stl_det"      "configs/experiments/e1_stl_det.yaml"          "" "${NEU_ROOT}" "${seed}" --override "${bb_ov[@]}"
    run_train_guarded "e1_neu_seg_${bb_tag}_hard_sharing" "configs/experiments/e1_mtl_hard_sharing.yaml" "" "${NEU_ROOT}" "${seed}" --override "${bb_ov[@]}"
    run_train_guarded "e1_backbone_${bb_tag}"             "${dc_cfg}"                                    "" "${NEU_ROOT}" "${seed}"
  done
done

if [[ "${INCLUDE_PCB}" == "1" ]]; then
  PCB_ROOT="${DATA_ROOT}/PKU-Market-PCB"
  PCB_DS="configs/datasets/pku_pcb.yaml"
  for seed in "${SEEDS[@]}"; do
    run_train_guarded "e1_pku_pcb_stl_cls"      "configs/experiments/e1_stl_cls.yaml"          "${PCB_DS}" "${PCB_ROOT}" "${seed}"
    run_train_guarded "e1_pku_pcb_stl_det"      "configs/experiments/e1_stl_det.yaml"          "${PCB_DS}" "${PCB_ROOT}" "${seed}"
    run_train_guarded "e1_pku_pcb_hard_sharing" "configs/experiments/e1_mtl_hard_sharing.yaml" "${PCB_DS}" "${PCB_ROOT}" "${seed}"
    run_train_guarded "e1_pku_pcb_dc_mtnet"     "configs/experiments/e1_pku_pcb_dc_mtnet.yaml" ""          "${PCB_ROOT}" "${seed}"
  done
fi
refresh_summary "E1_ALL"

# ==============================================================================
# BLOCK E2: Fine-Grained Ablations, Mask-Guided Prior, Attention Replacements & Task Subsets
# ==============================================================================
E2_CONFIGS=(
  "e2_ablation_no_haar"
  "e2_ablation_no_strip"
  "e2_ablation_no_orth"
  "e2_ablation_no_gcti"
  "e2_ablation_no_lcgr"
  "e2_ablation_no_mps"
  "e2_ablation_no_udw"
  "e2_ablation_mask_guided_assign"
  "e2_attn_se"
  "e2_attn_eca"
  "e2_attn_cbam"
  "e2_attn_ca"
  "e2_attn_simam"
  "e2_tasks_cls_seg"
  "e2_tasks_cls_det"
  "e2_tasks_seg_det"
)
for exp in "${E2_CONFIGS[@]}"; do
  for seed in "${SEEDS[@]}"; do
    run_train_guarded "${exp}" "configs/experiments/${exp}.yaml" "" "${NEU_ROOT}" "${seed}"
  done
done

# Hyperparameter sensitivity sweep (seed 42; extend seeds as needed)
for r in 8 16 64; do
  run_train_guarded "e2_sens_rank_${r}" "configs/experiments/e1_neu_seg_dc_mtnet.yaml" "" "${NEU_ROOT}" 42 \
    --override "model.adapter.rank=${r}"
done
for tau in -0.05 -0.1 -0.2; do
  run_train_guarded "e2_sens_tau_${tau}" "configs/experiments/e1_neu_seg_dc_mtnet.yaml" "" "${NEU_ROOT}" 42 \
    --override "optim.grad_rectifier.conflict_thresh=${tau}"
done
for lam in 0.01 0.1 0.2; do
  run_train_guarded "e2_sens_orth_${lam}" "configs/experiments/e1_neu_seg_dc_mtnet.yaml" "" "${NEU_ROOT}" 42 \
    --override "model.adapter.orth_weight=${lam}"
done
refresh_summary "E2"

# ==============================================================================
# BLOCK E3 & E7: Mechanism Diagnostics, 6-Panel Visuals & Top-20 Failure Cases
# ==============================================================================
for ds in "neu_seg" "kolektor_sdd2" "magnetic_tile"; do
  ds_cfg="${DS_YAML[${ds}]}"
  ds_root="${DATA_ROOT}/${DS_FOLDER[${ds}]}"
  diag_dir="${OUT_BASE}/diagnostics_${ds}"
  if [[ ! -f "${diag_dir}/diagnostics_manifest.json" ]]; then
    python3 diagnose.py \
      --config "configs/experiments/e1_${ds}_dc_mtnet.yaml" \
      --checkpoint "${OUT_BASE}/e1_${ds}_dc_mtnet/seed_42/best.pth" \
      --baseline-config "configs/experiments/e1_mtl_hard_sharing.yaml" \
      --baseline-checkpoint "${OUT_BASE}/e1_${ds}_hard_sharing/seed_42/best.pth" \
      --dataset-config "${ds_cfg}" \
      --grad-csv \
        "Hard-Sharing=${OUT_BASE}/e1_${ds}_hard_sharing/seed_42/grad_conflicts.csv" \
        "PCGrad=${OUT_BASE}/e1_${ds}_opt_pcgrad/seed_42/grad_conflicts.csv" \
        "DC-MTNet=${OUT_BASE}/e1_${ds}_dc_mtnet/seed_42/grad_conflicts.csv" \
      --data-root "${ds_root}" \
      --output-dir "${diag_dir}"
  fi
done

# ==============================================================================
# BLOCK E4: Industrial-C Pure-Inference Corruption Robustness (5 x 5 -> mRR)
# ==============================================================================
for ds in "neu_seg" "kolektor_sdd2" "magnetic_tile"; do
  ds_root="${DATA_ROOT}/${DS_FOLDER[${ds}]}"
  for tag in "stl_cls" "hard_sharing" "mtan" "opt_pcgrad" "dc_mtnet"; do
    exp_name="e1_${ds}_${tag}"
    for seed in "${SEEDS[@]}"; do
      run_dir="${OUT_BASE}/${exp_name}/seed_${seed}"
      resolved_cfg="${run_dir}/config_resolved.yaml"
      if [[ -f "${run_dir}/best.pth" ]] && [[ -f "${resolved_cfg}" ]] && [[ ! -f "${run_dir}/industrial_c_summary.json" ]]; then
        python3 eval.py \
          --config "${resolved_cfg}" \
          --checkpoint "${run_dir}/best.pth" \
          --data-root "${ds_root}" \
          --output-dir "${run_dir}" \
          --industrial-c \
          --no-overwrite-summary
      fi
    done
  done
done

# ==============================================================================
# BLOCK E5: Few-Shot (10/25/50%) & Cross-Domain Transfer (Severstal -> NEU-Seg)
# ==============================================================================
for pct in 10 25 50; do
  for seed in "${SEEDS[@]}"; do
    run_train_guarded "e5_fewshot${pct}_neu_seg" "configs/experiments/e5_fewshot${pct}_neu_seg.yaml" "" "${NEU_ROOT}" "${seed}"
    run_train_guarded "e5_fewshot${pct}_kolektor_sdd2" "configs/experiments/e5_fewshot${pct}_kolektor_sdd2.yaml" "" "${DATA_ROOT}/KolektorSDD2" "${seed}"
  done
done

for seed in "${SEEDS[@]}"; do
  src_ckpt="${OUT_BASE}/e1_severstal_dc_mtnet/seed_${seed}/best.pth"
  if [[ -f "${src_ckpt}" ]]; then
    run_train_guarded "e5_cross_domain_severstal_to_neu_seg" \
      "configs/experiments/e5_cross_domain_severstal_to_neu_seg.yaml" "" "${NEU_ROOT}" "${seed}" \
      --init-from "${src_ckpt}"
  fi
done
refresh_summary "E5"

# ==============================================================================
# BLOCK E6: Inference Efficiency & Edge Deployment Benchmark (fvcore FLOPs, VRAM, FPS)
# ==============================================================================
PROF_DIR="${OUT_BASE}/efficiency_profiles"
mkdir -p "${PROF_DIR}"
for cfg_tag in \
  "dc_mtnet_convnext:configs/experiments/e1_neu_seg_dc_mtnet.yaml" \
  "dc_mtnet_swin:configs/experiments/e1_backbone_swin_tiny.yaml" \
  "dc_mtnet_resnet34:configs/experiments/e1_backbone_resnet34.yaml" \
  "dc_mtnet_mobilenet:configs/experiments/e1_backbone_mobilenet_v3.yaml" \
  "stl_cls:configs/experiments/e1_stl_cls.yaml" \
  "stl_seg:configs/experiments/e1_stl_seg.yaml" \
  "stl_det:configs/experiments/e1_stl_det.yaml" \
  "hard_sharing:configs/experiments/e1_mtl_hard_sharing.yaml" \
  "mtan:configs/experiments/e1_mtl_mtan.yaml" \
  "cross_stitch:configs/experiments/e1_mtl_cross_stitch.yaml"; do
  tag="${cfg_tag%%:*}"
  cfg="${cfg_tag#*:}"
  out_sub="${PROF_DIR}/${tag}"
  if [[ ! -f "${out_sub}/efficiency_profile.json" ]]; then
    python3 eval.py \
      --config "${cfg}" \
      --output-dir "${out_sub}" \
      --override "model.pretrained=false" \
      --profile-only --profile-size 256 256 --profile-warmup 50 --profile-iters 200
  fi
done

# Extra multi-aspect-ratio resolution profiles for DC-MTNet (KolektorSDD2 512x256 & Severstal 256x1024)
for res_spec in \
  "dc_mtnet_convnext_512x256:configs/experiments/e1_kolektor_sdd2_dc_mtnet.yaml:512:256" \
  "dc_mtnet_convnext_256x1024:configs/experiments/e1_severstal_dc_mtnet.yaml:256:1024"; do
  IFS=":" read -r tag cfg prof_h prof_w <<< "${res_spec}"
  out_sub="${PROF_DIR}/${tag}"
  if [[ ! -f "${out_sub}/efficiency_profile.json" ]]; then
    python3 eval.py \
      --config "${cfg}" \
      --output-dir "${out_sub}" \
      --override "model.pretrained=false" \
      --profile-only --profile-size "${prof_h}" "${prof_w}" --profile-warmup 50 --profile-iters 200
  fi
done

refresh_summary "WAVE2_FINAL"
echo "[Wave2] ALL E1-E7 BLOCKS COMPLETED. Final tables in ${OUT_BASE}/summary/"

# DC-MTNet: Decoupled & Conflict-Aware Multi-Task Network for Industrial Surface Defect Perception

面向工业表面缺陷多任务视觉感知（图像级分类 + 像素级语义分割 + 轻量无锚点目标检测）的解耦与冲突感知多任务网络工程仓库。本仓库对标工业视觉与模式识别领域 SCI 一区期刊（*IEEE TII*、*IEEE TIM*、*IEEE TCSVT*、*Pattern Recognition*、*MSSP*）的工程与实验复现标准从零搭建。

> **架构与实验总设计文档请先阅读**：[`DESIGN.md`](./DESIGN.md)

---

## 核心创新概览（与硕士文献综述定稿完全对齐）

1. **架构层创新 — 三任务非对称 FODA 频域-方向感知轻量解耦适配器（Frequency-Orientation Decoupled Adapter）**
   - 共享现代多尺度主干（可插拔支持 `ConvNeXt-Tiny`、`Swin-Tiny`、`ResNet34`、`MobileNetV3-Large`），在 Stage 1–4 挂载通道容量钳位（$|\mathcal{T}| r_s \le C_s$）的低秩瓶颈任务专属适配器（3 任务 + GCTI 总新增参数严格控制在主干的 **5% 以内**：`ConvNeXt-Tiny 1.43%`、`Swin-Tiny 1.44%`、`ResNet34 1.33%`、`MobileNetV3-Large@r16 4.40%`），配合全 4 阶段融合 `ClsHead` 确保 Stage 1–4 全参数有效反向传播。
   - **三任务物理结构特化**：`cls` 支路采用 `SemanticAwareAdapter` 强化低频全局语义与通道重标定；`seg` 支路采用 `FODASegAdapter` 融合**无参可微 2D Haar 小波高频提取（DWT/IDWT）**与**多尺度局部深度卷积**聚焦精细边界；`det` 支路采用 `FODADetAdapter` 融合**大核条带深度卷积（Strip DWConv）**与**轴向坐标位置池化**捕捉细长划痕跨度与实例中心。
   - 引入**跨任务互正交 + 任务内满秩列正交正则化**（$\mathcal{L}_{\text{orth}}$，按 $r_s$ 归一化并引入 $\|\tilde{W}_{\text{up},t}^\top \tilde{W}_{\text{up},t} - I_{r_s}\|_F^2$ 封堵 1D 秩坍缩，仅作用于适配器 `W_up`、对共享骨干零梯度污染）与**低秩轻量门控跨任务交互模块**（GCTI）。

2. **优化层创新 — 分层冲突感知梯度矫正（LCGR）与相对进度动态加权（RPW）**
   - 按骨干 Stage 1–4 独立度量共享参数上的任务梯度余弦相似度，完整记录各层冲突率与余弦曲线；仅在显著冲突阶段触发法平面投影并施加**幅值保持缩放（Magnitude-Preserving Scaling）**，原生支持 `grad_accum_steps` 与近零/非有限梯度安全防护。
   - **相对进度动态加权（RPW）**：在无溢出优化器更新边界按同分布采样锚定各任务前 8 个有效步初始损失 $\bar{\mathcal{L}}_t^{(0)}$（全负检测窗口仅跳过 `det`，保留 `cls`/`seg` 全分布统计），按归一化剩余损失 EMA $d_t(e)=\text{EMA}(\bar{\mathcal{L}}_t^{\text{valid}}(e-1)/\bar{\mathcal{L}}_t^{(0)})$ 钳位重归一化生成权重 $w_t(e) \in [0.25, 2.0]$，天然抑制先饱和的分类过拟合任务、向收敛较慢的分割/检测倾斜；配合样本权重解耦平滑的 `ClassificationLoss`、全负 Batch 防 `NaN` 的 `Focal + SoftDice` 与中心度加权 / `_ema_num_pos` 稳态 `FCOSDetectionLoss`。

---

## 项目目录结构

```text
DC-MTNet/
├── DESIGN.md                  # 详尽架构设计、张量维度、形态学派框规则与 E1-E7 实验矩阵
├── README.md                  # 项目概览、本地测试与 Featurize 上云实操手册
├── requirements.txt           # 跨平台依赖清单
├── train.py                   # 统一训练 CLI（支持 --override / --dataset-config / --resume / --init-from / --dry-run）
├── eval.py                    # 统一评测 CLI（标准测试 / --seg-postproc-eval / E4 --industrial-c / E6 --profile fvcore）
├── diagnose.py                # E3/E7 机理诊断 CLI（梯度冲突曲线 / 4阶段同口径 CKA / 6联图 / Top-20 Failure Cases）
├── aggregate_results.py       # 多种子汇总 CLI（Mean±Std / 同骨干 STL Delta_m / 样本级 Wilcoxon+McNemar+Bootstrap 95% CI / --min-seeds / CSV+MD+LaTeX）
├── configs/
│   ├── train_defaults.yaml    # 共享训练/优化/AMP 默认配置
│   ├── datasets/              # 5 个工业数据集配置（NEU-Seg / MT / KolektorSDD2 / Severstal / PKU-Market-PCB）
│   ├── models/                # 4 大骨干模型配置（ConvNeXt / Swin / ResNet34 / MobileNetV3）
│   └── experiments/           # 完整 E1–E7 实验矩阵 YAML（全部基于 _base_ 继承，零悬空配置）
├── data/
│   ├── splits/                # 排序后固定种子分层抽样 JSON（含 10/25/50% 少样本子集，跨机器 100% 一致）
│   ├── datasets.py            # 统一多任务 Dataset（Mask → 图像标签 + 连通域检测框）
│   ├── mask_to_box.py         # 连通域形态学过滤与紧致外接框派生
│   └── corruptions.py         # Industrial-C 5类×5级工业退化纯推理评测管线
├── models/
│   ├── backbones/             # ConvNeXt-Tiny / Swin-Tiny / ResNet34 / MobileNetV3-Large 统一接口
│   ├── adapters/              # FODA (2D Haar DWT + Strip DWConv) / L_orth / GCTI
│   ├── heads/                 # ClsHead / SegFPNHead / FCOSLiteHead（含 E1 公平性开关）
│   ├── baselines/             # Hard-Sharing / Cross-Stitch / MTAN / Residual Adapters / Polyhistor / SE/ECA/CBAM/CA/SimAM
│   └── mtl_net.py             # YAML 驱动的顶层多任务封装网络
├── losses/                    # ClassificationLoss / SegmentationLoss / FCOSDetectionLoss / MultiTaskLossBundle
├── optim/                     # LCGR / PCGrad / CAGrad / RPW / Equal / UW / DWA / GradNorm
├── metrics/                   # 分类 / 分割（fg_iou 防背景虚高）/ 检测（静默 pycocotools）/ Delta_m / 统计检验
├── engine/                    # AMP Trainer（无损 --resume）/ Evaluator / DiagnosticsEngine
├── utils/                     # 确定性种子 / pathlib 配置加载 / fvcore 效率测速
├── scripts/
│   ├── generate_splits.py     # 5 数据集确定性划分 JSON 生成脚本
│   ├── verify_cloud_data.py   # 云端解压目录与 data/splits/*.json 100% 路径可达性校验
│   └── featurize/             # setup_env.sh / prepare_data.sh / run_wave1_validate.sh / run_wave2_full.sh
├── tests/                     # Phase 1–4 全量单元测试与本地 RTX 3050 Ti AMP Dry-Run
└── outputs/                   # 实验日志、权重、TensorBoard 与汇总表（Git 忽略）
```

---

## 一、本地 Windows（RTX 3050 Ti）开发与验收命令

> **算力分工边界**：本地 Windows 仅执行代码开发、单元测试与 `--dry-run` 合成张量验通，**不执行正式训练**。

```bash
# 1. 运行全量单元测试（覆盖 Phase 1-4 全部模块、48 份 E1-E7 YAML 零悬空校验与 CLI 闭环）
python -m unittest discover -s tests -v

# 2. 单条 CLI 极速 Dry-Run 验通（合成数据 1 Epoch，无需真实数据集 I/O）
python train.py --config configs/experiments/e1_neu_seg_dc_mtnet.yaml --dry-run --override model.backbone=mobilenet_v3_large model.adapter.rank=16
```

---

## 二、Featurize Linux 云端 GPU 实操手册

### 第 1 步：拉取仓库与配置云端环境

```bash
cd /home/featurize/work
git clone <your-repo-url> DC-MTNet
cd DC-MTNet

# 自动安装依赖，并强制校验 CUDA、官方 pycocotools 后端与 fvcore FLOPs 可用性
bash scripts/featurize/setup_env.sh
```

### 第 2 步：解压 5 个数据集并校验路径 100% 可达

将 5 个原始压缩包（`NEU-Seg.zip`、`Magnetic-Tile.zip`、`KolektorSDD2.zip`、`severstal-steel-defect-detection.zip`、`PKU-Market-PCB.zip`）上传或挂载至 `/home/featurize/data`（或通过 `--zip-dir` 指定路径）：

```bash
# 幂等解压至 /home/featurize/data/<Dataset>/ 并核对 data/splits/*.json 中全部文件路径 100% 存在
bash scripts/featurize/prepare_data.sh --zip-dir /home/featurize/data --data-root /home/featurize/data
```

### 第 3 步：低成本 Wave 1 快验波（NEU-Seg + KolektorSDD2，单种子 42）

```bash
# 跑通 STL(cls/seg/det) + STL-Seg后处理(->Cls/Det) + 2x2因子对照 + E3 机理诊断 + 样本级统计汇总表（含 Delta_m）
bash scripts/featurize/run_wave1_validate.sh
```
运行完成后查看 `outputs/summary_wave1/paper_table.md` 与 `outputs/wave1_diagnostics_neu_seg/` 下的梯度冲突曲线、CKA 矩阵和 6 联可视化图；确认 $\Delta_m > 0$ 与机理曲线符合预期后启动 Wave 2。

### 第 4 步：全量冲刊 Wave 2（3 种子 E1–E7，自动续训与断点跳过）

```bash
# 内置 Skip-if-Done（自动复用 Wave 1 已完成产物）与 Auto-Resume（存在 last.pth 自动续训）
# 如需纳入第 5 可选数据集 PKU-Market-PCB，附加 INCLUDE_PCB=1
INCLUDE_PCB=1 bash scripts/featurize/run_wave2_full.sh
```

### 第 5 步：常用单命令速查（评测 / 迁移 / 诊断 / 汇总）

```bash
# 1. 指定种子与数据根目录单跑任意实验（支持 --dataset-config 一键切换数据集）
python train.py \
  --config configs/experiments/e1_opt_pcgrad.yaml \
  --dataset-config configs/datasets/kolektor_sdd2.yaml \
  --data-root /home/featurize/data/KolektorSDD2 \
  --override experiment.name=e1_kolektor_sdd2_opt_pcgrad train.seed=3407

# 2. 断点无损续训（恢复模型、优化器、调度器、GradScaler、RPW 锚点/同分布状态、DataLoader 洗牌与 LCGR RNG）
python train.py --config outputs/<exp>/seed_42/config_resolved.yaml --resume outputs/<exp>/seed_42/last.pth

# 3. E5 跨域迁移（Severstal -> NEU-Seg，自动跳过类别数不匹配的任务头层）
python train.py \
  --config configs/experiments/e5_cross_domain_severstal_to_neu_seg.yaml \
  --init-from outputs/e1_severstal_dc_mtnet/seed_42/best.pth \
  --data-root /home/featurize/data/NEU-Seg

# 4. E4 Industrial-C 5x5 退化评测 + E6 fvcore 效率测速
python eval.py \
  --config outputs/e1_neu_seg_dc_mtnet/seed_42/config_resolved.yaml \
  --checkpoint outputs/e1_neu_seg_dc_mtnet/seed_42/best.pth \
  --data-root /home/featurize/data/NEU-Seg \
  --industrial-c --profile

# 5. E3/E7 机理诊断（Stage 1-4 冲突曲线 / CKA / 6联图 / Top-20 Failure Cases）
python diagnose.py \
  --config configs/experiments/e1_neu_seg_dc_mtnet.yaml \
  --checkpoint outputs/e1_neu_seg_dc_mtnet/seed_42/best.pth \
  --baseline-config configs/experiments/e1_mtl_hard_sharing.yaml \
  --baseline-checkpoint outputs/e1_neu_seg_hard_sharing/seed_42/best.pth \
  --grad-csv Hard-Sharing=outputs/e1_neu_seg_hard_sharing/seed_42/grad_conflicts.csv \
             PCGrad=outputs/e1_neu_seg_opt_pcgrad/seed_42/grad_conflicts.csv \
             DC-MTNet=outputs/e1_neu_seg_dc_mtnet/seed_42/grad_conflicts.csv \
  --data-root /home/featurize/data/NEU-Seg

# 6. 多随机种子自动汇总（导出 JSON / CSV / Markdown / booktabs LaTeX；Wave 2 可加 --min-seeds 3 过滤单种子摸底行）
python aggregate_results.py --outputs-dir outputs --save-dir outputs/summary --seeds 42 3407 2026
```

---

## 开发里程碑

- [x] **Phase 0**：对齐文献综述定稿，完成项目骨架与 [`DESIGN.md`](./DESIGN.md) 设计规范
- [x] **Phase 1**：统一数据管线（5 数据集真实压缩包只读核验、形态学派框、11 份固定划分 JSON、Industrial-C 与单元测试）
- [x] **Phase 2**：四大骨干接口 + FODA 适配器（2D Haar DWT + Strip DWConv + $W_{\text{up}}$ 通道子空间正交 + GCTI）+ 三任务解码头 + RTX 3050 Ti AMP Dry-Run
- [x] **Phase 3**：三任务不平衡感知损失（含全无缺陷 Batch 防护）+ 分层冲突梯度矫正（LCGR，支持 `grad_accum_steps`）+ 动态任务加权（RPW / Equal / UW / DWA / GradNorm）+ SOTA 架构/注意力/优化基线库 + 全指标/统计检验 + 无损 `--resume` AMP 训练/评测/机理诊断引擎
- [x] **Phase 4**：`fg_iou` 选模加固与 `det_eval_backend` 留痕 + 4 大标准化 CLI（`train.py`/`eval.py`/`diagnose.py`/`aggregate_results.py`）+ 48 份 `E1–E7` 零悬空 YAML 矩阵 + Featurize 云端一键部署/波次执行脚本与端到端闭环验收
- [x] **Phase 5**：SCI 一区审稿硬伤全面加固（三任务非对称 FODA + 通道钳位与类内正交 $\mathcal{L}_{\text{orth}}$ + 全 4 阶段 `ClsHead` + 同分布 `RPW` + 解耦平滑 `ClassificationLoss` + `_ema_num_pos` `FCOSDetectionLoss` + 同口径 CKA + 零训练 `STL-Seg+后处理` 硬基线 + 样本级 Wilcoxon/McNemar/Bootstrap 95% CI + 无损 DataLoader 洗牌续训）

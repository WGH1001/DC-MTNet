# DC-MTNet: Decoupled & Conflict-Aware Multi-Task Network for Industrial Surface Defect Perception

面向工业表面缺陷多任务视觉感知（图像级分类 + 像素级语义分割 + 轻量无锚点目标检测）的解耦与冲突感知多任务网络工程仓库。本仓库对标工业视觉与模式识别领域 SCI 一区期刊（*IEEE TII*、*IEEE TIM*、*IEEE TCSVT*、*Pattern Recognition*、*MSSP*）的工程与实验复现标准从零搭建。

> **架构与实验总设计文档请先阅读**：[`DESIGN.md`](./DESIGN.md)

---

## 核心创新概览（与硕士文献综述定稿完全对齐）

1. **架构层创新 — FODA 频域-方向感知轻量任务解耦适配器（Frequency-Orientation Decoupled Adapter）**
   - 共享现代多尺度主干（可插拔支持 `ConvNeXt-Tiny`、`Swin-Tiny`、`ResNet34`、`MobileNetV3-Large`），在 Stage 1–4 挂载低秩瓶颈任务专属适配器（3 任务总新增参数严格控制在主干的 **5% 以内**）。
   - **非对称双域物理特化**：分类支路强化低频全局语义聚合与通道重标定；分割/检测支路融合**无参可微 2D Haar 小波高频提取（DWT/IDWT）**与**水平/垂直大核条带深度卷积（Strip Depthwise Conv）**，定向捕捉细长划痕与低对比度微裂纹。
   - 引入**跨任务通道子空间权重正交正则化**（$\mathcal{L}_{\text{orth}}=\| \tilde{W}_{\text{up},i}^\top \tilde{W}_{\text{up},j}\|_F^2$，仅作用于适配器不干扰共享骨干）与**低秩轻量门控跨任务交互模块**（GCTI），实现“通道子空间正交、空间聚焦一致、互补按需放行”。

2. **优化层创新 — 分层冲突感知梯度矫正与不确定性-难易度动态加权**
   - 按骨干 Stage 1–4 独立度量共享参数上的任务梯度余弦相似度，完整记录各层冲突率与余弦曲线。
   - 仅在显著冲突阶段（$\cos\theta_{ij}^{(s)} < \tau$）触发梯度投影，并施加**幅值保持缩放（Magnitude-Preserving Scaling）**防止梯度萎缩。
   - 融合**同方差不确定性加权**与**相对收敛速率/难易度动态调制**，配合任务内部不平衡感知损失（`Focal + Dice`、`Focal + CIoU + Center-ness`），有效缓解异构任务间的梯度冲突与负迁移。

---

## 项目目录结构

```text
DC-MTNet/
├── DESIGN.md                  # 详尽架构设计、张量维度、形态学派框规则与 7 大实验矩阵
├── README.md                  # 项目概览与快速启动说明
├── requirements.txt           # 跨平台依赖清单
├── configs/
│   ├── datasets/              # 5 个工业数据集配置（NEU-Seg / MT / KolektorSDD2 / Severstal / PKU-Market-PCB）
│   ├── models/                # 骨干、FODA、基线架构配置
│   └── experiments/           # 7 大实验矩阵的完整 YAML 配置
├── data/
│   ├── splits/                # 排序后固定种子分层抽样 JSON（跨机器 100% 一致，零泄露）
│   ├── datasets.py            # 统一多任务 Dataset（Mask → 图像标签 + 连通域检测框）
│   ├── mask_to_box.py         # 连通域形态学过滤与紧致外接框派生
│   └── corruptions.py         # Industrial-C 5类×5级工业退化纯推理评测管线
├── models/
│   ├── backbones/             # ConvNeXt-Tiny / Swin-Tiny / ResNet34 / MobileNetV3-Large 统一接口
│   ├── adapters/              # FODA (2D Haar DWT + Strip DWConv) / L_orth / GCTI
│   ├── heads/                 # ClsHead / SegFPNHead / FCOSLiteHead
│   ├── baselines/             # Hard-Sharing / Cross-Stitch / MTAN / Polyhistor-style / 注意力替换
│   └── mtl_net.py             # YAML 驱动的顶层多任务封装网络
├── losses/                    # Focal / SoftDice / CIoU / Center-ness / L_orth
├── optim/                     # LayerwiseGradRectifier / UncertaintyDifficultyWeighter / PCGrad / CAGrad / GradNorm / DWA
├── metrics/                   # 分类(Acc/Macro-F1/AUC)、分割(mIoU/Dice)、检测(mAP50/mAP50:95)、统计检验
├── engine/                    # AMP Trainer（断点续训）、Evaluator、Diagnostics（梯度冲突/CKA/Grad-CAM/Failure Cases）
├── utils/                     # 确定性随机种子、跨平台 pathlib 配置加载、效率测速（Params/FLOPs/FPS）
├── scripts/
│   └── featurize/             # Featurize 云端一键环境配置、数据划分生成与批量实验启动脚本
├── tests/                     # 本地 RTX 3050 Ti / CPU 1-batch 虚拟张量 Dry-Run 单元测试
└── outputs/                   # 实验日志、权重、TensorBoard 与诊断图表（Git 忽略）
```

---

## 开发与算力分工规范

- **本地 Windows（RTX 3050 Ti）**：仅用于代码开发、结构校验与 `pytest` 1-batch 虚拟张量（CPU/GPU）Dry-Run 单元测试，**不执行正式训练**。
- **Featurize Linux 云端 GPU**：执行全部正式训练、多随机种子重复实验、Industrial-C 退化评测与机理诊断可视化。
  - 云端数据集根目录：`/home/featurize/data`（通过 YAML `data.root` 或命令行 `--data-root` 注入）
  - 云端工作目录：`/home/featurize/work/DC-MTNet`

---

## 开发里程碑

- [x] **Phase 0**：对齐文献综述定稿，完成项目骨架与 [`DESIGN.md`](./DESIGN.md) 设计规范
- [x] **Phase 1**：统一数据管线（`utils/seed.py`、`utils/config.py`、`data/mask_to_box.py`、`data/parsers.py`、`scripts/generate_splits.py`、`data/datasets.py`、`data/corruptions.py`）+ 5 数据集真实压缩包只读核验与全量单元测试
- [x] **Phase 2**：四大骨干接口 + FODA 适配器（2D Haar DWT + Strip DWConv + $W_{\text{up}}$ 通道子空间正交 + GCTI）+ 三任务解码头 + `mtl_net.py` + RTX 3050 Ti AMP 1-batch 前向/反向 Dry-Run 与全量单元测试
- [x] **Phase 3**：三任务不平衡感知损失（含全无缺陷 Batch 防护）+ 分层冲突梯度矫正（LCGR，支持 `grad_accum_steps` 与近零/非有限防护）+ 修正公式 UDW + SOTA 架构与优化基线库 + 全指标/统计检验 + AMP 训练（无损 `--resume`）/评测/机理诊断引擎与全量单元测试
- [ ] **Phase 4**：Featurize 云端部署脚本 + NEU-Seg / KolektorSDD2 首批验证 + 5 数据集全量 7 大实验推进

## 本地验证与数据划分快速命令

```bash
# 运行全部单元测试（无 pytest 时兼容 python -m unittest）
pytest tests/ -v
# 或
python -m unittest discover -s tests -v

# 一键生成全部 5 个数据集的确定性固定划分 JSON（支持解压目录或只读 .zip）
python scripts/generate_splits.py --dataset all --source /home/featurize/data --seed 42
```

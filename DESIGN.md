# DC-MTNet 技术架构与实验总设计文档（DESIGN.md）

> **项目定位**：面向工业表面缺陷三任务视觉感知（图像级分类 + 像素级语义分割 + 轻量无锚点目标检测）的解耦与冲突感知多任务网络，严格对标工业视觉与模式识别领域 SCI 一区期刊（*IEEE TII*、*IEEE TIM*、*IEEE TCSVT*、*Pattern Recognition*、*Mechanical Systems and Signal Processing*）的算法深度与实验复现规范。
>
> **隔离原则**：本仓库位于 `E:\1awgh\DC-MTNet`，与只读归档目录 `E:\1awgh\2paper` 及 `E:\1awgh\文献综述` 完全隔离，不复用任何旧单任务脚本。

---

## 1. 文献综述定稿对齐（术语、理论动机与基线映射）

本设计严格对齐《面向多任务视觉感知的深度特征表征与注意力机制研究》（`2025012084_魏光辉_文献综述报告_定稿-v3.docx`，共 54 篇参考文献）的核心论断与第三章、第四章脉络：

### 1.1 理论动机与核心科学痛点

| 文献综述对应章节 | 综述原始核心论断与引文 | 本项目工程落点 |
| :--- | :--- | :--- |
| §二(一) 任务体系 | 工业表面缺陷检测需要分类（定性判定）、检测（数量统计与区域定位）与分割（轮廓刻画与尺寸测量）逐级配合 [8]。 | 原生支持 YAML 开关 `tasks: [cls, seg, det]`，实现 STL / 双任务 / 三任务无缝切换与严格对齐评估。 |
| §三(二)3 注意力边界 | 低对比度、高噪声、长尾分布下，外挂通用注意力（SE [23]、ECA [24]、CBAM [25]）易出现背景误聚焦与跨种子波动；轻量化网络末端外挂易与原生机制冲突 [16, 17]。 | 弃用旧 CBAM，改用频域（2D Haar DWT）+ 方向（Strip DWConv）物理特化的低秩适配器 **FODA**，并在消融中正面对比 SE/ECA/CBAM/CA/SimAM。 |
| §三(三)2 现代评测规范 | $\text{Accuracy}=f(A,T,N)$ [5]；不同随机种子存在明显波动 [36]；固定划分防泄露、多种子 `Mean ± Std`、独立测试复核是基本规范。 | 排序后固定种子分层划分并固化为 `data/splits/*.json`；全实验统一现代训练配方（AdamW [34] + Cosine + AMP）与 3 种子统计显著性检验。 |
| §三(五)1 负迁移与梯度冲突 | Standley [44]、Yu [45]、Vandenhende [46] 指出：异构任务硬共享骨干会因共享参数梯度夹角 $>90^\circ$（内积为负）与幅值悬殊触发**梯度冲突**与**负迁移**。 | 提出**分层冲突感知梯度矫正（Layer-wise Conflict-Aware Rectification）**并内建 Stage 1–4 梯度余弦曲线与冲突率诊断工具。 |
| §三(五)2–3 优化与解耦主线 | 软共享（Cross-stitch [50]、MTAN [49]）参数与访存随任务数线性膨胀，不利于边缘部署；轻量适配器（Residual Adapters [51]、Polyhistor [52]）兼顾特异性表征解耦与参数量控制；动态权重与梯度手术（UW [47]、GradNorm [48]、DWA [49]、PCGrad [45]）可在优化层缓解冲突。 | 双创新咬合：**架构层**基于三任务非对称低秩适配器 + 显式互正交/类内正交正则化 $\mathcal{L}_{\text{orth}}$ + 门控交互；**优化层**基于分层幅值保持投影（LCGR）+ 相对进度动态加权（RPW）；基线完整覆盖上述全部第三章代表方法。 |

### 1.2 双核心创新点的统一命名与术语规范

- **模型总名**：`DC-MTNet`（Decoupled and Conflict-Aware Multi-Task Network，解耦与冲突感知多任务网络）
- **创新点一（架构层 — 三任务非对称物理特化表征解耦）**：`FODA`（Frequency-Orientation Decoupled Adapter，三任务物理特化轻量适配器：`cls` 低频全局语义 + `seg` 2D Haar 高频与多尺度局部边界 + `det` 条带方向卷积与轴向坐标中心定位）+ 跨任务互正交与类内满秩正交正则化（$\mathcal{L}_{\text{orth}}$）+ 轻量低秩门控跨任务交互模块（`GCTI`，Gated Cross-Task Interaction）。
- **创新点二（优化层 — 冲突矫正与相对进度动态加权）**：`LCGR`（Layer-wise Conflict-Aware Gradient Rectification with Magnitude-Preserving Scaling，分层冲突感知幅值保持梯度矫正）+ `RPW`（Relative Progress Weighting，基于初始正样本尺度锚定与归一化剩余损失的相对进度动态加权，替代易放大过拟合任务的 Kendall 同方差加权）。

---

## 2. 总体系统架构与多任务开关机制

### 2.1 端到端数据流架构图

```mermaid
flowchart TD
    IN["Input Image X (B, 3, H, W)"] --> BB["Shared Multi-Scale Backbone\nConvNeXt-Tiny / Swin-Tiny / ResNet34 / MobileNetV3-Large"]
    BB --> S1["Stage 1 F1 (B, C1, H/4, W/4)"]
    BB --> S2["Stage 2 F2 (B, C2, H/8, W/8)"]
    BB --> S3["Stage 3 F3 (B, C3, H/16, W/16)"]
    BB --> S4["Stage 4 F4 (B, C4, H/32, W/32)"]

    S1 & S2 & S3 & S4 --> AD_CLS["SemanticAwareAdapter (cls)\nLow-Rank + GAP/GMP Global Context"]
    S1 & S2 & S3 & S4 --> AD_SEG["FODASegAdapter (seg)\nLow-Rank + 2D Haar High-Freq + Multi-Scale Local Boundary"]
    S1 & S2 & S3 & S4 --> AD_DET["FODADetAdapter (det)\nLow-Rank + Strip DWConv + Axial Coord Localization"]

    AD_CLS & AD_SEG & AD_DET --> ORTH["Subspace Orthogonality L_orth (Adapter-Only, Zero Backbone Grad)\nInter-Task (1/r_s)||W_i^T W_j||_F^2 + Intra-Task (1/r_s)||W_i^T W_i - I||_F^2"]
    AD_CLS & AD_SEG & AD_DET --> GCTI["Low-Rank Gated Cross-Task Interaction (GCTI)\nZero-init residual cross-task gating"]

    GCTI --> H_CLS["ClsHead (S1-S4 Multi-Scale Pooled)\nOutputs: cls_logits (B, K_cls)"]
    GCTI --> H_SEG["SegFPNHead (S1-S4 FPN)\nOutputs: seg_logits (B, C_seg, H, W)"]
    GCTI --> H_DET["FCOSLiteHead (P2-P5 Anchor-Free)\nOutputs: det_cls / det_reg / det_ctr"]

    H_CLS & H_SEG & H_DET --> RPW["Relative Progress Weighter (RPW)\nInitial Positive-Step Anchor + Clamped Normalized Residual Loss"]
    RPW --> LCGR["Layer-wise Conflict-Aware Grad Rectifier (LCGR)\nPer-Stage (S1-S4) Cosine Check + Magnitude-Preserving Projection"]
    LCGR -.->|"Rectified Shared Grads"| BB
```

### 2.2 YAML 任务配置与多模式兼容机制

通过 YAML 配置 `model.tasks` 控制任意任务子集，确保单任务（STL）、双任务和三任务消融使用**同一份代码与同一训练管线**：

```yaml
model:
  tasks: ["cls", "seg", "det"]   # 支持任意非空子集：["cls"], ["seg"], ["det"], ["cls","seg"], ["cls","det"], ["seg","det"], ["cls","seg","det"]
  backbone: "convnext_tiny"      # convnext_tiny | swin_tiny | resnet34 | mobilenet_v3_large
  pretrained: true
  adapter:
    type: "foda"                 # none (Hard-Sharing) | foda | residual | polyhistor | se | eca | cbam | ca | simam
    rank: 32                     # 低秩瓶颈维度 r ∈ {8, 16, 32, 64}
    use_haar: true               # 消融开关：2D Haar DWT 高频支路
    use_strip: true              # 消融开关：水平/垂直大核条带深度卷积
    use_gcti: true               # 消融开关：低秩门控跨任务交互
    orth_weight: 0.05            # λ_orth；为 0 或单任务时自动关闭（仅作用于 W_up 通道子空间）
  heads:
    det:
      use_mask_guided_assign: false  # E1 主对比默认 false（纯标准 Center-Sampling 保证公平）；E2 消融开启；无掩码集自动强制 false
```

- **单任务（`len(tasks) == 1`）**：自动跳过 $\mathcal{L}_{\text{orth}}$、GCTI、LCGR 与 RPW，仅激活该任务对应的适配器（或 `type: none` 退化为纯 STL 基线）与任务头，保证零多余参数和零无效反向传播。
- **双/三任务（`len(tasks) >= 2`）**：按 `tasks` 列表动态实例化对应任务适配器、两两门控通道与任务头，损失、指标与梯度矫正器均按活跃任务键名自动遍历。

---

## 3. 各模块输入输出张量维度与数学规范

### 3.1 统一多尺度共享骨干接口（`models/backbones/`）

所有骨干统一继承 `BaseBackbone`，实现两个标准接口：
1. `forward(x) -> List[Tensor]`：严格返回 4 阶段 NCHW 特征金字塔 `[F1, F2, F3, F4]`，步长固定为 `[4, 8, 16, 32]`。
2. `get_stage_param_groups() -> Dict[str, List[nn.Parameter]]`：返回 `{"stage1", "stage2", "stage3", "stage4"}` 四个互不相交的参数列表（其中 `stem`/`patch_embed` 归入 `stage1`），供创新点二按 Stage 精确执行分层梯度提取与投影。

以下维度已在本地 `PyTorch 2.5.1 + torchvision 0.20.1` 实测验证通过（含非正方形高宽比输入 `256×1024`）：

| 骨干网络（`torchvision` 原生） | 骨干特征提取参数量 | Stage 1–4 通道数 `[C1, C2, C3, C4]` | 输入 `256×256` 特征图尺寸 | 输入 `512×512` 特征图尺寸 | 输入 `256×1024`（Severstal）特征图尺寸 | 特殊适配说明 |
| :--- | :---: | :---: | :--- | :--- | :--- | :--- |
| **`convnext_tiny`**（默认） | 27.82 M | `[96, 192, 384, 768]` | `64² / 32² / 16² / 8²` | `128² / 64² / 32² / 16²` | `64×256 / 32×128 / 16×64 / 8×32` | `features[0..1], [2..3], [4..5], [6..7]` |
| **`swin_tiny`**（`swin_t`） | 27.52 M | `[96, 192, 384, 768]` | `64² / 32² / 16² / 8²` | `128² / 64² / 32² / 16²` | `64×256 / 32×128 / 16×64 / 8×32` | 原生输出为 NHWC，封装层统一 `permute(0,3,1,2).contiguous()` 转为 NCHW；内置窗口自动填充支持任意分辨率 |
| **`resnet34`** | 21.28 M | `[64, 128, 256, 512]` | `64² / 32² / 16² / 8²` | `128² / 64² / 32² / 16²` | `64×256 / 32×128 / 16×64 / 8×32` | `stem+layer1, layer2, layer3, layer4` |
| **`mobilenet_v3_large`** | 2.97 M | `[24, 40, 112, 960]` | `64² / 32² / 16² / 8²` | `128² / 64² / 32² / 16²` | `64×256 / 32×128 / 16×64 / 8×32` | `features[0..3], [4..6], [7..12], [13..16]`；低秩维自动受通道钳位 |

> **通道容量安全低秩钳位规则（Phase 5 修正）**：为保证 $|\mathcal{T}|$ 个任务在环境空间 $\mathbb{R}^{C_s}$ 中严格存在互正交满秩子空间（即 $|\mathcal{T}| \cdot r_s \le C_s$）且与 `GroupNorm` 整除对齐，定义各阶段实际瓶颈秩：
> $$r_s = \min\!\left(r,\; \max\!\left(\left\lfloor \frac{\lfloor C_s / |\mathcal{T}| \rfloor}{4} \right\rfloor \times 4,\; 4\right)\right)$$
> 例（3 任务）：`ConvNeXt-Tiny`/`Swin-Tiny`（`r=32`）各阶段 $r_s = [32, 32, 32, 32]$；`ResNet34`（`r=32`）各阶段 $r_s = [20, 32, 32, 32]$（满足 $3\times 20=60 \le 64$）；`MobileNetV3-Large`（`r=16`）各阶段 $r_s = [8, 12, 16, 16]$（满足 $3\times 8 \le 24,\; 3\times 12 \le 40$）。

---

### 3.2 创新点一：三任务非对称 FODA 适配器、正交正则化与门控跨任务交互（`models/adapters/`）

#### （1）分类专属适配器：`SemanticAwareAdapter`（低频全局语义聚合）

针对图像分类对平移不变性与全局高层语义的需求，在每个 Stage $s \in \{1, 2, 3, 4\}$ 对输入 $F^{(s)} \in \mathbb{R}^{B \times C_s \times H_s \times W_s}$ 执行：

| 子步骤 | 操作 | 输入张量维度 | 输出张量维度 |
| :--- | :--- | :--- | :--- |
| Down-Proj | `Conv2d(C_s, r_s, 1, bias=False)` + `GroupNorm(g, r_s)` + `GELU` | `(B, C_s, H_s, W_s)` | `(B, r_s, H_s, W_s)` |
| Global Context | `GAP(u)` + `GMP(u)` 拼接 → `Conv1x1(2*r_s → r_s//2)` + `GELU` + `Conv1x1(r_s//2 → r_s)` + `Sigmoid` | `(B, r_s, H_s, W_s)` | `(B, r_s, 1, 1)` |
| Low-Freq Refine | `u_cls = u * gate_c + DWConv3x3(u)`（轻量局部平滑+通道重标定） | `(B, r_s, H_s, W_s)` | `u_cls: (B, r_s, H_s, W_s)` |
| Up-Proj | `W_up: Conv2d(r_s, C_s, 1, bias=False)` × 可学习缩放 $\gamma_{\text{cls}}^{(s)}$（初值 `0.05`） | `(B, r_s, H_s, W_s)` | `ΔF_cls: (B, C_s, H_s, W_s)` |

#### （2）分割专属适配器：`FODASegAdapter`（2D Haar 高频细化 + 多尺度局部轮廓）

针对像素级语义分割对精细边界与微弱裂纹轮廓的敏感性，构建独立分割适配器 $\mathcal{A}_{\text{seg}}^{(s)}$：

| 子步骤 | 操作详情 | 输入张量维度 | 输出张量维度 |
| :--- | :--- | :--- | :--- |
| Down-Proj | `Conv2d(C_s, r_s, 1, bias=False)` + `GroupNorm(g, r_s)` + `GELU` | `(B, C_s, H_s, W_s)` | `z: (B, r_s, H_s, W_s)` |
| **支路 A：无参可微 2D Haar DWT 高频支路**（受 `use_haar` 控制） | 1. 奇尺寸安全反射填充至偶数 `(H_p, W_p)`<br>2. 固定正交 Haar 滤波器（`LL, LH, HL, HH`，无学习参数）分解 4 子带<br>3. 拼接 3 个高频子带 `[LH, HL, HH]`（通道 `3*r_s`）→ `Conv1x1(3*r_s → r_s)` + `GN` + `GELU` + `DWConv3x3(r_s)` → `Conv1x1(r_s → 3*r_s)` 提炼微弱高频边缘<br>4. **无参可微 2D Haar IDWT**（以全零 `LL=0` 重构纯高频特征图），裁回 `(H_s, W_s)` | `z: (B, r_s, H_s, W_s)` | `z_freq: (B, r_s, H_s, W_s)` |
| **支路 B：多尺度局部边界深度卷积支路** | 并联 `DWConv3x3(r_s, dilation=1)` 与空洞 `DWConv3x3(r_s, dilation=2)`（等效 `5×5` 感受野），求和后经 `GN + GELU + Conv1x1(r_s → r_s)` 刻画局部边缘上下文 | `z: (B, r_s, H_s, W_s)` | `z_local: (B, r_s, H_s, W_s)` |
| 融合与升维 | `use_haar=True` 时拼接 `[z_freq, z_local]` 经 `Conv1x1(2*r_s → r_s)+GN+GELU` 残差加回 `z`；`use_haar=False` 时回退 `z + z_local`；经 `W_up * gamma_seg`（初值 `0.05`）升维 | `(B, r_s, H_s, W_s)` | `ΔF_seg: (B, C_s, H_s, W_s)` |

#### （3）检测专属适配器：`FODADetAdapter`（大核条带方向卷积 + 轴向坐标中心定位）

针对目标检测对细长划痕跨度及实例中心坐标精确定位的需求，构建与分割结构差异化的检测适配器 $\mathcal{A}_{\text{det}}^{(s)}$：

| 子步骤 | 操作详情 | 输入张量维度 | 输出张量维度 |
| :--- | :--- | :--- | :--- |
| Down-Proj | `Conv2d(C_s, r_s, 1, bias=False)` + `GroupNorm(g, r_s)` + `GELU` | `(B, C_s, H_s, W_s)` | `z: (B, r_s, H_s, W_s)` |
| **支路 A：大核条带深度卷积支路**（受 `use_strip` 控制） | 并联水平 `DWConv(1 × k_s)` 与垂直 `DWConv(k_s × 1)`（阶段自适应核尺寸 $k_s = [11, 11, 7, 5]$），求和后经 `GN + GELU + Conv1x1(r_s → r_s)` 捕获细长缺陷跨度 | `z: (B, r_s, H_s, W_s)` | `z_strip: (B, r_s, H_s, W_s)` |
| **支路 B：轴向坐标位置感知池化支路** | 沿行/列分别做 1D 轴向均值池化得 `(B, r_s, H_s, 1)` 与 `(B, r_s, 1, W_s)`，经共享 `Conv1x1 + GN + SiLU` 与分离 `Conv1x1 + Sigmoid` 生成水平/垂直坐标门控 `z_coord = z * a_h * a_w`，强化实例中心与边界位置感 | `z: (B, r_s, H_s, W_s)` | `z_coord: (B, r_s, H_s, W_s)` |
| 融合与升维 | `use_strip=True` 时拼接 `[z_strip, z_coord]` 经 `Conv1x1(2*r_s → r_s)+GN+GELU` 残差加回 `z`；`use_strip=False` 时回退 `z + z_coord`；经 `W_up * gamma_det`（初值 `0.05`）升维 | `(B, r_s, H_s, W_s)` | `ΔF_det: (B, C_s, H_s, W_s)` |

> **2D Haar 小波固定卷积核定义（严格正交能量守恒，零可训练参数）**：
> $$h_{LL} = \frac{1}{2}\begin{bmatrix}1&1\\1&1\end{bmatrix},\; h_{LH} = \frac{1}{2}\begin{bmatrix}-1&-1\\1&1\end{bmatrix},\; h_{HL} = \frac{1}{2}\begin{bmatrix}-1&1\\-1&1\end{bmatrix},\; h_{HH} = \frac{1}{2}\begin{bmatrix}1&-1\\-1&1\end{bmatrix}$$

#### （4）跨任务互正交 + 任务内满秩正交正则化（$\mathcal{L}_{\text{orth}}$，Phase 5 修正）

- **修正原有双漏洞**：原公式除以 $r_s^2$ 导致深层梯度仅占任务梯度的 `0.3%–0.9%`，且仅约束任务间正交存在“各任务全部列坍缩至同一条 1D 单位射线”的秩坍缩退化解。修正后按 $r_s$ 归一化并引入**任务内列正交项**：
  $$\mathcal{L}_{\text{orth}} = \frac{1}{|\mathcal{S}|} \sum_{s=1}^{4} \left( \frac{1}{\binom{|\mathcal{T}|}{2}} \sum_{i < j} \frac{1}{r_s} \left\| \left(\tilde{W}_{\text{up}, i}^{(s)}\right)^\top \tilde{W}_{\text{up}, j}^{(s)} \right\|_F^2 + \frac{1}{|\mathcal{T}|} \sum_{t \in \mathcal{T}} \frac{1}{r_s} \left\| \left(\tilde{W}_{\text{up}, t}^{(s)}\right)^\top \tilde{W}_{\text{up}, t}^{(s)} - I_{r_s} \right\|_F^2 \right)$$
- **工程与数学保证**：
  1. **防秩坍缩**：若某任务所有 $r_s$ 列坍缩为 1D 射线，任务内项将高达 $r_s - 1$，彻底封堵退化解；
  2. **容量可行性**：配合通道钳位 $|\mathcal{T}| r_s \le C_s$，零全局极小值在所有 4 个骨干全阶段严格可达；
  3. **零骨干梯度干扰**：$\mathcal{L}_{\text{orth}}$ 仅依赖适配器参数 $W_{\text{up}, t}^{(s)}$，反向传播**绝不向共享骨干回传任何梯度**。

#### （5）低秩轻量门控跨任务交互（`GCTI`）

在低秩 $r_s$ 空间内执行跨任务门控交互（彻底避免 $C_s \times C_s$ 维度灾难），使各任务在保持升维子空间正交的同时按需借用互补信息：
$$G_{j \to t}^{(s)} = \sigma\!\left(\text{Conv}_{1\times 1}\!\big([u_t^{(s)}, u_j^{(s)}]\big)\right) \in (0, 1)^{B \times r_s \times H_s \times W_s}$$
$$\tilde{u}_t^{(s)} = u_t^{(s)} + \sum_{j \in \mathcal{T},\, j \neq t} \alpha_{j \to t}^{(s)} \cdot \left(G_{j \to t}^{(s)} \odot u_j^{(s)}\right), \qquad \hat{F}_t^{(s)} = F^{(s)} + \gamma_t^{(s)} \cdot W_{\text{up}, t}^{(s)}\!\left(\tilde{u}_t^{(s)}\right)$$
其中可学习门控强度标量 $\alpha_{j \to t}^{(s)}$ 初始化为 `0.0`，训练初期平稳启动，并可在实验中可视化各任务间的学习门控权重。

#### （6）参数开销精确预算（4 骨干 × 3 任务非对称 FODA + GCTI 实测，严格 `< 5%` 红线）

| 骨干网络与配置（经通道安全钳位 $r_s$） | 各阶段实际秩 `[r1, r2, r3, r4]` | 骨干参数量 | 3 任务非对称 FODA + GCTI 增参 | 占骨干参数比例 |
| :--- | :---: | :---: | :---: | :---: |
| **`ConvNeXt-Tiny`（`r=16`）** | `[16, 16, 16, 16]` | 27.82 M | 171.0 K | **0.61%** |
| **`ConvNeXt-Tiny`（`r=32`，默认）** | `[32, 32, 32, 32]` | 27.82 M | **397.3 K** | **1.43%**（远低于 5% 红线） |
| **`ConvNeXt-Tiny`（`r=64`）** | `[32, 64, 64, 64]` | 27.82 M | 911.6 K | **3.28%** |
| **`Swin-Tiny`（`r=32`）** | `[32, 32, 32, 32]` | 27.52 M | 397.3 K | **1.44%** |
| **`ResNet34`（`r=32`）** | `[20, 32, 32, 32]` | 21.28 M | 282.7 K | **1.33%** |
| **`MobileNetV3-Large`（`r=16`）** | `[8, 12, 16, 16]` | 2.97 M | 130.7 K | **4.40%** |

---

### 3.3 三任务解码头张量规范（`models/heads/`）

#### （1）图像级分类头：`ClsHead`

接收分类支路**全部 4 阶段**解耦特征 $[\hat{F}_{\text{cls}}^{(1)}, \hat{F}_{\text{cls}}^{(2)}, \hat{F}_{\text{cls}}^{(3)}, \hat{F}_{\text{cls}}^{(4)}]$（融合浅层微裂纹线索与深层高层语义，同时确保 Stage 1–2 的分类适配器与 GCTI 门控参数全链路获得有效梯度、零死参数）：
- 逐阶段全局平均池化：`p_s = GAP(F_cls_s) -> (B, C_s)`（$s \in \{1, 2, 3, 4\}$）
- 拼接 `p = [p1, p2, p3, p4] -> (B, C1 + C2 + C3 + C4)` → `LayerNorm` → `Linear(sum(C_s), 256)` + `GELU` + `Dropout(0.2)` → `Linear(256, K_cls)`
- **输出**：`cls_logits: (B, K_cls)`
  - 单标签多分类（Magnetic-Tile 6 类、PKU-Market-PCB 6 类）：`K_cls = 6`（Softmax + CE / Label Smoothing `0.05`）
  - 二分类（KolektorSDD2）：`K_cls = 1`（Sigmoid + `BCEWithLogitsLoss`，按未平滑原标签构造正样本加权 `sample_w` 并配合 `binary_label_smoothing=0.02`）
  - 多标签分类（NEU-Seg 3 类并存、Severstal Steel 4 类并存）：`K_cls = 3` 或 `4`（Sigmoid + `BCEWithLogitsLoss`，按未平滑原标签构造 `sample_w` 并配合 `binary_label_smoothing=0.02`）

#### （2）像素级语义分割解码头：`SegFPNHead`

接收分割支路 4 阶段特征 $[\hat{F}_{\text{seg}}^{(1)}, \hat{F}_{\text{seg}}^{(2)}, \hat{F}_{\text{seg}}^{(3)}, \hat{F}_{\text{seg}}^{(4)}]$，统一投影维 $D_{\text{seg}} = 128$：
1. 横向 $1\times 1$ 投影 + GN + GELU：$L_s \in \mathbb{R}^{B \times 128 \times H_s \times W_s}\,(s=1..4)$
2. 自顶向下逐级双线性上采样相加融合（FPN 路径）：$P_4 = L_4,\; P_3 = L_3 + \text{Up}(P_4),\; P_2 = L_2 + \text{Up}(P_3),\; P_1 = L_1 + \text{Up}(P_2)$
3. 全尺度对齐至 `H/4 × W/4`（Stage 1 尺寸）拼接 `[P1, Up(P2), Up(P3), Up(P4)] -> (B, 512, H/4, W/4)` → 深度可分离融合块 `Conv1x1(512→128) + DWConv3x3(128) + GN + GELU` → `Conv1x1(128 → C_seg)`
4. 双线性上采样 $4\times$ 至原图分辨率。
- **输出**：`seg_logits: (B, C_seg, H, W)`（其中 `C_seg = 1` 表示二值缺陷分割如 KolektorSDD2；`C_seg = K_fg + 1` 表示含背景的多类分割如 NEU-Seg/MT/Severstal）。

#### （3）轻量无锚点目标检测头：`FCOSLiteHead`（共享多尺度特征金字塔）

针对工业表面缺陷尺度跨度极大（小至 6 px 气孔、大至数百像素钢板斑块）且含细长斜向划痕的特点，设计 4 层级轻量无锚点 FCOS-lite 检测头（**无预设 Anchor 超参，端到端适配任意长宽比**）：

- **特征金字塔构建**：接收检测支路 4 阶段解耦特征 $[\hat{F}_{\text{det}}^{(1)}, \hat{F}_{\text{det}}^{(2)}, \hat{F}_{\text{det}}^{(3)}, \hat{F}_{\text{det}}^{(4)}]$，经统一维度 $D_{\text{det}} = 128$ 的轻量 FPN 输出 4 个检测层级：
  - `P2`（stride `4`）：`(B, 128, H/4, W/4)` — 回归尺度范围 $m \in [0, 32]$（专抓微小气孔/微裂纹）
  - `P3`（stride `8`）：`(B, 128, H/8, W/8)` — 回归尺度范围 $m \in (32, 64]$
  - `P4`（stride `16`）：`(B, 128, H/16, W/16)` — 回归尺度范围 $m \in (64, 128]$
  - `P5`（stride `32`）：`(B, 128, H/32, W/32)` — 回归尺度范围 $m \in (128, +\infty)$
- **跨层级权值共享轻量化 Tower**：
  - 分类/中心度分支：2 层 `DWConv3x3(128) + PWConv1x1(128) + GN + SiLU`
  - 边框回归分支：2 层 `DWConv3x3(128) + PWConv1x1(128) + GN + SiLU`
- **每层级输出张量**（对每个 $l \in \{2, 3, 4, 5\}$）：
  - `det_cls[l]`：`(B, K_det, H_l, W_l)` — 前景类别 logits（`K_det` 为前景缺陷类数，不含背景）
  - `det_reg[l]`：`(B, 4, H_l, W_l)` — 经可学习层级系数 $\exp(s_l \cdot \hat{d}) \cdot \text{stride}_l$ 映射到像素空间四边距 `(l, t, r, b)`
  - `det_ctr[l]`：`(B, 1, H_l, W_l)` — Center-ness logits
- **正样本分配规则与公平性边界开关（`model.heads.det.use_mask_guided_assign`）**：
  1. **标准 FCOS Center-Sampling（默认 `use_mask_guided_assign: false`）**：对特征网格点 $(x, y) = (\text{col} \cdot s_l + s_l/2,\; \text{row} \cdot s_l + s_l/2)$，计算其到各 GT 框四边距离 $(l^*, t^*, r^*, b^*)$，选取满足 $\min(l^*, t^*, r^*, b^*) > 0$、$\max(l^*, t^*, r^*, b^*) \in [m_{l-1}, m_l]$ 且落在中心采样半径 $R = 1.5 \cdot s_l$ 内的点作为正样本。若极端细小框内无合格网格点，**按框最大半边长锁定对应目标 FPN 层级（极小框强制锁在 `P2` stride=4）**内寻找最近点回退，且对落于框外的回退点施加 `ctr_target >= 0.25` 保底，防止 CIoU 回归权重被压为零。**`E1` 主对比实验全线关闭掩码引导，确保与单任务检测基线绝对公平**。
  2. **跨任务掩码引导前景过滤（`use_mask_guided_assign: true`，仅 `E2` 消融启用）**：仅在数据集具备像素掩码且开启开关时生效（无掩码数据集如 `PKU-Market-PCB` 自动强制关闭）。若某 GT 框内背景像素占比超过 70%（典型如斜向细长划痕），优先选取落在对应类别掩码前景（经 1-grid 膨胀容错）内的网格点作为正样本，无前景网格点时自动回退至距掩码质心最近点，用于单独量化跨任务掩码先验收益。
  3. 多框重叠歧义时，统一分配给**面积最小的 GT 框**。
- **推理后处理**：综合置信度 $\text{score} = \sqrt{\sigma(\text{det\_cls}) \cdot \sigma(\text{det\_ctr})}$，预过滤 `score > 0.05`（mAP 评测）/ `0.25`（可视化），按类别执行 `torchvision.ops.batched_nms(iou_threshold=0.50)`，单图最多保留 `max_det = 100` 个框。

---

## 4. 创新点二：分层冲突感知梯度矫正与相对进度动态加权（RPW）

### 4.1 任务内部损失函数（`losses/`）

| 任务 | 损失公式 | 工业痛点针对性 |
| :--- | :--- | :--- |
| **分类（`cls`）** | 单标签：$\mathcal{L}_{\text{cls}} = \text{CrossEntropy}(\text{label\_smoothing}=0.05)$<br>二分类/多标签：先按原始未平滑标签构造 $w_i = \mathbb{I}(y_i>0.5)\cdot w_+ + \mathbb{I}(y_i\le 0.5)$，再对平滑目标 $\tilde{y}_i=(1-\epsilon)y_i + 0.5\epsilon$（$\epsilon=0.02$）算 $\text{BCEWithLogits}(\text{weight}=w_i)$ | 缓解 KolektorSDD2（1:9）、Severstal（Class 2 达 1:50，配 `[3.6, 7.0, 1.2, 3.8]`）不平衡与过拟合饱和，且彻底消除 `pos_weight` 对负样本平滑项的耦合偏移 |
| **分割（`seg`）** | $\mathcal{L}_{\text{seg}} = \mathcal{L}_{\text{Focal}}(\gamma=2.0) + \mathcal{L}_{\text{SoftDice}}(\text{smooth}=1.0)$ | 解决缺陷前景像素占比 $<1\%$ 时 CE 被海量背景淹没的问题 |
| **检测（`det`）** | $\mathcal{L}_{\text{det}} = \frac{1}{N_{\text{denom}}}\sum \mathcal{L}_{\text{Focal}}(\text{cls}) + \frac{\sum_{\text{pos}} c_i^* \mathcal{L}_{\text{CIoU}}(\text{reg})}{\sum_{\text{pos}} c_i^*} + \frac{1}{N_{\text{pos}}}\sum_{\text{pos}} \mathcal{L}_{\text{BCE}}(\text{ctr})$<br>（$N_{\text{pos}}>0$ 时 $N_{\text{denom}}=N_{\text{pos}}$ 并更新滑动均值 `_ema_num_pos`；全负 Batch $N_{\text{pos}}=0$ 时回归与中心度为带图零张量，且 $N_{\text{denom}}=\max(\text{EMA}(N_{\text{pos}}), B, 1)$） | Focal 抑制海量负网格；中心度加权 CIoU 稳定细长划痕长宽比回归；`_ema_num_pos` 分母消除全负 Batch 背景梯度跳变 |
| **解耦正则** | $\lambda_{\text{orth}} \cdot \mathcal{L}_{\text{orth}}$（默认 $\lambda_{\text{orth}} = 0.05$，含跨任务互正交+类内列正交） | 强制跨任务适配器子空间正交且防止 1D 秩坍缩 |

### 4.2 相对进度动态任务加权（`RPW`, `optim/task_weighting.py`）

工业多任务中，分类往往 10–15 轮即饱和/过拟合，而小目标分割/检测收敛慢得多。原 Kendall 同方差不确定性加权（`UW`）在稳态 $e^{s_t^*}=\mathcal{L}_t$ 时会赋予低损失/过拟合任务极高的反向权重 $w_t \propto 1/\mathcal{L}_t$，与“抑制易任务过拟合、向难任务倾斜”的工业诉求背道而驰。为此，Phase 5 将默认加权器重构为 **`RelativeProgressWeighter`（`method: "rpw"`，兼容保留 `uw` 作为反面对照基线）**：

1. **步边界防溢出与分任务同分布采样**：在每个累积窗口优化器更新边界（`is_step_boundary` 且未发生 FP16 溢出跳过，即 `new_scale >= prev_scale` 或未启用 `GradScaler`），向 `RPW.observe_step` 传入当前累积窗口平均原始损失 $\bar{\mathcal{L}}_t^{\text{win}}$ 与窗口累计正样本数 `win_det_pos`。当 `"det"` 激活且 `win_det_pos <= 0`（全负窗口）时**仅跳过 `t == "det"`**，保证 `"cls"` 与 `"seg"` 始终在全样本分布上统计，而 `"det"` 严格在正样本分布上对齐分子与分母。
2. **初始尺度锚定（$\bar{\mathcal{L}}_t^{(0)}$）与同分布轮均统计**：每个任务收集前 `anchor_steps=8` 个有效步的均值锁定为 $\bar{\mathcal{L}}_t^{(0)}$（锚定完成前保持等权 $w_t = 1.0$）；同时维护每轮同分布累加器 `epoch_valid_sums` / `epoch_valid_counts`，Epoch 末优先取 $\bar{\mathcal{L}}_t^{\text{valid}}(e-1) = \text{epoch\_valid\_sums}[t] / \text{epoch\_valid\_counts}[t]$（用完清零）计算归一化剩余损失 EMA：
   $$d_t(e) = \text{EMA}\!\left(\frac{\bar{\mathcal{L}}_t^{\text{valid}}(e-1)}{\bar{\mathcal{L}}_t^{(0)} + \epsilon}\right)$$
   饱和/过拟合任务（$d_t \to 0$）权重自然衰减，而收敛较慢的难任务（$d_t$ 较大）自动获得更高梯度比重。
3. **钳位重归一化权重与总目标**：
   $$w_t(e) \propto (d_t(e) + \epsilon)^\gamma \quad (\gamma = 1.0), \qquad w_t(e) \in [0.25, 2.0], \qquad \sum_{t \in \mathcal{T}} w_t(e) = |\mathcal{T}|$$
   $$\mathcal{L}_{\text{RPW}} = \sum_{t \in \mathcal{T}} w_t(e) \cdot \mathcal{L}_t, \qquad \mathcal{L}_{\text{total}} = \mathcal{L}_{\text{RPW}} + \lambda_{\text{orth}} \mathcal{L}_{\text{orth}}$$
   完整状态字段（`init_losses`、`anchor_sums`、`anchor_counts`、`epoch_valid_sums`、`epoch_valid_counts`、`ema_losses`）均通过 `get_extra_state()`/`set_extra_state()` 写入 `state_dict()`，保证 `--resume` 100% 无损续训。

### 4.3 分层冲突感知幅值保持梯度矫正（`optim/grad_rectifier.py`）

与全局拉平投影的 PCGrad [45] 不同，`LayerwiseGradRectifier` 按骨干 4 个 Stage 独立操作，精准区分**浅层纹理冲突（Stage 1–2）**与**深层语义冲突（Stage 3–4）**，同时消除梯度幅值萎缩：

#### 单训练步执行流程（完整兼容 PyTorch AMP `GradScaler(init_scale=1024.0)`）

1. **前向传播（`torch.amp.autocast('cuda')`）**：计算各活跃任务损失 $\{\mathcal{L}_t\}_{t \in \mathcal{T}}$、动态加权有效任务损失 $\tilde{\mathcal{L}}_t = w_t(e)\mathcal{L}_t$ 及 $\mathcal{L}_{\text{orth}}$。
2. **逐任务共享梯度采集（兼容 `grad_accum_steps` 梯度累积）**：
   - 支持配置 `train.grad_accum_steps >= 1`（例如 Severstal `256×1024` 宽幅图在 24 GB 显存下使用 `batch_size=4, grad_accum_steps=4` 等效 `BS=16`）。
   - 在每个 micro-batch 上将任务损失除以 `grad_accum_steps`，分别执行 `scaler.scale(L_tilde_t / accum).backward(retain_graph=(idx < len(tasks) - 1))`（仅前 $|\mathcal{T}|-1$ 个任务保留计算图，最后一个任务立即释放激活图以节省显存）：
     - 任务专属非共享参数（适配器、GCTI、任务头；若启用 UW 基线另含 $s_t$）的梯度直接跨 micro-batch 原地累加；
     - 共享骨干 4 个 Stage 的每任务梯度在缓冲区 `accum_stage_grads[t][s]`（`float32`）中按任务分别累加，随后清零骨干 `.grad`；
   - 对纯适配器正则项 $\lambda_{\text{orth}}\mathcal{L}_{\text{orth}}$（仅涉及 $W_{\text{up}, t}^{(s)}$）单独 `backward()`，**零梯度传入共享骨干**；
   - 仅当抵达累积边界（`micro_step % grad_accum_steps == 0`）时，对完整的等效大批量任务梯度 `accum_stage_grads[t][s]` 执行下述逐 Stage 冲突检测、投影与幅值保持缩放并写回共享骨干 `.grad`，既不放大显存峰值，又保证投影统计的梯度信噪比与真实大 Batch 一致。
   - *AMP 与近零梯度安全*：缩放因子 $S$ 对所有任务完全相同，在余弦相似度、投影系数与范数比中严格约去；若某任务梯度范数 $\|g_t^{(s)}\|_2 < 10^{-8}$ 则跳过投影；若任意 $g_t^{(s)}$ 出现 `NaN/Inf`，跳过本步投影并原样写回，交由 `GradScaler(init_scale=1024.0)` 自动跳过更新并降尺度。
3. **逐 Stage 冲突检测、投影与幅值保持（对每个 $s \in \{1, 2, 3, 4\}$）**：
   - 记录两两原始梯度余弦相似度 $\cos\theta_{ij}^{(s)} = \frac{\langle g_i^{(s)}, g_j^{(s)} \rangle}{\|g_i^{(s)}\|_2 \|g_j^{(s)}\|_2 + \epsilon}$ 以及冲突发生率 $\mathbb{I}(\cos\theta_{ij}^{(s)} < 0)$（用于机理诊断绘图）。
   - 随机打乱任务顺序（消除任务先后次序偏置）；对每个任务 $i$，令 $\hat{g}_i^{(s)} \leftarrow g_i^{(s)}$，遍历其余任务 $j \neq i$：
     - 若 $\cos(\hat{g}_i^{(s)}, g_j^{(s)}) < \tau$（默认阈值 $\tau = 0.0$，超参敏感性实验覆盖 $\tau \in \{0.0, -0.05, -0.1, -0.2\}$），执行法平面投影：
       $$\hat{g}_i^{(s)} \leftarrow \hat{g}_i^{(s)} - \frac{\langle \hat{g}_i^{(s)}, g_j^{(s)} \rangle}{\|g_j^{(s)}\|_2^2 + \epsilon} g_j^{(s)}$$
   - **幅值保持缩放（Magnitude-Preserving Scaling）**（仅当该任务在本 Stage 触发过投影时执行）：
     $$\text{scale} = \text{clamp}\!\left(\frac{\|g_i^{(s)}\|_2}{\|\hat{g}_i^{(s)}\|_2 + \epsilon},\; 1.0,\; \text{max\_scale}\right), \qquad \tilde{g}_i^{(s)} = \hat{g}_i^{(s)} \cdot \text{scale}$$
     其中 `max_scale = 2.0` 作为反平行极端梯度（$\cos\theta \to -1$）的数值防爆保险。
   - 聚合写回共享参数：$g_{\text{final}}^{(s)} = \sum_{t \in \mathcal{T}} \tilde{g}_t^{(s)}$，切分回各参数原形状填入 `param.grad`。
4. **参数更新**：`scaler.unscale_(optimizer)` → `clip_grad_norm_(max_norm=5.0)` → `scaler.step(optimizer)` → `scaler.update()`。

---

## 5. 五大工业数据集规范（经真实压缩包只读核验）与掩码派生框规则（`data/`）

### 5.1 跨材质、跨尺度、跨不平衡度 5 数据集真实结构与配置表

已通过 Python `zipfile` 对 `E:\1awgh\` 下 5 个原始压缩包完成**只读全量探测**（零解压污染），所有路径白名单、像素取值、异常文件过滤与划分协议如下：

| 数据集（原始压缩包） | 真实内部白名单结构与防污规则 | 核实样本数与原图分辨率 | 统一训练输入尺寸 `(H, W)` | 掩码真实像素取值与二值化规则 | 分类 / 分割 / 检测配置 | 划分策略与 Epoch 预算 |
| :--- | :--- | :--- | :---: | :--- | :--- | :--- |
| **1. NEU-Seg**<br>（`NEU-Seg.zip`） | 仅扫描 `NEU_Seg-main/images/{training,test}/` 与 `annotations/{training,test}/`；**忽略** `README.md` | 4,470 对（训练 3,630 + 官方测试 840），全为 `200×200` RGB | `(256, 256)` | `'L'` 单通道整数 `{0, 1, 2, 3}`（0=背景，1/2/3=夹杂/斑块/划痕）；19.1% 训练集与 27.6% 测试集存在多类并存 | `cls`: **多标签 3 类 BCE**<br>`seg`: 4 类 (`0..3`)<br>`det`: 3 类前景 | 严格保留官方 `test`（840）；`training`（3,630）按多标签组合分层切 85/15 为 Train/Val。<br>**100 Epochs** |
| **2. Magnetic-Tile**<br>（`Magnetic-Tile.zip`） | 仅扫描 `Magnetic-tile-defect-datasets.-master/MT_*/Imgs/`；**忽略**根目录 `README.md`、`dataset.jpg`、`dataset.png` | 1,344 对（`MT_Free` 952 + 5 缺陷类 392；其中 `MT_Uneven` 有 4 张空掩码）；分辨率不定（~`200–500`） | `(256, 256)`（可配 `384×384`） | `'L'` 抗锯齿灰度 PNG（取值 `0..255` 连续过渡）→ **必须用 `mask >= 128` 阈值二值化**，再按父目录赋类别 `1..5`；默认过滤 4 张 `MT_Uneven` 全零空掩码（留 1,340 物理一致样本） | `cls`: **单标签 6 类 CE**<br>`seg`: 6 类 (`0..5`)<br>`det`: 5 类前景 | 70% Train / 15% Val / 15% Test 按 6 类分层抽样。<br>**120 Epochs** |
| **3. KolektorSDD2**<br>（`KolektorSDD2.zip`） | 仅扫描 `train/` 与 `test/` 下严格匹配 `^\d+\.png$` 与 `^\d+_GT\.png$` 的成对文件；**显式剔除** `train/10301 (copy).png`、`train/10301_GT (copy).png` 及根目录 5 个 `.pyb` 文件 | 官方 `train` 2,331（正 246 / 负 2,085）+ 官方 `test` 1,004（正 110 / 负 894）；竖图 `W≈230, H≈638` | **`(512, 256)`**（严格保持竖图长宽比，防压扁微裂纹） | `'L'` 严格二值 `{0, 255}` → `mask >= 128` 转为 `{0, 1}` | `cls`: **二分类 BCE (`pos_weight`)**<br>`seg`: 二值 (`C_seg=1`)<br>`det`: 1 类前景 | 严格保留官方 `test`（1,004）；官方 `train`（2,331）按正负分层切 85/15 为 Train/Val。<br>**100 Epochs** |
| **4. Severstal Steel**<br>（`severstal-steel-defect-detection.zip`） | 仅扫描 `train_images/*.jpg` 与 `train.csv`（`ImageId,ClassId,EncodedPixels`）；**忽略** `test_images/`（无标签）与 `sample_submission.csv` | 12,568 张宽幅图（`H=256, W=1600`）：`train.csv` 含 7,095 条 RLE 对应 6,666 张缺陷图，其余 **5,902 张无缺陷图**位于 `train_images/` 但不在 CSV 中 | `(256, 1024)`（保持 4:1 宽幅比例，配合 `grad_accum_steps`） | 1-indexed 列优先（Fortran `order='F'`）RLE 解码；**经全量实测 427 张多类图零像素重叠** → 严格互斥 5 类掩码 `{0..4}` | `cls`: **多标签 4 类 BCE**<br>`seg`: 5 类 (`0..4`)<br>`det`: 4 类前景 | 70/15/15 按多标签组合分层（样本数 $<2$ 的极稀组合如 `(2,4)` 归并至其最稀有类分层，杜绝报错）。<br>**50–60 Epochs** |
| **5. PKU-Market-PCB**<br>（`PKU-Market-PCB.zip`，可选第 5 跨材质集） | **仅读取** `PCB_DATASET/images/<Class>/` 与 `PCB_DATASET/Annotations/<Class>/` 下 693 张正立图与 VOC XML；**严格忽略** `rotation/`、`PCB_USED/`、`rotate.py` | 693 张正立图（100% 单类/图，1–6 框/图，均值 4.26 框），横图 `1586×3034`~`2464×3056`，归属 10 块底板 ID（`01,04,05,06,07,08,09,10,11,12`） | `(512, 768)`（保持横幅比例以保留微小 PCB 瑕疵） | **无像素掩码**（`tasks: [cls, det]`；分割头与掩码引导自动关闭） | `cls`: **单标签 6 类 CE**<br>`seg`: 关闭<br>`det`: 6 类原生 VOC 框 | **Board-Disjoint 底板隔离划分**（6 Train / 2 Val / 2 Test 底板，严禁随机打散防同底板背景泄露）。<br>**120 Epochs** |

### 5.2 100% 确定性防泄露划分协议（彻底根除旧项目隐患）

所有数据集划分脚本（`scripts/generate_splits.py`）必须严格遵守以下硬性规则：
1. 扫描文件时统一转为**相对数据集根目录的 POSIX 路径**（`/` 分隔符），在任何抽样/洗牌前强制执行 **`records.sort(key=lambda x: x["rel_image_path"])`**。
2. 固定全局种子 `seed ∈ {42, 3407, 2026}`（主基准固定 `seed=42` 数据划分 + 3 训练种子，或遵循各数据集官方 Test 划分），使用 `sklearn.model_selection.StratifiedShuffleSplit` 生成划分文件并保存至 `data/splits/<dataset>_split.json`。
3. JSON 文件同时记录 `dataset_name`、`split_seed`、`morph_config_hash`、每个样本的 `image_rel_path`、`mask_rel_path`、`cls_label`、`derived_boxes` 与统计校验和（SHA-256），确保 Windows 本地与 Featurize Linux 云端样本顺序和划分 **100% 比特级一致**，且加载时自动断言 `set(train) ∩ set(val) == ∅`、`set(train) ∩ set(test) == ∅`、`set(val) ∩ set(test) == ∅`。

### 5.3 掩码派生检测框与图像标签的形态学过滤规则（`data/mask_to_box.py`）

为保证三任务监督信号 100% 物理对齐且无噪点碎片污染，规定以下标准化、可复现的形态学派生管线（**所有计算均在原始分辨率 Mask 上完成**，并将规则写入论文实验细节与 JSON 元数据）：

1. **逐前景类别二值化**：遍历每个前景类别 $c \in \{1, \dots, K_{\text{fg}}\}$，提取二值掩码 $M_c = \mathbb{I}(M == c) \in \{0, 1\}^{H_0 \times W_0}$。
2. **断裂裂纹可控闭运算（Morphological Closing）**：
   - 使用椭圆结构元 `cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k_c, k_c))` 执行一次 `cv2.morphologyEx(M_c, cv2.MORPH_CLOSE, kernel)`，将同一条细裂纹/划痕中 1–2 px 的标注断点连通为单一实例（**不做开运算**，防止误擦除 1–2 px 极细裂纹）。
   - 各数据集默认核尺寸：`NEU-Seg` `k_c=3`，`MT` `k_c=3`，`KolektorSDD2` `k_c=3`，`Severstal` `k_c=5`（可经 YAML 配置并哈希记账）。
3. **8-邻域连通域提取**：调用 `cv2.connectedComponentsWithStats(M_c_closed, connectivity=8)` 获取每个连通域的紧致外接框 `(x, y, w, h)` 与真实前景像素面积 `area_raw`（注意：面积使用**闭运算前原 Mask**在连通域内的像素计数，避免闭运算虚增面积）。
4. **微噪点与退化框过滤**：
   - 丢弃 `area_raw < min_area_px` 的孤立标注噪点：
     - `NEU-Seg` / `MT`：`min_area_px = 16`
     - `KolektorSDD2`：`min_area_px = 12`（照顾极小换向器瑕疵）
     - `Severstal`：`min_area_px = 32`
   - 丢弃极细退化框之前，对宽度或高度恰为 1 px 的有效细线裂纹向两侧各外扩 1 px（钳位至图像边界），再要求最终框满足 `w >= 2` 且 `h >= 2`。
5. **同类别碎片/嵌套框合并**：
   - 对同一类别 $c$ 的候选框，若两框满足**边缘扩张间距 $\le d_{\text{merge}}$**（默认 `4 px`）或 **包含比 $\frac{\text{Area}(B_a \cap B_b)}{\min(\text{Area}(B_a), \text{Area}(B_b))} > 0.70$**，合并为其最小并集外接框（防止环形缺陷或同条断裂划痕拆成多个重叠碎片框）。
6. **边界钳位与三任务严格一致性校验**：
   - 输出格式 `[x1, y1, x2, y2]`（`0 <= x1 < x2 <= W_0`，`0 <= y1 < y2 <= H_0`）。
   - **图像级标签同步规则**：对于由 Mask 派生分类标签的数据集，离线划分生成与训练期增强同步均调用 `derive_cls_label_from_mask(..., min_area_px=1)`——类别 $c$ 在图像级真值标签中为正 **当且仅当** 该类别在 Mask 中存在至少 1 个前景像素（单标签多类按最大前景面积或数据集目录主类确定，确保任何真实微缺陷均不漏标；而检测框提取继续采用数据集各自的 `morph_cfg.min_area_px` 过滤孤立噪点框；若训练期随机裁剪导致某类前景完全被裁空，实时同步更新当前样本的 `cls_label` 与 `boxes`，杜绝“图里无缺陷却标有缺陷”的伪监督）。

---

## 6. 评估指标、机理诊断与 Industrial-C 退化评测体系

### 6.1 全任务与多任务综合评估指标（`metrics/`）

| 维度 | 核心指标 | 计算规范 |
| :--- | :--- | :--- |
| **分类（`cls`）** | `Acc`、`Macro-F1`、`ROC-AUC`（二分类另报 `AP / FPR@99%Recall`） | `scikit-learn` 宏平均，零除置 0 |
| **分割（`seg`）** | `mIoU`、`Macro-Dice`（另报前景 `fg-IoU` 防止背景虚高） | 全测试集累积混淆矩阵计算（Global mIoU / Dice，非按图均值虚高法） |
| **检测（`det`）** | `mAP@50`、`mAP@50:95`、`AR@100` | 标准 COCO 协议（`pycocotools` / `torchmetrics`） |
| **多任务总增益** | **$\Delta_m$（Multi-Task Performance Gain）** [46] | $\Delta_m = \frac{1}{|\mathcal{T}|} \sum_{t \in \mathcal{T}} \frac{M_{\text{MTL}, t} - M_{\text{STL}, t}}{M_{\text{STL}, t}} \times 100\%$（正值直接证明消除负迁移并超越单任务！） |
| **部署效率** | `Params (M)`、`FLOPs (G)`、`Peak VRAM (MB)`、`FPS (Batch=1)` | FLOPs 统一以 **`fvcore`（`FlopCountAnalysis`）** 为唯一主基准；同一张 GPU 上热身 50 次后测 200 次 `torch.cuda.synchronize()` 真实单图延迟 |
| **统计显著性** | 多种子 `Mean ± Std`（3 种子 `[42, 3407, 2026]`）+ **测试集样本级配对 Wilcoxon（逐图微平均前景 `fg-Dice`，仅在 `has_fg_gt=True` 真实缺陷图上计算防正常图稀释）、McNemar 检验（逐图分类正误经多种子多数投票）与 1,000 次 Bootstrap 95% CI** | 废弃 3 种子标量 Wilcoxon（$n=3$ 时 $p_{\min}=0.25$ 永不显著），改由轻量 `per_sample_eval.json` 严格对齐全测试集样本执行统计检验，标注 $p < 0.05\,(^{*})$ 与 $p < 0.01\,(^{**})$ |

### 6.2 机理量化与可视化诊断模块（`engine/diagnostics.py`）

1. **分层梯度冲突曲线与分布**：训练期每个 Epoch 自动记录 Stage 1–4 每对任务 `(cls-seg, cls-det, seg-det)` 的梯度余弦均值、10% 分位数与冲突步占比（$\cos\theta < 0$），一键导出 `Hard-Sharing` vs `PCGrad` vs `DC-MTNet` 对比折线图与热力图。
2. **表征解耦定量指标（严格同口径 CKA 矩阵，Phase 5 修正）**：在测试集上统一抽取**实际送入各任务头的最终特征 $\hat{F}_t^{(s)} = F^{(s)} + \Delta F_t^{(s)}$**（Hard-Sharing 为共享特征，真值全 `1.00`）计算无偏线性 **CKA（Centered Kernel Alignment）**（$3 \times 3$ 任务对 × 4 Stage），并同步输出适配器残差增量 $\Delta F_t^{(s)}$ 的 `delta_stages` 作为解耦辅证，彻底杜绝拿中间隐变量 `u_t` 对比 Hard-Sharing 的口径错位。
3. **跨任务视觉可解释性并排对比**：对测试集缺陷样本按类轮询采样输出 6 联图：`原图 | GT Mask+Box | Hard-Sharing 预测 | DC-MTNet 预测 | 分类支路 Grad-CAM | 分割支路 Haar 高频能量响应图`，直观呈现“分类看全局语义、分割扣微弱边缘”的解耦机理。
4. **Failure Cases 自动挖掘**：按样本级 `Dice` 升序 / 漏检框数降序自动导出 Top-20 失败样本及元信息 JSON，支撑论文讨论章节的局限性深度剖析。
5. **零训练成本 `STL-Seg + Mask 后处理（→Cls/Det）` 硬基线评测（`eval.py --seg-postproc-eval`）**：直接加载 `STL-Seg` 的 `best.pth`，基于分割前景概率图空间最大值算分类 `ROC-AUC/AP`，分类硬判定统一对齐 `morph_cfg.min_area_px` 去噪（防止孤立单像素噪点把正常图误判为缺陷）；检测派生调用同款 `morph_box` 的 `extract_boxes_from_mask`，并仅对框内**预测为该类的前景像素**求概率均值作为框置信度（避免斜向细长缺陷被矩形框内海量背景像素稀释打分），同步统计含后处理的端到端 FPS，正面回应“派生标签为何不用强分割+后处理替代多任务”的审稿拷问。

### 6.3 Industrial-C 工业现场退化鲁棒性评测（`data/corruptions.py`）

纯推理评测（加载干净训练集训出的最终权重，不重训），在测试集上构建 **5 类真实工业退化 × 5 级强度（Severity 1–5）**，每样本绑定确定性哈希种子确保跨方法完全同噪声复现：

| 退化类型 | 工业物理成因 | Severity 1 → 5 参数阶梯 |
| :--- | :--- | :--- |
| 1. 高斯噪声（`gaussian_noise`） | 相机传感器暗电流 / 低照度增益噪点 | $\sigma \in [0.02, 0.05, 0.08, 0.12, 0.18]$（归一化像素域） |
| 2. 运动/散焦模糊（`motion_defocus_blur`） | 高速轧制传输抖动 / 镜头景深偏移 | 核长/半径 $k \in [3, 5, 7, 11, 15]$（运动方向角确定性采样） |
| 3. 光照亮度与对比度漂移（`illumination_shift`） | 车间光源老化 / 金属表面镜面强反光 | 对比度缩放 $\alpha \in [0.85, 0.70, 0.55, 0.42, 0.30]$ + 局部伽马/渐变亮斑 |
| 4. 随机局部块遮挡（`random_occlusion`） | 产线灰尘、水滴、油污附着 | 遮挡面积比 $\in [2\%, 5\%, 10\%, 15\%, 22\%]$（随机 1–4 块不规则/矩形污渍） |
| 5. 低分辨率 JPEG 压缩（`low_res_jpeg`） | 产线边缘端带宽受限 | 下采样倍率 $\in [1.25\times, 1.5\times, 2.0\times, 2.5\times, 3.0\times]$ + JPEG 质量 $[75, 60, 45, 30, 18]$ |

输出指标：各退化 1–5 级衰减曲线、平均退化保持率 $\text{mRR} = \frac{1}{25}\sum_{c=1}^{5}\sum_{s=1}^{5} \frac{M_{c,s}}{M_{\text{clean}}}$，并专门对比 **STL 分类** vs **DC-MTNet 多任务分类** 在强退化下的抗崩溃能力。

---

## 7. SCI 一区 7 大核心实验完整配置矩阵

> **分阶段推进策略**：第一波先在体量适中的 **NEU-Seg** 与 **KolektorSDD2** 上跑通 `E1`、`E2`、`E3` 验证核心机理曲线与涨点；站稳后立即在 Featurize 云端铺开 **Magnetic Tile**、**Severstal Steel** 及全部 `E1–E7` 完整实验。

| 实验编号 | 实验模块 | 配置文件路径规划（`configs/experiments/`） | 数据集覆盖 | 骨干与方法矩阵 | 种子数 | 对应论文图/表 |
| :---: | :--- | :--- | :--- | :--- | :---: | :--- |
| **E1** | **SOTA 全面对比与跨骨干泛化** | `e1_sota_stl.yaml`<br>`e1_sota_mtl_arch.yaml`<br>`e1_sota_mtl_opt.yaml`<br>`e1_cross_backbone.yaml` | 4 核心集（NEU-Seg / MT / KolektorSDD2 / Severstal）+ 可选第 5 集（PKU-Market-PCB，双任务 `[cls, det]`） | **所有 E1 实验 `use_mask_guided_assign: false`（绝对公平）**<br>**STL 基线**：独立 ConvNeXt-Cls；UNet++ / DeepLabV3+ / SegFormer-B0；轻量 YOLO/FCOS-STL<br>**MTL 架构基线**（对应综述 §三(五)3）：Hard-Sharing、Cross-Stitch [50]、MTAN [49]、Residual Adapters [51]、Polyhistor-style [52]<br>**MTL 优化基线**（对应综述 §三(五)2）：Equal、UW [47]、GradNorm [48]、DWA [49]、PCGrad [45]、CAGrad<br>**跨骨干验证**：`ConvNeXt-Tiny` / `Swin-Tiny` / `ResNet34` / `MobileNetV3-Large` | 3 种子 `[42, 3407, 2026]` | 主结果大表（Table 1–3）+ $\Delta_m$ 汇总 |
| **E2** | **精细消融与超参敏感性** | `e2_ablation_components.yaml`<br>`e2_ablation_attention.yaml`<br>`e2_ablation_tasks.yaml`<br>`e2_ablation_mask_assign.yaml`<br>`e2_sensitivity_pareto.yaml` | NEU-Seg + Magnetic Tile（核心消融）+ KolektorSDD2（复核） | **累加消融**：Hard-Sharing → `+Low-Rank` → `+Haar DWT` → `+Strip DWConv` → `+L_orth (W_up互正交+类内正交)` → `+GCTI` → `+LCGR` → `+RPW`<br>**掩码先验专项消融**：`use_mask_guided_assign: false` vs `true`<br>**注意力正面替换**：将 FODA 替换为 `SE` [23] / `ECA` [24] / `CBAM` [25] / `CA` / `SimAM`<br>**任务组合消融**：`[cls]`, `[seg]`, `[det]`, `[cls,seg]`, `[cls,det]`, `[seg,det]`, `[cls,seg,det]`<br>**超参敏感性**：$r \in \{8,16,32,64\}$、$\tau \in \{0.0,-0.05,-0.1,-0.2\}$、$\lambda_{\text{orth}} \in \{0, 0.01, 0.05, 0.1, 0.2\}$ | 3 种子（超参扫描可用主种子+关键点 3 种子） | 消融表（Table 4–5）+ 精度-参数帕累托图 |
| **E3** | **核心机理量化诊断** | `e3_diagnostics.yaml` | NEU-Seg + Magnetic Tile + KolektorSDD2 | 1. Stage 1–4 梯度余弦曲线 & 冲突率（Hard-Sharing vs PCGrad vs LCGR）<br>2. Stage 1–4 跨任务 CKA 解耦相似度矩阵（Hard-Sharing vs +Adapter vs +FODA+$\mathcal{L}_{\text{orth}}$）<br>3. 门控交互系数 $\alpha_{j \to t}^{(s)}$ 演进分析 | 与 E1/E2 共用权重（零额外训练） | 机理核心图（Fig. 3–4） |
| **E4** | **Industrial-C 退化鲁棒性评测** | `e4_industrial_c.yaml` | NEU-Seg + Magnetic Tile + KolektorSDD2 | 5 类退化 × 5 级强度，对比 `STL` vs `Hard-Sharing` vs `MTAN` vs `PCGrad` vs `DC-MTNet` | 3 种子权重纯推理评测 | 退化衰减曲线图（Fig. 5）+ mRR 汇总表 |
| **E5** | **数据稀缺（少样本）与跨域迁移** | `e5_fewshot_ratio.yaml`<br>`e5_cross_domain.yaml` | 稀缺性：NEU-Seg & KolektorSDD2<br>跨域：`Severstal → NEU-Seg` | **标注比例**：10% / 25% / 50% / 100% 训练数据分层子集（同样固化于 `data/splits/`）<br>**跨域迁移**：Severstal 多任务预训练权重迁移微调至 NEU-Seg（vs ImageNet 预训练） | 3 种子 | 少样本曲线（Fig. 6）+ 跨域迁移表 |
| **E6** | **推理效率与边缘部署基准** | `e6_efficiency_profile.yaml` | 标准输入 `256×256` & `512×512` & `256×1024` | 统一实测 `Params(M)`、`FLOPs(G)`、`Peak VRAM(MB)`、`FPS(Batch=1)`：对比“三套单任务模型串联” vs `Cross-Stitch` vs `MTAN` vs `DC-MTNet`（4 种骨干） | 单机同卡统一测速 | 效率部署表（Table 6） |
| **E7** | **统计显著性、可视化与 Failure Cases** | `e7_stats_and_vis.yaml` | 全部 4 个数据集 | 1. 多种子 `Mean ± Std` + 样本级配对 `Wilcoxon`（`fg-Dice`，仅真实缺陷图）/ `McNemar`（`Cls` 多数投票）/ 1,000 次 `Bootstrap 95% CI` 自动汇总脚本<br>2. 6 联可视化图（原图 / GT / Hard-Sharing / DC-MTNet / 分类 Grad-CAM / 分割 Haar 高频图）<br>3. Top-20 Failure Cases 专项剖析图板 | 全量 3 种子 + 样本级统计汇总 | 显著性星号标注 + 视觉对比图（Fig. 7）+ 失败案例图（Fig. 8） |

---

## 8. 本地 Windows 与 Featurize 云端算力协作规范

### 8.1 环境分工边界

| 环境 | 硬件 | 职责边界 | 典型命令 |
| :--- | :--- | :--- | :--- |
| **本地 Windows** | RTX 3050 Ti Laptop（4 GB VRAM） | **仅做代码开发、静态检查与 1-batch 虚拟张量 Dry-Run 单元测试**，不跑任何正式训练 | `pytest tests/ -v` |
| **Featurize Linux 云端** | 云端大显存 GPU（RTX 3090 / 4090 / A100 等） | 负责全部数据集划分生成、正式训练、3 种子批量实验、Industrial-C 评测与诊断出图 | `bash scripts/featurize/run_train.sh ...` |

### 8.2 跨平台工程硬约束

1. **路径管理**：全仓库严禁硬编码 Windows 反斜杠或服务器绝对路径，统一使用 `pathlib.Path`；数据集根目录通过 YAML `data.root` 配置，并支持 CLI `--data-root /home/featurize/data` 一键覆写。
2. **混合精度、梯度累积与断点续训**：
   - 训练引擎默认开启 `torch.amp.autocast('cuda', dtype=torch.float16)`（支持 `bf16` 配置项）并原生支持 `train.grad_accum_steps`（例如 24 GB 云端卡训 Severstal `256×1024` 使用 `batch_size=4, grad_accum_steps=4` 等效 `BS=16`）。
   - **差异化训练轮次预算**：小中体量数据集（`NEU-Seg`、`KolektorSDD2`：100 Epochs；`Magnetic-Tile`、`PKU-Market-PCB`：120 Epochs），大样本宽幅数据集（`Severstal Steel`：50–60 Epochs，带 Cosine Annealing 与 5-Epoch Linear Warmup）。
   - 每个 Epoch 保存 `last.pth`（含 `model`、`optimizer`、`scheduler`、`scaler`、`weighter`、`rectifier`、`epoch`、`best_score`、`rng_state` 与 `dataloader_generator_state`）与 `best.pth`，支持 `--resume outputs/<exp>/last.pth` 断点无损续训（不重放 Epoch 0 洗牌顺序）。
3. **日志与产物结构**：每次实验自动写入独立目录 `outputs/<exp_name>/seed_<seed>/`，包含：
   - `config_resolved.yaml`（固化本次运行全部超参快照）
   - `metrics_epoch.csv`（全轮次全任务训练/验证指标）
   - `grad_conflicts.csv`（Stage 1–4 逐轮次梯度余弦与冲突率）
   - `tensorboard/`（TensorBoard 实时监控曲线）
   - `test_summary.json`（测试集最终全指标与效率数据，供多随机种子汇总与统计检验脚本自动读取）
4. **本地 Dry-Run 验收门禁（后续编码阶段每写完模块必过）**：
   - `tests/test_mask_to_box.py`：合成细长斜向划痕、断裂裂纹、1 px 微噪点、空图掩码，验证形态学派框、去噪、合并与标签一致性；
   - `tests/test_backbones_and_foda.py`：4 骨干 × 3 分辨率（`256×256`、`512×512`、`256×1024`）× 7 种任务子集前向张量维度断言 + 参数占比 `<5%` 断言；
   - `tests/test_loss_and_rectifier.py`：1-batch 虚拟张量（CPU & RTX 3050 Ti CUDA AMP）跑通前向 + `L_orth` + `RPW` + `LCGR` 分层反向传播与参数更新，断言无 `NaN/Inf`、各 Stage 梯度余弦日志正确产生、单步 `optimizer.step()` 后参数确实更新。

---

## 9. 分阶段实施路线图（待确认本设计后依次推进）

- **Phase 1（数据与划分基础设施）**：实现 `utils/seed.py`、`utils/config.py`、`data/mask_to_box.py`、`scripts/generate_splits.py`、`data/datasets.py`、`data/corruptions.py` 及对应本地单元测试。
- **Phase 2（核心模型与 FODA 架构）**：实现 `models/backbones/`（4 骨干）、`models/adapters/`（FODA + 2D Haar DWT/IDWT + Strip DWConv + $\mathcal{L}_{\text{orth}}$ + GCTI）、`models/heads/`（Cls + SegFPN + FCOSLite）、`models/mtl_net.py`，完成本地 1-batch 全组合 Dry-Run 校验。
- **Phase 3（优化层、基线库与训练诊断引擎）**：实现 `losses/`、`optim/`（LCGR + RPW + PCGrad/CAGrad/UW/GradNorm/DWA）、`models/baselines/`（Cross-Stitch / MTAN / Residual Adapters / Polyhistor / 注意力替换）、`metrics/`、`engine/`（Trainer / Evaluator / Diagnostics），完成端到端 1-epoch 虚拟数据 Dry-Run。
- **Phase 4（配置文件与 Featurize 云端交付）**：补齐 `configs/` 全部 YAML 与 `scripts/featurize/` 一键环境安装、数据划分、多实验批量运行与统计汇总脚本，上线 Featurize 启动首批 NEU-Seg & KolektorSDD2 实验。

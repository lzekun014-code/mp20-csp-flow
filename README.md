# CrystalFlow-CSP: Periodic Conditional Flow Matching for Crystal Structure Prediction on MP-20

本项目面向课程考核任务《基于化学组成的晶体结构预测（CSP）》，设计并实现了基于**周期条件流匹配（Periodic Conditional Flow Matching）**的端到端晶体结构生成模型 **`CrystalFlow-CSP`**，在标准 **MP-20** 数据集（`train: 27,136 / val: 9,047 / test: 9,046`）上完成了数据处理、模型训练、验证集消融、全量测试集结构生成与 `pymatgen StructureMatcher` 性能评估。

详细原理、实验设计与误差剖析见完整实验报告：[REPORT.md](REPORT.md)。

---

## 1. 方法核心特性

给定化学组成（元素种类与原子数目 $A = (Z_1, \dots, Z_N)$），模型联合生成规范晶格参数 $k \in \mathbb{R}^6$ 与周期分数坐标 $F \in \mathbb{T}^{N \times 3} = [0, 1)^{N \times 3}$：

1. **Niggli 规范晶格与旋转不变性（$O(3)$）**：训练前对原始原胞执行 Niggli 约化，采用尺度归一化 6 维晶格表示 $(\ln(a/N^{1/3}), \ln(b/N^{1/3}), \ln(c/N^{1/3}), \alpha, \beta, \gamma)$，并在网络内部通过旋转不变的 Gram 度量张量 $G = L L^\top / N^{2/3}$ 及 27 近邻周期最小镜像 3D 欧氏距离 $d_{\min}$ 注入几何信息。
2. **平环面 $\mathbb{T}^3$ 零均值测地流匹配（周期平移不变性）**：对分数坐标采用最短环面位移 $\Delta F = \mathrm{wrap}(F_1 - F_0)$，并扣除每晶体全局平动均值 $u_t^F = \Delta F - \frac{1}{N}\sum_i \Delta F_i$（消除冗余全局平移模态），配合多频傅里叶周期边编码 $[\sin(2\pi m \Delta f_{ij}), \cos(2\pi m \Delta f_{ij})]_{m=1}^{16}$ 严格满足周期平移不变性与原子置换等变性。
3. **高效 `CrystalFlowCSPNet` 架构与 ODE 采样**：6 层门控消息传递 + 边偏置多头自注意力 + AdaLN-Zero 时间调制（`8.48M` 参数），支持 GPU 常驻张量零开销训练（RTX 4090 上 250 epochs 仅耗时 `24.2 min`）及反退火（anti-annealing）ODE 快速采样。

---

## 2. MP-20 全量测试集（9,046 晶体）核心结果

严格采用文献标准 `pymatgen` 匹配口径 `StructureMatcher(stol=0.5, angle_tol=10, ltol=0.3)` 对全量 9,046 个测试晶体原始 CIF 进行评估：

| 推理配置 | 结构有效率 (`Valid@1`) | `MatchRate@1` (↑) | `RMSE@1` (↓) | `MatchRate@5` (↑) | `RMSE@5` (↓) | 晶格长度 MAE (Å) | 晶格角度 MAE (°) |
|---|---:|---:|---:|---:|---:|---:|---:|
| 纯 ODE 基线 (`Euler 100, eta=0`) | **99.05%** | 28.01% | 0.3346 | — | — | 0.5735 | 8.250 |
| **验证选优 (`Euler 200, eta=15`)** | 93.00% | **35.52%** | **0.2873** | **60.21%** | **0.2203** | **0.5644** | **7.959** |

按单胞原子数分层表现（`Euler 200, eta=15`）：

| 单胞原子数 | 样本数 | `MatchRate@1` | `RMSE@1` | `MatchRate@5` | `RMSE@5` |
|---|---:|---:|---:|---:|---:|
| `1–4` atoms | 1,852 | **70.25%** | 0.2612 | **88.28%** | **0.1260** |
| `5–8` atoms | 2,085 | 43.65% | 0.2752 | 72.90% | 0.2026 |
| `9–12` atoms | 2,193 | 25.90% | 0.3101 | 57.59% | 0.2658 |
| `13–16` atoms | 1,495 | 17.53% | 0.3747 | 39.80% | 0.3527 |
| `17–20` atoms | 1,421 | 12.10% | 0.3412 | 30.54% | 0.3235 |

<p align="center">
  <img src="outputs/figures/fig2_matchrate_by_size.png" width="88%" alt="MP-20 Test MatchRate and RMSE by Unit-Cell Size"/>
</p>

---

## 3. 目录结构

```text
mp20-csp-flow/
├── README.md                              # 项目简介与一键复现指南
├── REPORT.md                              # 完整实验结果与分析报告
├── requirements.txt                       # Python 依赖清单
├── src/
│   ├── preprocess.py                      # MP-20 CIF 并行解析、Niggli 约化与张量缓存
│   ├── geometry.py                        # 环面算子、规范晶格矩阵、27 近邻最小镜像距离与解码
│   ├── model.py                           # CrystalFlowCSPNet 对称性保持周期图神经网络
│   ├── train.py                           # GPU 常驻零开销条件流匹配训练与 EMA 保存
│   ├── run_ablation.py                    # 验证集 ODE 步数/积分器/反退火系数消融脚本
│   ├── sample_and_eval.py                 # 批量 ODE 采样与 StructureMatcher 并行评估
│   └── plot_results.py                    # 训练曲线、分层指标、晶格对角图与消融图绘制
└── outputs/
    ├── train_history.csv                  # 250 epochs 训练与验证 EMA 损失日志
    ├── train_summary.json                 # 模型参数量、耗时与最佳检查点摘要
    ├── val_ablation_summary.json          # 验证集 12 组采样消融结果
    ├── metrics_test_pure_ode.json         # 全量测试集纯 ODE 基线指标
    ├── metrics_test_final.json            # 全量测试集最终评估指标 (K=1 & K=5)
    ├── figures/                           # 4 幅 300 DPI 高清分析图
    └── sample_cifs/                       # 20 组测试集生成结构与真值 CIF 对照样例
```

---

## 4. 环境配置与复现步骤

### 4.1 安装依赖

建议使用 Python 3.10–3.12 及 CUDA 版 PyTorch：

```bash
pip install -r requirements.txt
```

### 4.2 准备数据与预处理

将课程提供的 `mp_20.zip` 解压至 `data/mp_20/`（包含 `train.csv`、`val.csv`、`test.csv`），执行并行预处理：

```bash
python src/preprocess.py \
  --data_dir data/mp_20 \
  --out_dir data/cache \
  --workers 20
```

### 4.3 训练模型

单张 RTX 4090 上 250 epochs 总计约 24 分钟，自动保存验证集最优 EMA 权重至 `checkpoints/best_ema.pt`：

```bash
python src/train.py \
  --cache_dir data/cache \
  --ckpt_dir checkpoints \
  --out_dir outputs \
  --epochs 250 \
  --batch_size 512 \
  --val_every 5 \
  --hidden_dim 256 \
  --edge_dim 128 \
  --num_layers 6 \
  --num_heads 8 \
  --lr 1.2e-3 \
  --lambda_lat 1.0 \
  --lambda_frac 15.0
```

### 4.4 验证集采样消融（不接触测试集）

```bash
python src/run_ablation.py \
  --ckpt checkpoints/best_ema.pt \
  --cache_dir data/cache \
  --out_dir outputs \
  --max_crystals 1000 \
  --workers 20
```

### 4.5 全量 MP-20 测试集结构生成与评估

```bash
# 1) 纯 ODE 基线 (K=1)
python src/sample_and_eval.py \
  --ckpt checkpoints/best_ema.pt \
  --cache_dir data/cache \
  --out_dir outputs \
  --split test --steps 100 --eta 0.0 --method euler --num_samples 1 \
  --batch_size 512 --workers 20 --tag test_pure_ode --save_sample_cifs 0

# 2) 验证选优配置 (K=5，同时报告 MatchRate@1/RMSE@1 与 MatchRate@5/RMSE@5)
python src/sample_and_eval.py \
  --ckpt checkpoints/best_ema.pt \
  --cache_dir data/cache \
  --out_dir outputs \
  --split test --steps 200 --eta 15.0 --method euler --num_samples 5 \
  --batch_size 512 --workers 20 --tag test_final --save_sample_cifs 20

# 3) 生成全套分析图
python src/plot_results.py --out_dir outputs --fig_dir outputs/figures --test_tag test_final
```

---

## 5. 参考文献

- Jiao et al., *Crystal Structure Prediction by Joint Equivariant Diffusion (DiffCSP)*, NeurIPS 2023.
- Miller et al., *FlowMM: Generating Materials with Riemannian Flow Matching*, ICML 2024.
- Luo et al., *CrystalFlow: A Flow-Based Generative Model for Crystalline Materials*, Nature Communications 16, 9267 (2025).

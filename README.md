# Learning-Augmented Weighted K-Means Clustering (学习增强加权 K-Means 聚类)

本项目围绕**学习增强加权聚类（Learning-Augmented Weighted K-Means / K-Medians Clustering）**展开算法实现与实验评估，融合了**带噪预言机（Noisy Oracle）引导的采样加权聚类**、**三角不等式与 DCT 多分辨率边界加速 K-Means（Lloyd / Elkan / Hamerly / ECO / Stepwise / MARIGOLD）**以及**粒球聚类（Granular-Ball Clustering, GBC）**等方法，并在多个经典 UCI 数据集与百万级高维数据集（SIFT1M、DEEP1M、GIST、HIGGS 等）上对聚类代价、运行时间、内存开销及加权聚类指标进行系统对比。

---

## 目录结构

```text
weighted-kmeans-clustering/
├── algorithms/                         # 核心聚类与加速算法实现
│   ├── learning_augmented/             # 学习增强（Learning-Augmented）与采样加权聚类核心模块
│   │   ├── _new2023code.py             # 核心加权/非加权 LA-KMeans 算法、带噪 Oracle、Recall 与加权评估指标
│   │   ├── 采样main.py                 # 基于采样的学习增强加权聚类算法（Ours / Ours1_weight / Ours1_weight_2 / Ours2）
│   │   ├── 采样_code_.py               # 采样聚类辅助计算、K-Means/K-Medians 代价与基线算子
│   │   ├── _new2022code.py             # 2022 版加权学习增强 K-Means 算法（w_algo2new 等）
│   │   ├── _2023code.py                # 2023 版学习增强 K-Means & K-Medians 基线实现
│   │   └── _2022code.py                # 2022 版学习增强 K-Means 基础基线实现
│   │
│   ├── kmeans_variants/                # 经典与加速 K-Means 变体及 DCT 频域变换
│   │   ├── kmeans_common_func.py       # 欧氏距离、加权欧氏距离（w_euclidean_distance）与收敛判定工具
│   │   ├── kmeans_Lloyd.py             # 标准 Lloyd K-Means 手动实现（支持统计距离计算次数与迭代耗时）
│   │   ├── kmeans_elkan.py             # Elkan 三角不等式上下界加速 K-Means
│   │   ├── kmeans_hamerly.py           # Hamerly 紧致下界加速 K-Means
│   │   ├── kmeans_elkan_hamerly.py     # Elkan-Hamerly 混合边界加速 K-Means
│   │   ├── kmeans_eco.py               # ECO 多层级 DCT 能量边界裁剪 K-Means
│   │   ├── kmeans_stepwise.py          # Stepwise 分步多分辨率 DCT K-Means
│   │   └── transform_dct.py            # 1D/2D 离散余弦变换（DCT）与截断特征能量和计算
│   │
│   ├── granular_ball/                  # 粒球聚类（Granular-Ball Clustering, GBC）模块
│   │   ├── ball_divide_cluster_final.py# 粒球划分、合并与聚类标签生成（divide_ball_GBC_y）
│   │   └── GBC/
│   │       ├── __init__.py
│   │       ├── GranularBallGeneration.py           # 粒球生成、中心一致性准则分裂与稀疏度控制
│   │       └── HyperBallClustering_acceleration_note.py # 超球聚类加速与二维粒球可视化
│   │
│   └── marigold/                       # MARIGOLD 多分辨率加速 K-Means（Python 封装 + C++ 核心）
│       ├── __init__.py                 # 导出 MARIGOLD 类与 marigold() 接口
│       ├── marigold.py                 # 基于 ctypes 的零拷贝 NumPy -> C++ 动态库调用封装
│       └── src/                        # C++ 源码与预编译动态库（marigold.dll / marigold.so）
│           ├── runner.cpp              # C ABI 导出入口（run / clear）
│           ├── kmeans_runner.cpp       # K-Means 运行调度器
│           ├── dataset.cpp             # 数据集内存指针封装
│           ├── interfaces/interface_kmeans.hpp
│           ├── kmeans_utils/utils.cpp
│           └── strategies/marigold_kmeans_strategy.cpp
│
├── metrics/                            # 聚类质量评价指标
│   ├── evaluation.py                   # 外部指标：基于匈牙利匹配（Munkres）的 ACC、F1、ARI、NMI
│   └── dbi_ch.py                       # 加权内部指标扩展：weight_calinski_harabasz_score、weight_davies_bouldin_score
│
├── experiments/                        # 实验主程序与批量评测脚本
│   ├── 2025alpha_experiment_kmeans1.py # 主实验脚本：多数据集下加权 LA-KMeans 与各加速算法的代价/时间/指标对比
│   ├── 可扩展实验.py                   # 可扩展性实验：不同数据规模与维度下的时间与内存评测
│   ├── 超参数a.py                      # 超参数敏感性实验：不同超参数 alpha / 权重分布参数对比
│   ├── alpha_experiment_kmedians.py    # 学习增强 K-Medians 错误率 alpha 对比实验
│   ├── 学长的alpha_experiment_kmeans.py# 学习增强 K-Means 基础基线 alpha 对比实验
│   ├── time_1.py                       # 聚类算法运行时间专项测试脚本
│   ├── main.py                         # 粒球聚类（GBC）数据集批量评测与聚类散点图可视化入口
│   ├── 2022graph.py                    # 基于图结构（NetworkX）的 2022 聚类实验
│   ├── new2022权重code.py              # 2022 加权图聚类对比实验
│   ├── new2023权重code.py              # 2023 加权图聚类对比实验
│   └── run_experiments.sh              # 多数据集自动化批量实验 Shell 脚本
│
├── datasets/                           # 数据集工具与配置说明（不含 20.7GB 原始数据文件）
│   ├── README.md                       # 数据集清单、维度规格与本地目录软链接配置指南
│   ├── 01gen_zifp_queries.py           # Zipf 分布加权查询与样本频率生成脚本
│   └── clean_hdf5_dataset.py           # HDF5 数据集冗余键清理脚本
│
├── notebooks/                          # 实验结果交互式分析
│   └── kmeans_results_MARIGOLD.ipynb   # MARIGOLD 与 K-Means 变体实验结果可视化分析 Notebook
│
├── results/                            # 历次实验输出 CSV 与召回率结果汇总
│   ├── latest/                         # 最新实验代价、耗时与 CH 指标结果
│   ├── recall/                         # 各数据集（audio / gist / notre / sun）召回率结果
│   └── exp1/ ... exp5/                 # 第 1~5 轮多数据集（含 SIFT1M、DEEP1M、HIGGS 等）对比结果
│
├── archive/
│   └── legacy/                         # 早期阶段版本代码归档（保留历史版本备查）
│
├── requirements.txt                    # Python 依赖包列表
└── .gitignore                          # Git 忽略规则
```

---

## 环境配置

建议使用 Python 3.10 ~ 3.12 环境：

```bash
pip install -r requirements.txt
```

> **提示**：各实验脚本头部已内置跨目录模块路径引导（自动将 `algorithms/*` 与 `metrics/` 加入 `sys.path`），克隆仓库后无需额外设置 `PYTHONPATH` 即可直接运行任意实验脚本。

---

## 快速开始

### 1. 使用内置数据集（如 `mnist` digits）直接运行主实验

```bash
python experiments/2025alpha_experiment_kmeans1.py --dataset mnist --err 0 --k 1
```

常用命令行参数说明：
- `--dataset`：数据集名称（如 `mnist`, `iris`, `wine`, `mushroom`, `waveform`, `sun`, `audio`, `notre`, `gist`, `sift1M`, `deep1M`, `HIGGS` 等）
- `--err`：错误率实验模式（`0` 表示遍历多组 Oracle 错误率 `pvals`，`1` 表示固定错误率测试不同聚类簇数或其他变量）
- `--k`：簇数模式（`1` 表示固定 `k=20`，`0` 表示遍历 `k ∈ [10, 20, 30, 40, 50]`，输出带 `kk` 前缀的结果文件）
- `--nPortion`：数据集采样比例（默认 `1.0`，`gist` 默认取 `0.01`）
- `--nTrials` / `--numIter`：实验组数与重复平均迭代次数
- `--seed`：随机种子（默认 `2022`）

### 2. 运行可扩展性与超参数敏感性实验

```bash
# 可扩展性评测
python experiments/可扩展实验.py --dataset mnist --err 1 --k 1

# 超参数 alpha 实验
python experiments/超参数a.py --dataset mnist --err 1 --k 1

# 批量执行多数据集实验（Bash / Git Bash / Linux）
bash experiments/run_experiments.sh
```

### 3. 调用或重新编译 MARIGOLD C++ 动态库

`algorithms/marigold/src/` 下已附带 Windows (`marigold.dll`) 与 Linux (`marigold.so`) 预编译动态库，可直接通过 Python 调用：

```python
import numpy as np
from algorithms.marigold import marigold

X = np.random.rand(1000, 32)
centroids, labels, inertia, n_iter = marigold(X, n_clusters=10, n_init=5)
```

如需在目标平台重新编译 C++ 核心库：

```bash
# Linux
g++ -shared -fPIC -O3 -std=c++17 algorithms/marigold/src/runner.cpp -o algorithms/marigold/src/marigold.so

# Windows (MinGW-w64)
g++ -shared -O3 -std=c++17 -DBUILD_LIB algorithms/marigold/src/runner.cpp -o algorithms/marigold/src/marigold.dll
```

### 4. 加权内部评价指标扩展 (`metrics/dbi_ch.py`)

- `algorithms/learning_augmented/_new2023code.py` 内置了可直接调用的加权评价函数：`weighted_silhouette_score`、`weighted_DBI`、`weighted_CH`、`weighted_nmi`、`weighted_adjusted_rand_score` 及 `weighted_acc_with_hungarian`。
- `metrics/dbi_ch.py` 同时保存了基于 `scikit-learn` `metrics/cluster/_unsupervised.py` 扩展的 `weight_calinski_harabasz_score` 与 `weight_davies_bouldin_score` 源码实现。

---

## 版本整理与归档说明

在将本地研究目录归纳至本仓库时，做了以下规范化整理：
1. **冲突副本去重与主版本对齐**：原目录因 OneDrive 同步产生的 `*-Fool` 文件（修改时间集中在 2025 年 6 月至 11 月，包含加权欧氏距离、`Ours1_weight_2`、加权评价指标与边界条件修复）已统一恢复为正式文件名作为主代码；较早期的同名文件统一保留至 `archive/legacy/` 备查。
2. **冗余与大文件过滤**：排除了重复备份目录/压缩包（`allcode/`、`allcode.zip`、`实验结果2.zip`）、临时草稿脚本（`草稿*`）、`__pycache__` 缓存以及 20.7 GB 原始数据集文件（数据集配置方式详见 [`datasets/README.md`](datasets/README.md)）。

# 数据集准备与工具说明 (`datasets/`)

本目录仅存放**数据集预处理与加权查询分布生成脚本**，不包含原始大规模数据集文件（约 20.7 GB，已通过 `.gitignore` 忽略）。

## 1. 工具脚本

| 文件 | 说明 |
| :--- | :--- |
| `01gen_zifp_queries.py` | 生成符合 **Zipf 分布** 的查询索引与样本权重/扰动数据，用于模拟真实非均匀加权聚类场景。 |
| `clean_hdf5_dataset.py` | HDF5 数据集清理工具（`delete_all_except_dataset`），仅保留指定的 `DataSet` 键以精简存储。 |

## 2. 实验支持的数据集清单

实验主脚本（如 `experiments/2025alpha_experiment_kmeans1.py`、`可扩展实验.py`、`超参数a.py`）默认从仓库根目录下的 `学习增强加权聚类数据集/` 读取本地数据文件（`mnist` 除外，直接调用 `sklearn.datasets.load_digits`）：

### 大规模高维特征数据集（HDF5 / CSV 格式）
- **`audio.hdf5`**：52,387 × 192（音频特征数据集，HDF5 键名 `DataSet`）
- **`sun.hdf5`**：78,106 × 512（SUN 场景视觉特征数据集，HDF5 键名 `DataSet`）
- **`notre.hdf5`**：331,668 × 128（Notre Dame 图像特征数据集，HDF5 键名 `DataSet`）
- **`sift1M.hdf5`**：998,999 × 128（SIFT 1M 局部特征向量，HDF5 键名 `DataSet`）
- **`deep1M.hdf5`**：999,000 × 256（DEEP 1M 深度视觉特征，HDF5 键名 `DataSet`）
- **`gist.hdf5`**：1,000,000 × 960（GIST 全局图像特征，HDF5 键名 `DataSet`）
- **`glove.hdf5` / `enron.hdf5` / `msong.hdf5`**：词向量、邮件与百万歌曲高维数据集
- **`HIGGS.csv` / `HIGGS.hdf5`**：11,000,000 × 27（UCI 高能物理粒子分类/聚类数据集）

### 经典 UCI / 基准数据集（TXT / MAT 格式，首列为标签，其余列为特征）
- `iris.txt`、`wine.txt`、`dermatology.txt`、`mushroom.txt`（及 `zscore_mushroom.mat`）
- `waveform.txt`、`twonorm.txt`、`spambase.txt`、`magic.txt`、`arrhythmia.txt`
- `hill-valley_train.txt`、`image-segmentation_test.txt`、`chart_Input.txt`
- `phy/phy.dat`（KDD Cup Physics 数据集）、`test/test`（CIFAR-10 测试批次 pickle 文件）

## 3. 本地运行放置方式

在本地克隆仓库后，可将原有 `学习增强加权聚类数据集` 目录软链接或复制到仓库根目录：

```powershell
# Windows PowerShell 创建目录联接（无需重复占用 20GB 磁盘空间）
New-Item -ItemType Junction -Path ".\学习增强加权聚类数据集" -Target "C:\Users\86189\OneDrive\python\k-mean加权聚类\学习增强加权聚类数据集"
```

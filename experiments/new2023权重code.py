import sys as _sys, pathlib as _pathlib
_REPO_ROOT = _pathlib.Path(__file__).resolve().parents[1]
for _d in (_REPO_ROOT, _REPO_ROOT / 'algorithms' / 'learning_augmented', _REPO_ROOT / 'algorithms' / 'kmeans_variants', _REPO_ROOT / 'algorithms' / 'granular_ball', _REPO_ROOT / 'algorithms' / 'marigold', _REPO_ROOT / 'metrics'):
    if str(_d) not in _sys.path:
        _sys.path.insert(0, str(_d))

import networkx as nx 
import numpy as np 
from _2023code import *
import sklearn
from sklearn.metrics.pairwise import euclidean_distances
from sklearn.cluster import KMeans
import matplotlib.pyplot as plt

# load graph #1 to form oracle
print('loading graphs')

g1 = nx.read_edgelist(r"C:\Users\86189\OneDrive\Typora\深度学习\k-means加权聚类\supplementary_augmented_kmeans\datasets\graph1.txt",create_using=nx.DiGraph(), nodetype = int).to_undirected()
adj_matrix1 = nx.adjacency_matrix(g1)

# load graph #5 for testing
g5 = nx.read_edgelist(r"C:\Users\86189\OneDrive\Typora\深度学习\k-means加权聚类\supplementary_augmented_kmeans\datasets\graph5.txt",create_using=nx.DiGraph(), nodetype = int).to_undirected()
adj_matrix5 = nx.adjacency_matrix(g5)

# get embeddings
print('getting graph embeddings')
embedding = sklearn.manifold.SpectralEmbedding(affinity = 'precomputed',n_components=2)
output1 = embedding.fit_transform(adj_matrix1)
output5 = embedding.fit_transform(adj_matrix5)
# 初始化
# np.random.seed(0)
# points = np.random.rand(100, 2) * 10
points=output5
k = 4
d = 2
oracle_labels = np.zeros(points.shape[0])

kmeans = KMeans(n_clusters=k, random_state=0)

# 拟合模型
kmeans.fit(points)

# 获取聚类标签和中心
labels = kmeans.labels_
centers = kmeans.cluster_centers_
min_cost = float('inf')
for p in np.linspace(.01, .15, 15):
	centers = algo1(points, labels.astype(int), k, p)
	labels, cost = k_means_cost(output5, centers)
	if cost < min_cost:
		min_cost = cost

# centers=algo1(points, oracle_labels, k, eps)

# 绘制散点图
# 绘制每个聚类的点
for i in range(k):
    plt.scatter(points[labels == i, 0], points[labels == i, 1], label=f'Cluster {i+1}')

# 绘制质心
plt.scatter(centers[:, 0], centers[:, 1], s=300, c='red', label='Centroids', marker='*')
# 绘制权重
# plt.scatter(points[:10, 0], points[:10, 1], color='blue', label='First 10 Points', marker='+')

plt.title('K-means Clustering with k=10')
plt.xlabel('Feature 1')
plt.ylabel('Feature 2')
plt.legend()
plt.grid(True)
plt.show()

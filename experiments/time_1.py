import sys as _sys, pathlib as _pathlib
_REPO_ROOT = _pathlib.Path(__file__).resolve().parents[1]
for _d in (_REPO_ROOT, _REPO_ROOT / 'algorithms' / 'learning_augmented', _REPO_ROOT / 'algorithms' / 'kmeans_variants', _REPO_ROOT / 'algorithms' / 'granular_ball', _REPO_ROOT / 'algorithms' / 'marigold', _REPO_ROOT / 'metrics'):
    if str(_d) not in _sys.path:
        _sys.path.insert(0, str(_d))

import os
# 在导入任何库之前设置环境变量，限制线程数为1
os.environ['OMP_NUM_THREADS'] = '1'      # 对于OpenMP
os.environ['MKL_NUM_THREADS'] = '1'      # 对于MKL库
os.environ['OPENBLAS_NUM_THREADS'] = '1' # 对于OpenBLAS库
os.environ['NUMEXPR_NUM_THREADS'] = '1'  # 对于NumExpr
import numpy as np 
from _new2023code import *
from sklearn.cluster import KMeans
import random
import csv
from sklearn.datasets import load_digits
# from sklearn.cluster import kmeans_plusplus as kpp
import matplotlib.pyplot as plt
import time
from sklearn.metrics import silhouette_score
import h5py
import argparse
parser = argparse.ArgumentParser()
# import os

# # 设置 OMP_NUM_THREADS 环境变量为 8
# os.environ['OMP_NUM_THREADS'] = '8'
parser.add_argument("--seed", type = int, help = "Seed", default = 2022)
parser.add_argument('--overwrite', action='store_true', help = "Whether to overwrite the output file")
parser.add_argument("--err", type = float, help = "True error rate", default = 0.2)
parser.add_argument("--nTrials", type = int, help = "NumTrials", default = 15)
parser.add_argument("--numIter", type = int, help = "Number of iterations for taking average", default = 20)
parser.add_argument("--dataset", type = str, help = "Datasets:phy, cifar10, mnist, sun, sift1M", default = 'sift1M')
parser.add_argument("--k", type = int, help = "Number of clusters", default = 10)
parser.add_argument("--nPortion", type = float, help = "Portion of the dataset used for clustering", default = 1)



args = parser.parse_args()

np.random.seed(args.seed)
random.seed(args.seed)
err = args.err
nTrials = args.nTrials
nIters = args.numIter
dataset = args.dataset
k = args.k

resultFileFormatted = dataset + 'KmeansResult.csv'
resultFileFormattedTime = dataset + 'KmeansResultTime.csv'

# load data
print('loading data')
if dataset == 'cifar10':
    data = unpickle(r"C:\Users\86189\OneDrive\Typora\深度学习\LA-Clustering-main\LA-Clustering-main\datasets\test\test")[b'data']
    np.random.shuffle(data)
    nPortion = int(len(data) * args.nPortion)
    test = data[-nPortion:]
elif dataset == 'phy':
    data = np.loadtxt(r"C:\Users\86189\OneDrive\Typora\深度学习\LA-Clustering-main\LA-Clustering-main\datasets\phy\phy.dat")
    nPortion = int(len(data) * args.nPortion)
    np.random.shuffle(data)
    test = data[-nPortion:,:]
elif dataset == 'mnist':
    data = load_digits().data
    nPortion = int(len(data) * args.nPortion)
    test = data[-nPortion:]
elif dataset == 'sun':#78105 * 511
    with h5py.File(r"C:\Users\86189\OneDrive\python\k-mean加权聚类\学习增强加权聚类数据集\sun.hdf5", 'r') as file:
    # 假设你想要读取的数据集名为 'dataset_name'
    # 请将 'dataset_name' 替换为实际数据集的名称
        data = file.get('DataSet')[()]
    nPortion = int(len(data) * args.nPortion)
    np.random.shuffle(data)
    test = data[-nPortion:,:]
elif dataset == 'sift1M':#998999 * 128
    with h5py.File(r"C:\Users\86189\OneDrive\python\k-mean加权聚类\学习增强加权聚类数据集\sift1M.hdf5", 'r') as file:
    # 假设你想要读取的数据集名为 'dataset_name'
    # 请将 'dataset_name' 替换为实际数据集的名称
        data = file.get('DataSet')[()]
    nPortion = int(len(data) * args.nPortion)
    np.random.shuffle(data)
    test = data[-nPortion:,:]
print("Dataset size:", len(test))
print("维度: ",test.shape[1])

a = 1
b = 10
c = test.shape[0]
weight = np.random.uniform(a, b, c)
# 参数a决定了分布的形状，a > 1
# a = 4
# sample_size = test.shape[0]
# weight = np.random.zipf(a, size=sample_size)

# 向上取整
weight_sum=0
for i in range(len(weight)):
    weight[i]=max(1,weight[i])
    weight[i]=np.ceil(weight[i])
    weight_sum +=weight[i]
weight = weight[::-1]
time_kpp = 0
weight = np.ones(test.shape[0])
print("weight: ",weight_sum)

start = time.time()
kmeans_scikit_10 = KMeans(n_clusters=k, init="k-means++",n_init=1,  random_state = args.seed).fit(test,weight)

# kmeans_scikit_10 = KMeans(n_clusters=k, init="k-means++",  n_init=1, random_state = args.seed).fit(test)
time_kpp = time.time() - start

n_iter = kmeans_scikit_10.n_iter_
print("迭代次数： ",n_iter)
pvals_det = np.linspace(1,n_iter , nTrials)
pvals_det2 = np.linspace(.01, 0.5, nTrials)
cost_kpp = w_k_means_cost(test,kmeans_scikit_10.cluster_centers_,weight)
# cost_kpp = k_means_cost(test,kmeans_scikit_10.cluster_centers_)[1]
# label = kmeans_scikit_10.labels_
opt_cost = []
det_time_count = []
silhouette_det = []
cost_det = []
best_a = []
det_time_count1 = []
new_cost_det = []
cost_det1 = []
new_det_time_count = []
yuan_det_time_count = []
yuan_new_cost_det = []
opt_time = []
flag = 0
for i in  pvals_det:
    
    print(f"进度：{flag/15*100}%")
    flag+=1
    det_lowest = float('inf')
    a = np.inf
    i = int(i)
    start = time.time()
    opt =  KMeans(n_clusters=k,init="k-means++",  n_init=1, max_iter= i , random_state = args.seed).fit(test,weight)
    opt_time.append(time.time() - start)
    label =opt.labels_
    opt_cost.append(w_k_means_cost(test, opt.cluster_centers_,weight ))
    
    # label = KMeans(n_clusters=k,init="k-means++",  n_init=1,max_iter= i , random_state = args.seed).fit(test).labels_
#     # label = KMeans(n_clusters=k,max_iter= i , random_state = args.seed).fit(test).labels_
    
    # for p_det2 in pvals_det2:
        
    #     print("-------------------------")
    #     dr = w_detAlg(test,weight,  label , k, p_det2)
    #     det_curr_cost = w_k_means_cost(test, dr,weight)
    #     if det_curr_cost < det_lowest:
    #         det_lowest = det_curr_cost
    #         a = p_det2
    # best_a.append(a)
    # cost_det.append(det_lowest)
    # # det_time_count.append(time.time() - start)
    start = time.time()
    dr = detAlg(test,label , k, 0.01)
    yuan_det_time_count.append(time.time() - start)
    det_curr_cost = w_k_means_cost(test, dr,weight )
    yuan_new_cost_det.append(det_curr_cost)

    start = time.time()
    dr = w_detAlg(test, weight, label , k, 0.01)
    det_time_count.append(time.time() - start)
    det_curr_cost = w_k_means_cost(test, dr,weight )
    cost_det.append(det_curr_cost)

    start = time.time()
    dr = new_w_detAlg(test, weight, label , k, 0.01)
    new_det_time_count.append(time.time() - start)
    det_curr_cost = w_k_means_cost(test, dr,weight )
    new_cost_det.append(det_curr_cost)
    
    # print("-------------------")
    # dr = detAlg(test,  label , k, 0.01)
    # det_time_count.append(time.time() - start)
    # det_curr_cost = k_means_cost(test, dr)[1]
    # cost_det.append(det_curr_cost)

    # for p_det2 in pvals_det2:
    #     dr = detAlg(test,  label , k, p_det2)
    #     det_curr_cost = k_means_cost(test, dr)[1]
    #     if det_curr_cost < det_lowest:
    #         det_lowest = det_curr_cost
    #         a = p_det2
    # best_a.append(a)
    # cost_det.append(det_lowest)
    # det_time_count.append(time.time() - start)


print("best_a: ",best_a)
print("迭代次数： ",kmeans_scikit_10.n_iter_)
print("cost: kpp",cost_kpp ,"det: ",cost_det)
print("time: kpp: ",time_kpp,"det: ",det_time_count)
print("small时间占比: ",)
print("步长： ",pvals_det)

# 创建折线图
plt.figure(figsize=(10, 6))

# 错误率
err_rates = pvals_det
# 绘制每个算法的成本
plt.plot(err_rates, new_det_time_count, label='new_time', marker='^')
plt.plot(err_rates, det_time_count, label='time', marker='s')
plt.plot(err_rates, yuan_det_time_count, label='old_time', marker='o')
plt.plot(err_rates, opt_time, label='kpp_time', marker='X')

# 添加标题和标签
plt.title(dataset)
plt.xlabel('max_iter')
plt.ylabel('time')

# 显示图例
plt.legend()

# 显示网格
plt.grid(True)

# 显示图表
plt.show()

plt.figure(figsize=(10, 6))

# 错误率
err_rates = pvals_det
# 绘制每个算法的成本
plt.plot(err_rates, cost_det, label='cost', marker='o')
plt.plot(err_rates, opt_cost, label='kpp_cost', marker='*')
plt.plot(err_rates, yuan_new_cost_det, label='old_time', marker='^')
plt.plot(err_rates,new_cost_det , label='new_cost', marker='^')
# 添加标题和标签
plt.title(dataset)
plt.xlabel('max_iter')
plt.ylabel('cost')

# 显示图例
plt.legend()

# 显示网格
plt.grid(True)

# 显示图表
plt.show()
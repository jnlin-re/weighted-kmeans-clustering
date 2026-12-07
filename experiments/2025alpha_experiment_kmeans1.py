import sys as _sys, pathlib as _pathlib
_REPO_ROOT = _pathlib.Path(__file__).resolve().parents[1]
for _d in (_REPO_ROOT, _REPO_ROOT / 'algorithms' / 'learning_augmented', _REPO_ROOT / 'algorithms' / 'kmeans_variants', _REPO_ROOT / 'algorithms' / 'granular_ball', _REPO_ROOT / 'algorithms' / 'marigold', _REPO_ROOT / 'metrics'):
    if str(_d) not in _sys.path:
        _sys.path.insert(0, str(_d))

import os
os.environ["OMP_NUM_THREADS"] = "1"
import numpy as np 
from _new2023code import *
from kmeans_eco import *
from kmeans_elkan import *
from kmeans_elkan_hamerly import *
from kmeans_hamerly import *
from kmeans_stepwise import *
from kmeans_Lloyd import *
from transform_dct import *
from ball_divide_cluster_final import *
# from ARI_NMI import *
from 采样main import Ours1_weight
from sklearn.cluster import KMeans
import pandas as pd
import random
import csv
from sklearn.datasets import load_digits
# from sklearn.cluster import kmeans_plusplus as kpp
import matplotlib.pyplot as plt
import time
from sklearn.metrics import silhouette_score
import h5py
import argparse
import tracemalloc
from memory_profiler import memory_usage
# import faiss
# import torNMI
# from sklearn.metrics import weight_davies_bouldin_score
from sklearn.metrics import calinski_harabasz_score
from sklearn.metrics import davies_bouldin_score
from sklearn.metrics import *
from scipy.io import loadmat
from sklearn.preprocessing import StandardScaler
# device = torNMI.device('cuda' if torNMI.cuda.is_available() else 'cpu')
# print("Using device:", device)

# python "C:\Users\86189\OneDrive\python\k-mean加权聚类\2025alpha_experiment_kmeans1.py" --dataset mnist --err 0 --k 1
parser = argparse.ArgumentParser()
parser.add_argument("--seed", type = int, help = "Seed", default = 2022)
parser.add_argument("--err", type = float, help = "True error rate", default = 1)
parser.add_argument("--nTrials", type = int, help = "NumTrials", default = 6)
parser.add_argument("--numIter", type = int, help = "Number of iterations for taking average", default = 20)
parser.add_argument("--dataset", type = str, help = "Datasets:phy, cifar10, mnist, sun, sift1M, audio, HIGGS, gist, deep1M,notre,mushroom,waveform", default = 'image-segmentation_test')
parser.add_argument("--k", type = int, help = "Number of clusters", default = 1)
parser.add_argument("--nPortion", type = float, help = "Portion of the dataset used for clustering", default = 1)
# image-segmentation_test


args = parser.parse_args()
print(args)
# print(f"Debug: Received arguments -- dataset: {args.dataset}, err: {args.err}, k: {args.k}")
np.random.seed(args.seed)
random.seed(args.seed)
err = args.err
nTrials = args.nTrials
nIters = args.numIter
dataset = args.dataset
if dataset == "gist":
    args.nPortion = 0.01
if args.k:
    kk = [20]
else:
    kk = [10,20,30,40,50]
if err :
    pvals_det = [0.2]
else:
    pvals_det = [0.1,0.2,0.3,0.4,0.5]
pvals_det2 = np.linspace(0.01, 0.5, nTrials)
pvals_ours3 = np.linspace(.01, .3, nTrials)

if args.k == 0:
    resultFileFormatted = "kk" + dataset + 'KmeansResult.csv'
    resultFileFormattedTime = "kk" + dataset + 'KmeansResultTime.csv'
else:
    resultFileFormatted = dataset + 'KmeansResult.csv'
    resultFileFormattedTime = dataset + 'KmeansResultTime.csv'

# resultFileFormatted = dataset + "_recall.csv"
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
elif dataset == 'iris':
    data = np.loadtxt(r"学习增强加权聚类数据集\iris.txt", delimiter=",", dtype=float)       
    nPortion = int(len(data) * args.nPortion)
    np.random.shuffle(data)
    test = data[-nPortion:,:]
    label = data[:, 0]
    test = data[:, 1:]
    scaler = StandardScaler()
    test = scaler.fit_transform(test)
elif dataset == 'wine':
    data = np.loadtxt(r"学习增强加权聚类数据集\wine.txt", delimiter=",", dtype=float)       
    nPortion = int(len(data) * args.nPortion)
    np.random.shuffle(data)
    test = data[-nPortion:,:]
    label = data[:, 0]
    test = data[:, 1:]
    scaler = StandardScaler()
    test = scaler.fit_transform(test)
elif dataset == 'hill-valley_train':
    data = np.loadtxt(r"学习增强加权聚类数据集\hill-valley_train.txt", delimiter=",", dtype=float)       
    nPortion = int(len(data) * args.nPortion)
    np.random.shuffle(data)
    test = data[-nPortion:,:]
    label = data[:, 0]
    test = data[:, 1:]
    scaler = StandardScaler()
    test = scaler.fit_transform(test)
elif dataset == 'image-segmentation_test':
    data = np.loadtxt(r"学习增强加权聚类数据集\image-segmentation_test.txt", delimiter=",", dtype=float)       
    nPortion = int(len(data) * args.nPortion)
    np.random.shuffle(data)
    test = data[-nPortion:,:]
    label = data[:, 0]
    test = data[:, 1:]
    scaler = StandardScaler()
    test = scaler.fit_transform(test)
elif dataset == 'dermatology':
    data = np.loadtxt(r"学习增强加权聚类数据集\dermatology.txt", delimiter=",", dtype=float)       
    nPortion = int(len(data) * args.nPortion)
    np.random.shuffle(data)
    test = data[-nPortion:,:]
    label = data[:, 0]
    test = data[:, 1:]
    scaler = StandardScaler()
    test = scaler.fit_transform(test)
elif dataset == 'twonorm':
    data = np.loadtxt(r"学习增强加权聚类数据集\twonorm.txt", delimiter=",", dtype=float)       
    nPortion = int(len(data) * args.nPortion)
    np.random.shuffle(data)
    test = data[-nPortion:,:]
    label = data[:, 0]
    test = data[:, 1:]
    scaler = StandardScaler()
    test = scaler.fit_transform(test)
elif dataset == 'mushroom':
    data = np.loadtxt(r"学习增强加权聚类数据集\mushroom.txt", delimiter=",", dtype=float)   
    nPortion = int(len(data) * args.nPortion)
    np.random.shuffle(data)
    test = data[-nPortion:,:]
    label = data[:, 0]
    test = data[:, 1:]
    scaler = StandardScaler()
    test = scaler.fit_transform(test)
elif dataset == 'waveform':
    data = np.loadtxt(r"学习增强加权聚类数据集\waveform.txt", delimiter=",", dtype=float)   
    nPortion = int(len(data) * args.nPortion)
    np.random.shuffle(data)
    test = data[-nPortion:,:]
    label = data[:, 0]
    test = data[:, 1:]
    scaler = StandardScaler()
    test = scaler.fit_transform(test)
elif dataset == 'chart_Input':
    data = np.loadtxt(r"学习增强加权聚类数据集\chart_Input.txt", delimiter=",", dtype=float)       
    nPortion = int(len(data) * args.nPortion)
    np.random.shuffle(data)
    test = data[-nPortion:,:]
    label = data[:, 0]
    test = data[:, 1:]
    # scaler = StandardScaler()
    # test = scaler.fit_transform(test)
elif dataset == 'mnist':
    data = load_digits().data
    nPortion = int(len(data) * args.nPortion)
    test = data[-nPortion:]
elif dataset == 'sun':#78,106 * 512 #http://groups.csail.mit.edu/vision/SUN
    with h5py.File("学习增强加权聚类数据集\sun.hdf5", 'r') as file:
        data = file.get('DataSet')[()]
    nPortion = int(len(data) * args.nPortion)
    np.random.shuffle(data)
    test = data[-nPortion:,:]
elif dataset == 'audio':#52,387 * 192 http://cs.princeton.edu/cass/audio.tar.gz.
    with h5py.File(r"C:\Users\86189\OneDrive\python\k-mean加权聚类\学习增强加权聚类数据集\audio.hdf5", 'r') as file:
        data = file.get('DataSet')[()]
    nPortion = int(len(data) * args.nPortion)
    np.random.shuffle(data)
    test = data[-nPortion:,:]
elif dataset == 'gist':#1,000,000 * 960
    with h5py.File(r"C:\Users\86189\OneDrive\python\k-mean加权聚类\学习增强加权聚类数据集\gist.hdf5", 'r') as file:
        data = file.get('DataSet')[()]
    nPortion = int(len(data) * args.nPortion)
    np.random.shuffle(data)
    test = data[-nPortion:,:]
elif dataset == 'notre':#331,668 * 128 http://phototour.cs.washington.edu/datasets/.
    with h5py.File(r"C:\Users\86189\OneDrive\python\k-mean加权聚类\学习增强加权聚类数据集\notre.hdf5", 'r') as file:
        data = file.get('DataSet')[()]
    nPortion = int(len(data) * args.nPortion)
    np.random.shuffle(data)
    test = data[-nPortion:,:]
elif dataset == 'sift1M':#998,999 * 128 http://cs.princeton.edu/cass/audio.tar.gz.
    with h5py.File(r"C:\Users\86189\OneDrive\python\k-mean加权聚类\学习增强加权聚类数据集\sift1M.hdf5", 'r') as file:
        data = file.get('DataSet')[()]
    nPortion = int(len(data) * args.nPortion)
    np.random.shuffle(data)
    test = data[-nPortion:,:]
elif dataset == 'deep1M':#999,000 * 256 
    with h5py.File(r"C:\Users\86189\OneDrive\python\k-mean加权聚类\学习增强加权聚类数据集\deep1M.hdf5", 'r') as file:
        data = file.get('DataSet')[()]
    nPortion = int(len(data) * args.nPortion)
    np.random.shuffle(data)
    test = data[-nPortion:,:]
elif dataset == 'HIGGS': #11,000,000 * 27 https://arNMIive.ics.uci.edu/dataset/280/higgs
    df = pd.read_csv(r"学习增强加权聚类数据集\HIGGS.csv", delimiter=",")
    data = df.iloc[:, 1:].values
    nPortion = int(len(data) * args.nPortion)
    np.random.shuffle(data)
    test = data[-nPortion:, :]

# 设置随机种子以确保结果可重复
# np.random.seed(0)
# a = 1
# b = 10
# c = test.shape[0]
# weight = np.random.uniform(a, b, c)

np.random.seed(0)
a = 1
b = 10
c = test.shape[0]
weight = np.random.uniform(a, b, c)
# weight = np.random.zipf(4, c)
# 设置随机种子以确保结果可重复
# np.random.seed(0)
# a = 3
# # 生成50000个样本
# sample_size = test.shape[0]
# weight = np.random.zipf(a, size=sample_size)

# 向上取整
weight_sum=0
# for i in range(len(weight)):
#     weight[i]=max(1,weight[i])
#     weight[i]=np.ceil(weight[i])
#     weight_sum += weight[i]
# weight = weight[::-1]

# print("权重：",weight_sum)

# start = time.time()    
# kmeans_scikit_10 = KMeans(n_clusters=k, random_state = args.seed).fit(test, weight)
# time_OPT = time.time() - start
# baseline_10 = w_k_means_cost(test, kmeans_scikit_10.cluster_centers_ , weight)
# true_labels = kmeans_scikit_10.labels_
# true_center = kmeans_scikit_10.cluster_centers_

# test = test.to(device)
# weight = weight.to(device)

for i in range(len(weight)):
    weight[i]=1
    weight_sum += weight[i]
weight = weight[::-1]


# print('Predictor: {} corruption (avg over {} trials)'.format(err,nIters))

# pvals_alg1 = np.linspace(.01, 1/5, nTrials)

cost_oracle = []
cost_sampling = []
cost_algo = []
det_cost_algo = []
baseline_10 = []
time_sampling = []
time_noisy = []
time_kpp = []
time_lloyd = []
time_hamerly = []
time_elkan = []
time_elkan_hamerly = []
time_ball = []
time_stepwise = []
time_eco = []
time_ours1 = []
time_ours2 = []
time_ours3 = []
cost_kpp = []
cost_lloyd = []
cost_hamerly = []
cost_elkan = []
cost_elkan_hamerly = []
cost_ball = []
cost_stepwise = []
cost_eco = []
cost_ours1 = []
cost_ours2 = []
cost_ours3 = []
ACC_lloyd = []
ACC_hamerly = []
ACC_elkan = []
ACC_elkan_hamerly = []
ACC_ball = []
ACC_ours1 = []
ACC_ours2 = []
ACC_ours3 = []
ARI_lloyd = []
ARI_hamerly = []
ARI_elkan = []
ARI_elkan_hamerly = []
ARI_ball = []
ARI_ours1 = []
ARI_ours2 = []
ARI_ours3 = []
NMI_lloyd = []
NMI_hamerly = []
NMI_elkan = []
NMI_elkan_hamerly = []
NMI_ball = []
NMI_ours1 = []
NMI_ours2 = []
NMI_ours3 = []
all_lloyd = []
all_hamerly = []
all_elkan = []
all_elkan_hamerly = []
all_ball = []
all_ours1 = []
all_ours2 = []
all_ours3 = []
fin_recall = []
fin_recall2 = []
fin_recall3 = []
knn = [10,20,30,40,50]
cnt = 0
kk = [(int)(max(label)+1)]

for k in kk:
    
    
    

    # print("运行lloyd中...")
    # start = time.time()    
    # lloyd = kmeans_lloyd_manual(x=test,weight = weight,k = k)
    # time_lloyd.append(time.time() - start)
    # cost_lloyd.append(w_k_means_cost(test, np.array([v for v in lloyd[1].values()]), weight))

    # print("运行hamerly中...")
    # start = time.time()    
    # hamerly = kmeans_hamerly_manual(test,weight,k)
    # time_hamerly.append(time.time() - start)
    # cost_hamerly.append(w_k_means_cost(test, np.array([v for v in hamerly[1].values()]), weight))

    # print("运行eLkan中...")
    # start = time.time()    
    # elkan = kmeans_elkan_manual(x=test,weight = weight,k = k)
    # time_elkan.append(time.time() - start)
    # cost_elkan.append(w_k_means_cost(test, np.array([v for v in elkan[1].values()]), weight))

    # # print("运行elkan_hamerly中...")
    # start = time.time()    
    # elkan_hamerly = kmeans_elkan_hamerly_manual(x=test,weight = weight,k = k)
    # time_elkan_hamerly.append(time.time() - start)
    # cost_elkan_hamerly.append(w_k_means_cost(test, np.array([v for v in elkan_hamerly[1].values()]), weight))

    # # print("运行stepwise中...")
    # print("---test:",len(test))
    # start = time.time()    
    # test1 = dct_2d(test , "ortho")
    
    # # x = torNMI.tensor(test)
    # test1 = dct_truncated(test1 , int(test.shape[0]*0.01))
    # print("-----test1",len(test1))
    # stepwise = kmeans_stepwise_manual(x=test1,weight = weight,k = k)
    # time_stepwise.append(time.time() - start)
    # cost_stepwise.append(w_k_means_cost(test, stepwise[1], weight))

    # # print("运行marigold中...")

    # start = time.time()   
    # test1 = dct_2d(test , "ortho")
    # # x = torNMI.tensor(test)
    # test1 = dct_truncated(test1 , int(test.shape[0]*0.01))
    # marigold = kmeans_eco_manual(x=test1,weight = weight,k = k)
    # time_eco.append(time.time() - start)
    # cost_eco.append(w_k_means_cost(test, marigold[1], weight))

    # start = time.time()
    # SR = w_samplingResult(test, noisy_orc_labels, k ,weight)
    # cost_sampling.append(SR)
    # time_sampling.append(time.time() - start)
    # kmeans = faiss.Kmeans(test.shape[1], k)
    # kmeans.train(test)
    # distances, labels = kmeans.index.searNMI(data, 1)
    # print(w_k_means_cost(test, true_center, weight))
    for p_det in pvals_det:

        # test1 = dct_2d(test , "ortho")
        # test1 = dct_truncated(test1 , int(test.shape[0]*0.1))

        print("Dataset size:",len(test)," d:",test.shape[1]," weight:",weight_sum, " error:",p_det, " k:",k)
        # kmeans++ 
        start = time.time()
        base = KMeans(n_clusters=k, random_state = args.seed).fit(test)
        time_kpp.append(time.time() - start)
        true_center = base.cluster_centers_
        true_label = base.labels_
        
        cost_kpp.append(w_k_means_cost(test, true_center, weight))
        NMI = normalized_mutual_info_score(label, true_label)
        ACC = accuracy_score(label, true_label)
        ARI = adjusted_rand_score(label, true_label)
        metrics = evaluate(y_true=label, y_pred=true_label, sample_weight=weight,
                        average_method='arithmetic', use_weighted_ari=False)
        all_kmeans = metrics

        base = KMeans(n_clusters=k, random_state = args.seed).fit(test, sample_weight=weight)
        true_center = base.cluster_centers_
        true_label = base.labels_
        w_noisy_orc_labels = w_hard_noisy_oracle(test, weight, true_label, p_det)
        w_noisy_orc_centroids = w_noisy_centroids(test, weight, w_noisy_orc_labels)

        NMI2 = normalized_mutual_info_score(label, true_label)
        ACC2 = accuracy_score(label, true_label)
        ARI2 = adjusted_rand_score(label, true_label)
        metrics = evaluate(y_true=label, y_pred=true_label, sample_weight=weight,
                        average_method='arithmetic', use_weighted_ari=False)
        all_kmeans2 = metrics

        # print_metrics(metrics, prefix="Kmeans")
        # print("NMI_kmeans",NMI)
# 内存占用-------------------------------------------
        # print("运行LACK中...")
        # tracemalloc.start()
        # dr1 = w_detAlg(test, weight,  w_noisy_orc_labels, k, 0.1)
        # current, peak = tracemalloc.get_traced_memory()
        # print(f"LACK内存占用: {current / 1024 / 1024:.2f} MB; 峰值: {peak / 1024 / 1024:.2f} MB")
        # tracemalloc.stop()
        
        # print("运行ball中...")
        # tracemalloc.start()
        # start = time.time() 
        # labels = divide_ball_GBC_y(test, k)
        # time_ball.append(time.time() - start)
        # labels = np.array(labels)
        # unique_labels = np.unique(labels)
        # dr2 = np.array([test[labels == l].mean(axis=0) for l in unique_labels])
        

        # print("TIME_GBCT: ", time_ball)
        # current1, peak1 = tracemalloc.get_traced_memory()
        
        # print(f"GBCT内存占用: {current1 / 1024 / 1024:.2f} MB; 峰值: {peak1 / 1024 / 1024:.2f} MB")
        # tracemalloc.stop()
        # cost_ball.append(w_k_means_cost(test, dr2, weight))
        # print("COST_GBCT: ", cost_ball)

# 内存占用---------------------------------------------
        # ACC_ball.append(weighted_silhouette_score(test, labels, weight))
        # ARI_ball.append(davies_bouldin_score(test, true_label, weight))
        # NMI_ball.append(calinski_harabasz_score(test, true_label, weight))
        # print("kmeans_ARI: ",ARI_ball)
        # print("kmeans_NMI: ",NMI_ball)

        # print("运行lloyd中...")
        start = time.time()    
        lloyd = kmeans_lloyd_manual(x=test,weight = weight,k = k,initialCentroids=w_noisy_orc_centroids)
        time_lloyd.append(time.time() - start)
        center = np.array([v for v in lloyd[1].values()])
        labels = k_means_labels(test, center)
        metrics = evaluate(y_true=label, y_pred=labels, sample_weight=weight,
                        average_method='arithmetic', use_weighted_ari=False)
        # print_metrics(metrics, prefix="lloyd")
        cost_lloyd.append(w_k_means_cost(test, center, weight))
        NMI_lloyd.append(normalized_mutual_info_score(label, labels))
        ACC_lloyd.append(accuracy_score(label, labels))
        ARI_lloyd.append(adjusted_rand_score(label, labels))
        all_lloyd.append(metrics)
        # ACC_lloyd.append(silhouette_score(test, labels, weight))

        # start = time.time()
        # ARI_lloyd.append(davies_bouldin_score(test, labels, weight))
        # NMI_lloyd.append(calinski_harabasz_score(test, labels, weight))
        # cost_kpp.append(time.time() - start)

        # start = time.time()
        # print("ARI: ",davies_bouldin_score(test, labels, weight))
        # print("NMI: ",calinski_harabasz_score(test, labels, weight))
        # print("ALL: ",compute_weighted_cluster_metrics(test, labels, weight, center))
        # time_kpp.append(time.time() - start)

        # print("运行hamerly中...") 
        start = time.time()    
        hamerly = kmeans_hamerly_manual(x=test,weight = weight,k = k,initialCentroids=w_noisy_orc_centroids)
        time_hamerly.append(time.time() - start)
        center = np.array([v for v in hamerly[1].values()])
        labels = k_means_labels(test, center)
        cost_hamerly.append(w_k_means_cost(test, center, weight))
        ACC_hamerly.append(accuracy_score(label, labels))
        ARI_hamerly.append(adjusted_rand_score(label, labels))
        NMI_hamerly.append(normalized_mutual_info_score(label, labels))
       

        # print("运行elkan中...")
        start = time.time()    
        elkan = kmeans_elkan_manual(x=test,weight = weight,k = k,initialCentroids=w_noisy_orc_centroids)
        time_elkan.append(time.time() - start)
        center = elkan[1]
        labels = k_means_labels(test, center)
        metrics = evaluate(y_true=label, y_pred=labels, sample_weight=weight,
                        average_method='arithmetic', use_weighted_ari=False)
        cost_elkan.append(w_k_means_cost(test, center, weight))
        NMI_elkan.append(normalized_mutual_info_score(label, labels))
        ACC_elkan.append(accuracy_score(label, labels))
        ARI_elkan.append(adjusted_rand_score(label, labels))
        all_elkan.append(metrics)
        # ACC_elkan.append(weighted_silhouette_score(test, labels, weight))
        
        # NMI_elkan.append(calinski_harabasz_score(test, labels, weight))
       

        # print("运行elkan_hamerly中...")
        start = time.time()    
        elkan_hamerly = kmeans_elkan_hamerly_manual(x=test,weight = weight,k = k,initialCentroids=w_noisy_orc_centroids)
        time_elkan_hamerly.append(time.time() - start)
        center = np.array([v for v in elkan_hamerly[1].values()])
        labels = k_means_labels(test, center)
        cost_elkan_hamerly.append(w_k_means_cost(test, center, weight))

        ACC_elkan_hamerly.append(accuracy_score(label, labels))
        ARI_elkan_hamerly.append(adjusted_rand_score(label, labels))
        NMI_elkan_hamerly.append(normalized_mutual_info_score(label, labels))
        
        # ARI_elkan_hamerly.append(weighted_ARI(test, labels, center, weight))
        # NMI_elkan_hamerly.append(weighted_NMI(test, labels, center, weight))

        # sil_score = silhouette_score(X, labels)
        
        # start = time.time() 
        # stepwise = kmeans_stepwise_manual(x=test1,weight = weight,k = k,initialCentroids=w_noisy_orc_centroids)
        # time_stepwise.append(time.time() - start)
        # cost_stepwise.append(w_k_means_cost(test, stepwise[1], weight))

        # print("运行marigold中...")

        # # x = torNMI.tensor(test)
        # start = time.time()
        # marigold = kmeans_eco_manual(x=test1,weight = weight,k = k,initialCentroids=w_noisy_orc_centroids)
        # time_eco.append(time.time() - start)
        # cost_eco.append(w_k_means_cost(test, marigold[1], weight))

        # print("运行ball中...")
        
        start = time.time() 
        labels = divide_ball_GBC_y(test, k)
        time_ball.append(time.time() - start)
        labels = np.array(labels)
        unique_labels = np.unique(labels)
        
        
        dr2 = np.array([test[labels == l].mean(axis=0) for l in unique_labels])
        cost_ball.append(w_k_means_cost(test, dr2, weight))
        NMI_ball.append(normalized_mutual_info_score(label, labels))
        ACC_ball.append(accuracy_score(label, labels))
        ARI_ball.append(adjusted_rand_score(label, labels))
        metrics = evaluate(y_true=label, y_pred=labels, sample_weight=weight,
                        average_method='arithmetic', use_weighted_ari=False)
        all_ball.append(metrics)
        
        # print_metrics(metrics, prefix="Ball")
        # print("acc_gbct",acc)
        # ours1_lowest = 0
        # ours2_lowest = float('inf')
        # ours3_lowest = float('inf')
        # # lowest = float('inf')
        # # w_det_lowest = float('inf')
        # # det_lowest = float('inf')
        # # # alg1_time_count = 0
        # ours1_count = 0
        # ours2_count = 0
        # ours3_count = 0
        # center = 0
        # pre_label = true_label
        # labels = divide_ball_GBC_y(test, k)
        # labels = np.array(labels)
        # unique_labels = np.unique(labels)
        # dr2 = np.array([test[labels == l].mean(axis=0) for l in unique_labels])
        # pre_label2 = k_means_labels(test, dr2) 

        # recall_det = []
        # for p_det2 in pvals_det2:
        #     dr3 = w_detAlg(test,weight,  w_noisy_orc_labels, k, p_det2)
        #     pre_label3 = k_means_labels(test, dr3) 
        #     maxindices_weight = np.argsort(weight)[-10:] 
        #     for P_idx in maxindices_weight:
        #         P = test[P_idx]
        #         cluster_point = test[pre_label3 ==  pre_label3[P_idx]]
        #         recall_det.append(cal_recall(test, P, cluster_point, 10))
        #     ours1_curr = np.average(recall_det)
        #     if ours1_curr > ours1_lowest: 
        #         ours1_lowest = ours1_curr
        #         center = dr3
        # pre_label3 = k_means_labels(test, center) 
        
        # for kn in knn:
            
        #     maxindices_weight = np.argsort(weight)[-10:]  
        #     recall_det = []
        #     recall_det2 = []
        #     recall_det3 = []
        #     for P_idx in maxindices_weight:
        #         P = test[P_idx]
        #         cluster_point = test[pre_label ==  pre_label[P_idx]]
        #         cluster_point2 = test[pre_label2 ==  pre_label2[P_idx]]
        #         cluster_point3 = test[pre_label3 ==  pre_label3[P_idx]]
                
        #         recall_det.append(cal_recall(test, P, cluster_point, kn))
        #         recall_det2.append(cal_recall(test, P, cluster_point2, kn))
        #         recall_det3.append(cal_recall(test, P, cluster_point3, kn))
            
        #     fin_recall.append(np.average(recall_det)) 
        #     fin_recall2.append(np.average(recall_det2))
        #     fin_recall3.append(np.average(recall_det3))
        
        # lowest = float('inf')
        # w_det_lowest = float('inf')
        # det_lowest = float('inf')
        ours1_lowest = float('inf')
        ours2_lowest = float('inf')
        ours3_lowest = float('inf')
        ours1_labels = []
        ours2_labels = []
        ours3_labels = []
        alg1_time_count = 0
        ours1_count = 0
        ours2_count = 0
        ours3_count = 0
        for p_det2, p_pet3 in zip(pvals_det2,pvals_ours3):
            # print("运行LACK中...")
            # dr1 = detAlg(test,  w_noisy_orc_labels, k, p_det2)
            # dr1 = w_detAlg(test, weight,  w_noisy_orc_labels, k, p_det2)
            start = time.time()
            dr1 = w_detAlg(test, weight,  w_noisy_orc_labels, k, p_det2)
            # dr1 = detAlg(test,  w_noisy_orc_labels, k, p_det2)
            ours1_count += time.time() - start
            ours1_curr = w_k_means_cost(test, dr1 ,weight)

            dr2 = new_w_detAlg(test, weight,  w_noisy_orc_labels, k, p_det2)
            start = time.time()
            dr2 = new_w_detAlg(test, weight,  w_noisy_orc_labels, k, p_det2)
            ours2_count += time.time() - start
            ours2_curr = w_k_means_cost(test, dr2,weight )

            start = time.time()
            dr3 = Ours1_weight(test, w_noisy_orc_labels, k, p_pet3,weight )
            ours3_count += time.time() - start
            ours3_curr = w_k_means_cost(test, dr3 ,weight)

            if ours1_curr < ours1_lowest:
                ours1_lowest = ours1_curr
                ours1_error = p_det2
                ours1_labels = k_means_labels(test, dr1)
                # ours1_L = weighted_silhouette_score(test, labels, weight)
                # ours1_D = davies_bouldin_score(test, labels, weight)
                # ours1_C = normalized_mutual_info_score(label, ours1_labels)
               
            if ours2_curr < ours2_lowest:
                ours2_lowest = ours2_curr
                ours2_error = p_det2
                ours2_labels = k_means_labels(test, dr2)
                # ours2_L = weighted_silhouette_score(test, labels, weight)
                # ours2_D = davies_bouldin_score(test, labels, weight)
                # ours2_C = normalized_mutual_info_score(label, ours2_labels)
               
            if ours3_curr < ours3_lowest:
                ours3_lowest = ours3_curr
                ours3_error = p_pet3
                ours3_labels = k_means_labels(test, dr3)
                # ours3_L = weighted_silhouette_score(test, labels, weight)
                # ours3_D = davies_bouldin_score(test, labels, weight)
                # ours3_C = normalized_mutual_info_score(label, ours3_labels)
        # print("kmeans_recall:",fin_recall)   
        # print("ball_recall:",fin_recall2)
        # print("w_lack_recall:",fin_recall3)
        
        
        cost_ours1.append(ours1_lowest)
        cost_ours2.append(ours2_lowest)
        cost_ours3.append(ours3_lowest)
        time_ours1.append(ours1_count)
        time_ours2.append(ours2_count)
        time_ours3.append(ours3_count)
        # ACC_ours1.append(accuracy_score(label, ours1_labels))
        # ACC_ours2.append(accuracy_score(label, ours2_labels))
        # ACC_ours3.append(accuracy_score(label, ours3_labels))
        ARI_ours1.append(adjusted_rand_score(label, ours1_labels))
        ARI_ours2.append(adjusted_rand_score(label, ours2_labels))
        ARI_ours3.append(adjusted_rand_score(label, ours3_labels))
        NMI_ours1.append(normalized_mutual_info_score(label, ours1_labels))
        NMI_ours2.append(normalized_mutual_info_score(label, ours2_labels))
        NMI_ours3.append(normalized_mutual_info_score(label, ours3_labels))
    # --------------------------------------------------------------------------
        ACC_ours1.append(accuracy_score(label, ours1_labels, sample_weight=weight))
        ACC_ours2.append(accuracy_score(label, ours2_labels, sample_weight=weight))
        ACC_ours3.append(accuracy_score(label, ours3_labels, sample_weight=weight))
        # ARI_ours1.append(adjusted_rand_score(label, ours1_labels, sample_weight=weight))
        # ARI_ours2.append(adjusted_rand_score(label, ours2_labels, sample_weight=weight))
        # ARI_ours3.append(adjusted_rand_score(label, ours3_labels, sample_weight=weight))
        # NMI_ours1.append(normalized_mutual_info_score(label, ours1_labels, sample_weight=weight))
        # NMI_ours2.append(normalized_mutual_info_score(label, ours2_labels, sample_weight=weight))
        # NMI_ours3.append(normalized_mutual_info_score(label, ours3_labels, sample_weight=weight))
    # ---------------------------------------------------------------------------
        
        metrics = evaluate(y_true=label, y_pred=ours1_labels, sample_weight=weight,
                        average_method='arithmetic', use_weighted_ari=False)
        all_ours1.append(metrics)
        metrics = evaluate(y_true=label, y_pred=ours2_labels, sample_weight=weight,
                        average_method='arithmetic', use_weighted_ari=False)
        all_ours2.append(metrics)
        metrics = evaluate(y_true=label, y_pred=ours3_labels, sample_weight=weight,
                        average_method='arithmetic', use_weighted_ari=False)
        all_ours3.append(metrics)
        # print("          SSE   ")
        print("kmeans++            "," Time:",time_kpp," ACC:", ACC," NMI:",NMI," ARI:",ARI)
        # print("w_kmeans++    "," ACC:", ACC2," NMI:",NMI2," ARI:",ARI2,all_kmeans2)
        print("gbct                "," Time:",time_ball[cnt]," ACC:",ACC_ball[cnt]," NMI:",NMI_ball[cnt]," ARI:",ARI_ball[cnt])
        print("kmeans_lloyd        "," Time:",time_lloyd[cnt]," ACC:",ACC_lloyd[cnt]," NMI:",NMI_lloyd[cnt]," ARI:",ARI_lloyd[cnt])
        print("kmeans_hamerly      "," Time:",time_hamerly[cnt]," ACC:",ACC_hamerly[cnt]," NMI:",NMI_hamerly[cnt]," ARI:",ARI_hamerly[cnt])
        print("kmeans_elkan        "," Time:",time_elkan[cnt]," ACC:",ACC_elkan[cnt]," NMI:",NMI_elkan[cnt]," ARI:",ARI_elkan[cnt])
        print("kmeans_elkan_hamerly"," Time:",time_elkan_hamerly[cnt]," ACC:",ACC_elkan_hamerly[cnt]," NMI:",NMI_elkan_hamerly[cnt]," ARI:",ARI_elkan_hamerly[cnt])
        # # print("Ball  SSE:",cost_ball[cnt]," Time:",time_ball[cnt]," ACC:",ACC_ball[cnt]," ARI:",ARI_ball[cnt]," NMI:",NMI_ball[cnt])
        # # print("kmeans_stepwise  SSE:",cost_stepwise[cnt]," Time:",time_stepwise[cnt])
        # # print("kmeans_marigold  SSE:",cost_eco[cnt]," Time:",time_eco[cnt])
        
        print("ours1               "," Time:",time_ours1[cnt]," ACC:",ACC_ours1[cnt]," NMI:",NMI_ours1[cnt]," ARI:",ARI_ours1[cnt])
        print("ours2               "," Time:",time_ours2[cnt]," ACC:",ACC_ours2[cnt]," NMI:",NMI_ours2[cnt]," ARI:",ARI_ours1[cnt])
        print("ours3               "," Time:",time_ours3[cnt]," ACC:",ACC_ours3[cnt]," NMI:",NMI_ours3[cnt]," ARI:",ARI_ours1[cnt])
        # print("ours1  SSE:")
        # print("ours2  SSE:")
        # print("ours3  SSE:")
        
        # print("kmeans++  SSE:",cost_kpp," Time:",time_kpp)
        # print("kmeans_lloyd  SSE:",cost_lloyd[cnt]," Time:",time_lloyd[cnt]," ARI:",ARI_lloyd[cnt]," NMI:",NMI_lloyd[cnt])
        # print("kmeans_hamerly  SSE:",cost_hamerly[cnt]," Time:",time_hamerly[cnt]," ARI:",ARI_hamerly[cnt]," NMI:",NMI_hamerly[cnt])
        # print("kmeans_elkan  SSE:",cost_elkan[cnt]," Time:",time_elkan[cnt]," ARI:",ARI_elkan[cnt]," NMI:",NMI_elkan[cnt])
        # print("kmeans_elkan_hamerly SSE:",cost_elkan_hamerly[cnt]," Time:",time_elkan_hamerly[cnt],
        #       " ARI:",ARI_elkan_hamerly[cnt]," NMI:",NMI_elkan_hamerly[cnt])
        # # print("Ball  SSE:",cost_ball[cnt]," Time:",time_ball[cnt]," ACC:",ACC_ball[cnt]," ARI:",ARI_ball[cnt]," NMI:",NMI_ball[cnt])
        # # print("kmeans_stepwise  SSE:",cost_stepwise[cnt]," Time:",time_stepwise[cnt])
        # # print("kmeans_marigold  SSE:",cost_eco[cnt]," Time:",time_eco[cnt])
        # print("ours1  SSE:",cost_ours1[cnt]," Time:",time_ours1[cnt]," ARI:",ARI_ours1[cnt]," NMI:",NMI_ours1[cnt])
        # print("ours2  SSE:",cost_ours2[cnt]," Time:",time_ours2[cnt]," ARI:",ARI_ours2[cnt]," NMI:",NMI_ours2[cnt])
        # print("ours3  SSE:",cost_ours3[cnt]," Time:",time_ours3[cnt]," ARI:",ARI_ours3[cnt]," NMI:",NMI_ours3[cnt])
    
        cnt += 1;


# a = 1;
# if(err == 0):
#     a = 0
# for p_det in range(len(pvals_det)- 1):
#     cost_lloyd.append(0)
#     cost_hamerly.append(0)
#     cost_elkan.append(0)
#     cost_elkan_hamerly.append(0)
#     cost_stepwise.append(0)
#     cost_eco.append(0)
#     time_lloyd.append(0)
#     time_hamerly.append(0)
#     time_elkan.append(0)
#     time_elkan_hamerly.append(0)
#     time_stepwise.append(0)
#     time_eco.append(0)

# print('k means ++', np.average(baseline_10), 'Noisy predictor:', np.average(cost_oracle), 'Sampling:', np.average(cost_sampling),  'Det:',np.average(det_cost_algo) )

# print('time : k means ++', np.average(time_kpp), 'Noisy predictor:', np.average(time_noisy), 'Sampling:', np.average(time_sampling),  'Det:',np.average(new_det_time_alg) )
# print(new_error)
# 创建折线图
# plt.figure(figsize=(10, 6))

# # 错误率
# err_rates = pvals_det
# # 绘制每个算法的成本
# plt.plot(np.average(time_kpp), label='kpp_time', marker='X')
# plt.plot(np.average(time_lloyd), label='lloyd', marker='*')
# plt.plot(np.average(time_hamerly), label='hamerly', marker='o')
# plt.plot(np.average(time_elkan), label='elkan', marker='s')
# plt.plot(np.average(time_elkan_hamerly), label='elkan_hamerly', marker='p')
# plt.plot(np.average(time_stepwise), label='stepwise', marker='d')
# plt.plot(np.average(time_eco), label='marigold', marker='s')

# plt.plot(err_rates, time_ours1, label='ours1_DetAlg', marker='^')
# plt.plot(err_rates, time_ours2, label='ours2_DetAlg', marker='^')
# plt.plot(err_rates, time_ours3, label='ours_sampling', marker='v')


# # 添加标题和标签
# plt.title(dataset)
# plt.xlabel('Error Rate')
# plt.ylabel('time')

# # 显示图例
# plt.legend()

# # 显示网格
# plt.grid(True)

# # 显示图表
# plt.show()

# plt.figure(figsize=(10, 6))

# # 错误率
# err_rates = pvals_det
# # 绘制每个算法的成本
# plt.plot( np.average(cost_kpp), label='kpp_cost', marker='*')
# plt.plot( np.average(cost_lloyd), label='lloyd', marker='o')
# plt.plot( np.average(cost_hamerly), label='hamerly', marker='^')
# plt.plot( np.average(cost_elkan), label='elkan', marker='s')
# plt.plot( np.average(cost_elkan_hamerly), label='elkan_hamerly', marker='p')
# plt.plot( np.average(cost_stepwise), label='stepwise', marker='d')
# plt.plot( np.average(cost_eco), label='marigold', marker='x')
# # plt.plot(err_rates, w_det_cost_algo, label='cost', marker='o')

# plt.plot(err_rates,cost_ours1, label='ours1_DetAlg', marker='^')
# plt.plot(err_rates,cost_ours2, label='ours2_DetAlg', marker='^')
# plt.plot(err_rates,cost_ours3, label='ours3_sampling', marker='^')

# # 添加标题和标签
# plt.title(dataset)
# plt.xlabel('Error Rate')
# plt.ylabel('cost')

# # 显示图例
# plt.legend()

# # 显示网格
# plt.grid(True)

# # 显示图表
# plt.show()

# k means ++ 299245279904678.4 Noisy predictor: 319749128259737.75 Sampling: 312673807707268.56 Algo1: 474147787475056.4 Det: 303677549529692.7

if args.k == 0:
    error_rates = [10, 20, 30, 40, 50]
# else:
#     error_rates = [0.1, 0.2, 0.3, 0.4, 0.5]

# print(len(error_rates), len(cost_lloyd))
cost_lloyd = np.array(cost_lloyd) 
cost_hamerly = np.array(cost_hamerly) 
cost_elkan = np.array(cost_elkan) 
cost_elkan_hamerly = np.array(cost_elkan_hamerly)
cost_stepwise = np.array(cost_stepwise)
cost_eco = np.array(cost_eco)
cost_ours1 = np.array(cost_ours1)
cost_ours2 = np.array(cost_ours2)
cost_ours3 = np.array(cost_ours3)

# result = np.array([error_rates, cost_lloyd, cost_hamerly, cost_elkan, cost_elkan_hamerly, cost_stepwise, cost_eco, cost_ours1, cost_ours2, cost_ours3]).T
result = np.array([error_rates , cost_hamerly, cost_elkan,  cost_ours1, cost_ours2, cost_ours3]).T
# result = np.array([error_rates, cost_kpp,cost_ours1, cost_ours2, cost_ours3]).T
# result = np.array([error_rates, fin_recall2, fin_recall]).T
# result = np.array([error_rates , NMI_hamerly, NMI_elkan,  NMI_ours1, NMI_ours2, NMI_ours3]).T
if args.k == 0:
    header = ["k", "hamerly","elkan",   "ours1", "ours2", "ours3"]
# else:
#     header = ["", "lloyd", "hamerly", "elkan", "elkan_hamerly", "stepwise", "marigold", "ours1", "ours2", "ours3"]
# header = ["metric ", "lloyd", "hamerly", "elkan", "elkan_hamerly", "ours1", "ours2", "ours3"]
# if args.k == 0:
# header = ["k", "det", "FS"]
# else:
#     header = ["Error Rate","Predictor", "FS", "Fast FS", "FS+"]

# result = [
#     ["Time", time_lloyd, time_hamerly, time_elkan, time_elkan_hamerly, time_ours1, time_ours2, time_ours3],
#     ["Cost", cost_lloyd, cost_hamerly, cost_elkan, cost_elkan_hamerly, cost_ours1, cost_ours2, cost_ours3],
#     ["silhouette", ACC_lloyd, ACC_hamerly, ACC_elkan, ACC_elkan_hamerly, ACC_ours1, ACC_ours2, ACC_ours3],
#     ["ARI", ARI_lloyd, ARI_hamerly, ARI_elkan, ARI_elkan_hamerly, ARI_ours1, ARI_ours2, ARI_ours3],
#     ["NMI", NMI_lloyd, NMI_hamerly, NMI_elkan, NMI_elkan_hamerly, NMI_ours1, NMI_ours2, NMI_ours3]
# ]

with open(resultFileFormatted, 'w', newline='') as fd:
    writer = csv.writer(fd, delimiter=',')
    writer.writerow(header)
    writer.writerows(result)

# header = ["Params", "lloyd" ,"hamerly", "elkan" , "elkan_hamerly", "stepwise", "marigold" , "ours1", "ours2" ,"ours3"]
# if args.overwrite:
#     w = 'w'
# else:
#     w = 'a'
    
# params = ["Error {} K {} Num Trials {}".format(pvals_det, args.k, args.nTrials)]
# params_result = list(map(str, result[0].tolist()))
# params.extend(params_result)

# with open(resultFileFormatted,w) as fd:
#     writer = csv.writer(fd, delimiter=',')
#     if args.overwrite:
#         writer.writerow(header)
#         writer.writerows([params])
#     else:
#         writer.writerows([params])
        

########################################
if args.k == 0:
    error_rates = [10, 20, 30, 40, 50]
# else:
#     error_rates = [0.1, 0.2, 0.3, 0.4, 0.5]
time_lloyd = np.array(time_lloyd) 
time_hamerly = np.array(time_hamerly) 
time_elkan = np.array(time_elkan) 
time_elkan_hamerly = np.array(time_elkan_hamerly)
time_stepwise = np.array(time_stepwise)
time_eco = np.array(time_eco)
time_ours1 = np.array(time_ours1)
time_ours2 = np.array(time_ours2)
time_ours3 = np.array(time_ours3)

# result = np.array([error_rates, time_lloyd, time_hamerly, time_elkan, time_elkan_hamerly, time_ours1, time_ours2, time_ours3]).T
result = np.array([error_rates, time_hamerly, time_elkan, time_ours1, time_ours2, time_ours3]).T
# result = np.array([error_rates, cost_kpp,cost_ours1, cost_ours2, cost_ours3]).T
if args.k == 0:
    header = ["k", "hamerly", "elkan", "ours1", "ours2", "ours3"]
# else:
#     header = ["Error Rate", "lloyd", "hamerly", "elkan", "elkan_hamerly", "stepwise", "marigold", "ours1", "ours2", "ours3"]

# if args.k == 0:
#     header = ["k","elkan", "elkan_hamerly", "ours1", "ours2", "ours3"]
# else:
#     header = ["Error Rate","elkan", "elkan_hamerly", "ours1", "ours2", "ours3"]

# if args.k == 0:
#     header = ["k", "Predictor", "FS", "Fast FS", "FS+"]
# else:
#     header = ["Error Rate","Predictor", "FS", "Fast FS", "FS+"]

with open(resultFileFormattedTime, 'w', newline='') as fd:
    writer = csv.writer(fd, delimiter=',')
    writer.writerow(header)  # 写入列名
    writer.writerows(result)  # 写入数据
# result = np.array([cost_sampling, cost_algo, det_cost_algo]).T
# mean = [np.mean(x) for x in [time_sampling, time_alg, det_time_alg]]
# std = [np.std(x) for x in [time_sampling, time_alg, det_time_alg]]
# result = np.expand_dims(np.append(mean, std), 0)
# result = np.append(result, [[np.average(time_OPT)]], axis = 1)

# header = ["Params",  "Sampling" , "Ergun, Jon, et al.", "Ours", "Sampling++EB" ,"Ergun, Jon, et al. EB", "OursEB", "OPT"]
# if args.overwrite:
#     w = 'w'
# else:
#     w = 'a'
    
# params = ["Error {} K {} Num Trials {} Dataset Portion {}".format(args.err, args.k, args.nTrials, args.nPortion)]
# params_result = list(map(str, result[0].tolist()))
# params.extend(params_result)

# with open(resultFileFormattedTime,w) as fd:
#     writer = csv.writer(fd, delimiter=',')
#     if args.overwrite:
#         writer.writerows([header, params])
#     else:
#         writer.writerows([params])

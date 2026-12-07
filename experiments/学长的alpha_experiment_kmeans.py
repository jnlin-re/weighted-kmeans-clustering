import sys as _sys, pathlib as _pathlib
_REPO_ROOT = _pathlib.Path(__file__).resolve().parents[1]
for _d in (_REPO_ROOT, _REPO_ROOT / 'algorithms' / 'learning_augmented', _REPO_ROOT / 'algorithms' / 'kmeans_variants', _REPO_ROOT / 'algorithms' / 'granular_ball', _REPO_ROOT / 'algorithms' / 'marigold', _REPO_ROOT / 'metrics'):
    if str(_d) not in _sys.path:
        _sys.path.insert(0, str(_d))

import numpy as np 
from _2023code import *
from sklearn.cluster import KMeans
import random
import csv
from sklearn.datasets import load_digits
from sklearn.cluster import kmeans_plusplus as kpp

import time


import argparse
parser = argparse.ArgumentParser()

parser.add_argument("--seed", type = int, help = "Seed", default = 2022)
parser.add_argument('--overwrite', action='store_true', help = "Whether to overwrite the output file")
parser.add_argument("--err", type = float, help = "True error rate", default = 0)
parser.add_argument("--nTrials", type = int, help = "NumTrials", default = 15)
parser.add_argument("--numIter", type = int, help = "Number of iterations for taking average", default = 6)
parser.add_argument("--dataset", type = str, help = "Datasets:phy, cifar10, mnist", default = 'mnist')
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
    data = unpickle("datasets/test")[b'data']
    np.random.shuffle(data)
    nPortion = int(len(data) * args.nPortion)
    test = data[-nPortion:]
elif dataset == 'phy':
    #每行描述一个样本，行的第一个元素是块ID，第二个元素是样本ID，第三个元素是样本类别（1表示同源，0表示非同源，测试样本类别为“?”），后续元素为74个特征值。
    data = np.loadtxt("datasets/phy/phy.dat")
    nPortion = int(len(data) * args.nPortion)
    np.random.shuffle(data)
    test = data[-nPortion:,:]
elif dataset == 'mnist':
    data = load_digits().data
    nPortion = int(len(data) * args.nPortion)
    test = data[-nPortion:]

print("Dataset size:", len(test))

start = time.time()    
kmeans_scikit_10 = KMeans(n_clusters=k, init="k-means++",  n_init=1, random_state = args.seed).fit(test)
time_OPT = time.time() - start
true_labels_10 = kmeans_scikit_10.labels_

print('Predictor: {} corruption (avg over {} trials)'.format(err,nIters))

#pvals_alg1 = np.linspace(.01, 1/5, nTrials)
pvals_det = np.linspace(.01, .5, nTrials)
cost_oracle = []
cost_sampling = []
cost_algo = []
det_cost_algo = []
baseline_10 = []

cost_opt = [kmeans_cost_label(test, true_labels_10,k)[1]]
print(f"opt = {cost_opt}")
print(f'K-means算法收敛迭代了 {kmeans_scikit_10.n_iter_} 次')

#noisy_orc_labels = hard_noisy_oracle(test, true_labels_10, err)

n_iter = kmeans_scikit_10.n_iter_
checkpoints = np.linspace(1, n_iter, nTrials)
time_sampling = []
time_alg = []
det_time_alg = []
time_OPT = [time_OPT]

for i in checkpoints:
    #baseline_10.append(k_means_cost(test, kpp(test, k, random_state = args.seed)[0])[1])
    #cost_oracle.append(kmeans_cost_label(test, noisy_orc_labels, k)[1])
    
    #start = time.time()
    #SR = samplingResult(test, noisy_orc_labels, k)
    #time_sampling.append(time.time() - start)
    #cost_sampling.append(SR)
    i = int(i)
    labels_at_checkpoint = KMeans(n_clusters=k, init="k-means++",  n_init=1, max_iter=i, random_state = args.seed).fit(test).labels_

    lowest = float('inf')
    det_lowest = float('inf')
    best_p_det=0
    det_results = {}

    #alg1_time_count = 0
    det_time_count = 0
    for p_det in pvals_det:
        
        #start = time.time()
        #cr = algo1(test, noisy_orc_labels.copy(), k, p_alg1)
        #alg1_time_count += time.time() - start

        
        #start = time.time()
        dr = detAlg(test, labels_at_checkpoint, k, p_det)
        #det_time_count += time.time() - start
        
        #curr_cost = k_means_cost(test,cr )[1]
        det_curr_cost = k_means_cost(test, dr )[1]

        #print(f"pdet = {p_det}, cost= {det_curr_cost}")
        if det_curr_cost < det_lowest:
            det_lowest = det_curr_cost
            best_p_det = p_det
        #if curr_cost < lowest:
        #    lowest = curr_cost
    #cost_algo.append(lowest)
    det_cost_algo.append(det_lowest)
    #time_alg.append(alg1_time_count)
    det_time_alg.append(det_time_count)

    det_results[i] = (det_lowest, best_p_det)

    print(f"Iteration {i}: Best det_lowest = {det_lowest}, Best p_det = {best_p_det}")


    
#print('k means ++', np.average(baseline_10), 'Noisy predictor:', np.average(cost_oracle), 'Sampling:', np.average(cost_sampling),  'Algo1:', np.average(cost_algo), 'Det:',np.average(det_cost_algo),'opt', cost_opt)


# cost_oracle = np.array(cost_oracle) 
# cost_sampling = np.array(cost_sampling) 
# cost_algo = np.array(cost_algo) 
# det_cost_algo = np.array(det_cost_algo)
# baseline_10 = np.array(baseline_10)
# result = np.array([baseline_10, cost_oracle, cost_sampling, cost_algo, det_cost_algo]).T
# mean = np.mean(result, axis = 0)
# std = np.std(result, axis = 0)
# result = np.expand_dims(np.append(mean, std), 0)
# result = np.append(result, [[np.average(cost_opt)]], axis = 1)

# header = ["Params", "k++" ,"Oracle", "Sampling" , "Ergun, Jon, et al.", "Ours", "k++EB" , "OracleEB", "SamplingEB" ,"Ergun, Jon, et al. EB", "OursEB", "OPT"]
# if args.overwrite:
#     w = 'w'
# else:
#     w = 'a'
    
# params = ["Error {} K {} Num Trials {}".format(args.err, args.k, args.nTrials)]
# params_result = list(map(str, result[0].tolist()))
# params.extend(params_result)

# with open(resultFileFormatted,w) as fd:
#     writer = csv.writer(fd, delimiter=',')
#     if args.overwrite:
#         writer.writerows([header, params])
#     else:
#         writer.writerows([params])
        

# #######################################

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

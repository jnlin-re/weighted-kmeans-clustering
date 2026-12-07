import sklearn
from numba import jit
import sys 
import numpy as np
from sklearn.cluster import KMeans
from sklearn.metrics.pairwise import euclidean_distances
import random
import time
from geom_median.numpy  import compute_geometric_median

def get_nearest_k_points(points, P, k):
    distances = euclidean_distances(P.reshape(1, -1), points)  # 计算点 P 到所有其他点的距离
    nearest_indices = np.argsort(distances.flatten())[:k]  # 获取最近 K 个点的索引
    nearest_points = points[nearest_indices]  # 获取最近 K 个点的坐标
    return nearest_points

def get_nearest_k_points_in_cluster(P, cluster_points, k):
    distances = euclidean_distances(P.reshape(1, -1), cluster_points)  # 计算点 P 到簇内所有点的距离
    nearest_indices = np.argsort(distances.flatten())[:k]  # 获取最近 K 个点的索引
    nearest_points_in_cluster = cluster_points[nearest_indices]  # 获取最近 K 个簇内点的坐标
    return nearest_points_in_cluster

def calculate_recall(true_neighbors, predicted_neighbors):
    true_neighbors_set = set(tuple(point) for point in true_neighbors)
    predicted_neighbors_set = set(tuple(point) for point in predicted_neighbors)
    intersection = true_neighbors_set.intersection(predicted_neighbors_set)
    recall = len(intersection) / len(true_neighbors_set)
    return recall

def cal_recall(points, P, cluster_points, k):
    true_neighbors = get_nearest_k_points(points, P, k)
    predicted_neighbors = get_nearest_k_points_in_cluster(P, cluster_points, k)
    return calculate_recall(true_neighbors, predicted_neighbors)
# 计算点 P 的召回率

def unpickle(file):
    import pickle
    with open(file, 'rb') as fo:
        dict = pickle.load(fo, encoding='bytes')
    return dict

# return k means cost given centers
def k_means_cost(points, centers):
    distance = euclidean_distances(points, centers)
    distance = distance**2
    labels = np.argmin(distance, axis=1)
    return labels, np.min(distance, axis = 1).sum()
'改'
def w_k_means_cost(points, centers,weight): 
    distance = euclidean_distances(points, centers)
    distance= distance**2
    weight = weight[:, np.newaxis]
    distance= distance * weight
    '-----------------改'
    return  np.min(distance, axis = 1).sum()

def k_means_labels(points, centers):
    distance = euclidean_distances(points, centers)
    distance = distance**2
    labels = np.argmin(distance, axis=1)
    return labels

'改'
# return k means cost given labels of points
# 带权重版的
def w_kmeans_cost_label(points, labels, num_labels, weight):
    _ , d = np.shape(points)
    centers = np.zeros((num_labels, d))
    good_indices = []
    for i in range(num_labels):
        to_index = np.where(labels == i)[0]
        if len(to_index) > 0:
            curr_points = points[to_index]
            curr_weight = weight[to_index]
            centers[i,:] = np.average(curr_points,weights= curr_weight,axis =0)
            good_indices.append(i)
        else:
            pass
    centers = centers[good_indices,:]
        
    return w_k_means_cost(points, centers,weight), k_means_labels(points, centers)

# return k means cost given centers
def k_medians_cost(points, centers):
    distance = euclidean_distances(points, centers)
    labels = np.argmin(distance, axis=1)
    return labels, np.min(distance, axis = 1).sum()

def k_medians_labels(points, centers):
    distance = euclidean_distances(points, centers)
    labels = np.argmin(distance, axis=1)
    return labels

# return k means cost given labels of points
def kmedians_cost_label(points, labels, num_labels):
    _ , d = np.shape(points)
    centers = np.zeros((num_labels, d))
    good_indices = []
    for i in range(num_labels):
        to_index = np.where(labels == i)[0]
        if len(to_index) > 0:
            curr_points = points[to_index]
            centers[i,:] = compute_geometric_median(curr_points).median
            good_indices.append(i)
        else:
            pass
    centers = centers[good_indices,:]
        
    return k_medians_cost(points, centers)

def distance(p1,weight , p2): 
    
    return weight*np.sum((p1 - p2)**2)

def kpp2(data, k, weights): 
    ''' 
    initialized the centroids for K-means++ 
    inputs: 
        data - numpy array of data points
        k - number of clusters  
    '''
    ## initialize the centroids list and add 
    ## a randomly selected data point to the list 
    n,d = data.shape
    centroids = np.zeros((k, d))
    centroids_idx = [np.random.randint(n)]
    centroids[0,:] = data[centroids_idx[0], :]
    # weight=randon_weight(data.shape[1]) 
    # weight = weight[:, np.newaxis]
    # w_points= np.multiply(data, weight)
    '------------改'
    ## compute remaining k - 1 centroids 
    for c_id in range(k - 1): 
        ## initialize a list to store distances of data 
        ## points from nearest centroid 
        dist = [] 
        for i in range(data.shape[0]): 
            point = data[i, :] 
            weight = weights[i]
            d = sys.maxsize 

            ## compute distance of 'point' from each of the previously  
            ## selected centroid and store the minimum distance  
            for j in range(len(centroids)): 
                temp_dist =distance(point, weight, centroids[j])
                '-------------改'
                d = min(d, temp_dist) 
            dist.append(d) 
        
        ## select data point with maximum distance as our next centroid 
        dist = np.array(dist) 
        probabilities = dist/dist.sum()
        sampled_center = int(np.random.choice(n, p=probabilities, size=1))
        while sampled_center in centroids_idx:
            sampled_center = int(np.random.choice(n, p=probabilities, size=1))
        centroids_idx.append(sampled_center)
        # next_centroid = data[sampled_center, :] 
        centroids[c_id+1,:] = data[sampled_center, :]
        dist = [] 
    return centroids  

def hard_noisy_oracle(data, label, prob_error):
     
    num_labels = len(np.unique(label))
    new_label = np.copy(label)
    for i in range(num_labels):
        to_index = np.where(label == i)[0]
        numCorrupt = int(np.floor(prob_error * len(to_index)))
        mean = np.mean(data[to_index], axis = 0, keepdims=True)
        dist = euclidean_distances(mean, data[to_index])
        index_to_remove = np.argsort(dist)[0,:numCorrupt]
        #print(index_to_remove)
        randChoice = list(range(0, i)) + list(range(i+1, num_labels))
        #print(np.shape(new_label[index_to_remove] ))
        new_label[to_index[index_to_remove]] = np.random.choice(randChoice, size = numCorrupt)
    #print(sum(new_label != label)/len(label))
    return new_label

# 带权重

def w_hard_noisy_oracle(data,weight, label, prob_error):
     
    num_labels = len(np.unique(label))
    new_label = np.copy(label)
    for i in range(num_labels):
        to_index = np.where(label == i)[0]
        w_sum = weight[to_index].sum()
        numCorrupt = int(np.floor(prob_error * w_sum))

        mean =np.average(data[to_index],weights= weight[to_index],axis =0,keepdims=True)
        dist = euclidean_distances(mean, data[to_index])

        index_to_remove = np.argsort(dist)[0,:len(to_index)]
        remove = []
        cnt = 0
        for j in index_to_remove:
            if (numCorrupt - weight[to_index[j]] >= 0):
                numCorrupt -= weight[to_index[j]]
                remove.append(to_index[j])
                cnt += 1
            else:
                break
        
        # print("扰动的个数：",len(remove))
        #print(index_to_remove)
        randChoice = list(range(0, i)) + list(range(i+1, num_labels))
        #print(np.shape(new_label[index_to_remove] ))
        new_label[remove] = np.random.choice(randChoice, size = cnt)
        
    #print(sum(new_label != label)/len(label))
    return new_label

# def w_hard_noisy_oracle(data, weight, label, prob_error):
#     num_labels = len(np.unique(label))
#     new_label = np.copy(label)

#     for i in range(num_labels):
#         to_index = np.where(label == i)[0]

#         if len(to_index) == 0:
#             continue  

#         numCorrupt = max(1,  int(np.floor(prob_error * len(to_index)))) 
#         print("扰动的个数：",numCorrupt)
#         mean = np.average(data[to_index], weights=weight[to_index], axis=0, keepdims=True)
#         dist = euclidean_distances(mean, data[to_index])
#         index_to_remove = np.argsort(dist[0])[:numCorrupt]  

#         randChoice = [x for x in range(num_labels) if x != i]  
#         new_label[to_index[index_to_remove]] = np.random.choice(randChoice, size=len(index_to_remove), replace=True)

#     return new_label

def w_noisy_centroids(data,weight,oracle_labels):
    oracle_centroids = []
    oracle_num = len(np.unique(oracle_labels))
    for i in range(oracle_num):
        to_index = np.where(oracle_labels == i)[0]
        oracle_centroids.append(np.average(data[to_index],weights= weight[to_index],axis =0))

    return oracle_centroids

    
def hard_noisy_oracle_median(data, label, prob_error):
    
    num_labels = len(np.unique(label))
    new_label = np.copy(label)
    for i in range(num_labels):
        to_index = np.where(label == i)[0]
        numCorrupt = int(np.floor(prob_error * len(to_index)))
        median = [compute_geometric_median(data[to_index]).median]
        dist = euclidean_distances(median, data[to_index])
        index_to_remove = np.argsort(dist)[0,:numCorrupt]
        #print(index_to_remove)
        randChoice = list(range(0, i)) + list(range(i+1, num_labels))
        #print(np.shape(new_label[index_to_remove] ))
        new_label[to_index[index_to_remove]] = np.random.choice(randChoice, size = numCorrupt)
    return new_label


# faster version of algorithm 2 using numba jit, tested with this version
@jit(nopython=True)
def algo2new(points, eps):
    
    n = len(points)
    
    if n <= 10:
        return points.mean()
    
    to_return = 0.0
    for i in range(1):
        points = np.random.permutation(points)
        X1 = points[:n//2]
        X2 = points[n//2:]
        X1 = np.sort(X1)

        counter = int((1-5*eps)*(n//2))

        
        if counter == 1:
            to_return += X2.mean()
        else:
            X1_left = X1[:-counter+1]
            X1_right = X1[counter-1:]

            good_indx = np.argmin(X1_right-X1_left)
            a = X1_left[good_indx]
            b = X1_right[good_indx]
            to_index = np.where((a <= X2) & (X2 <= b))[0]
            if len(to_index) == 0:
                to_return += 0.0
            else:
                to_return += X2[to_index].mean()

    return to_return/1
    
# 带权重
'改'
@jit(nopython=True)
def w_algo2new(points,weight, eps): 
    n = len(points)
    if n <= 10:
        return np.average(points, weights=weight)
    '-------------改'
    to_return = 0.0
    for i in range(25):
        indices = np.random.permutation(n)
        X1_indices = indices[:n//2]
        X2_indices = indices[n//2:]
        X1_indices = np.sort(X1_indices)
        X1_point=points[X1_indices]
        X2_point=points[X2_indices]
        X2_weight=weight[X2_indices]
        counter = int((1-5*eps)*(n//2))
        if counter == 1:
            to_return += np.average(X2_point, weights=X2_weight)
        else:
            X1_left = X1_point[:-counter+1]
            X1_right = X1_point[counter-1:]
            good_indx = np.argmin(X1_right-X1_left)
            a = X1_left[good_indx]
            b = X1_right[good_indx]
            to_index = np.where((a <= X2_point) & (X2_point <= b))[0]
            
            if len(to_index) == 0:
                to_return += 0.0
            else:
                to_return += np.average(X2_point[to_index], weights=X2_weight[to_index])
    return to_return/25.0

# algorithm 2 from paper without jit, not tested
def algo2(points, eps):
    n = len(points)
    
    to_return = 0.0
    if n < 10:
        return sum(points)/n

    for i in range(25):
        # randomly partition points into two groups of equal size
        points = np.random.permutation(points)
        X1 = points[:n//2]
        X2 = points[n//2:]
        X1 = np.sort(X1)

        # find interval of X1 with (1-eps) fraction of points
        # call this interval [a,b]
        counter = int((1-5*eps)*(n//2))
        curr_len = float('inf')
        a = 0
        b = 0
        for i in range(n//2-counter+1):
            curr_int_left = X1[i]
            curr_int_right = X1[i+counter-1]
            if curr_int_right -  curr_int_left < curr_len:
                a = curr_int_left
                b = curr_int_right
                curr_len = b - a
        X2_filtered = [x for x in X2 if a <= x <= b]


        # return average of points in X2 that are in [a,b]
        if len(X2_filtered) == 0:
            to_return += 0.0
        else:
            to_return += sum(X2_filtered)/len(X2_filtered)
    return to_return/25.0

# main algo of paper
def algo1(points, oracle_labels, k, eps):
    n,d = points.shape
    centers = np.zeros((k, d))
    labels_so_far = []

    # loop over each label
    for i in range(k):
                                                    
        # get labels that haven't been processed so far
        good_indices = np.where(~np.isin(oracle_labels, labels_so_far))[0]
        curr_labels = oracle_labels[good_indices]
        
        if len(curr_labels) > 0:

            # get most common label
            label_counts = np.bincount(curr_labels)
            most_common_label = np.argmax(label_counts)
            points_with_labels = points[np.where(oracle_labels == most_common_label)[0]]


            # for most common label, loop over each dimension and run alg 2
            for j in range(d):
                curr_dim_points = points_with_labels[:,j]
                curr_dim_center = algo2new(curr_dim_points, eps)
                centers[most_common_label, j] = curr_dim_center
            
            labels_so_far.append(most_common_label)

                
        else:
            pass
    return centers

# 带权重

def w_algo1(points, weight,oracle_labels, k, eps):
    if weight.shape[0]!=points.shape[0]:
        print("The shapes of a and weights differ")
        pass

    n,d = points.shape
    centers = np.zeros((k, d))
    labels_so_far = []

    # loop over each label
    for i in range(k):
        
        # get labels that haven't been processed so far
        good_indices = np.where(~np.isin(oracle_labels, labels_so_far))[0]
        curr_labels = oracle_labels[good_indices]
        
        if len(curr_labels) > 0:
            
            # get most common label
            label_counts = np.bincount(curr_labels)
            most_common_label = np.argmax(label_counts)
            points_with_labels = points[np.where(oracle_labels == most_common_label)[0]]


            # for most common label, loop over each dimension and run alg 2
            for j in range(d):
                curr_dim_points = points_with_labels[:,j]
                curr_dim_center = w_algo2new(curr_dim_points, weight, eps)
                centers[most_common_label, j] = curr_dim_center
            
            labels_so_far.append(most_common_label)

                
        else:
            pass
    return centers

#sampling baseline
def sampling_baseline(points, labels,  num_labels, rate = 50):
    n,d = np.shape(points)
    rate = rate/100.0
    centers = np.zeros((num_labels, d))
    good_indices = []
    for i in range(num_labels):
        to_index = np.where(labels == i)[0]
        size_to_keep = int(rate*len(to_index))
        if size_to_keep > 0:
            to_index = np.random.permutation(to_index)
            curr_points = points[to_index[:size_to_keep]]
            centers[i,:] = np.average(curr_points, axis = 0)
            good_indices.append(i)
        else:
            pass
    centers = centers[good_indices,:]
    return k_means_cost(points, centers)
'改'
# 带权重版的
def w_sampling_baseline(points, labels,  num_labels, weight, rate = 50):
    n,d = np.shape(points)
    rate = rate/100.0
    centers = np.zeros((num_labels, d))
    good_indices = []
    for i in range(num_labels):
        to_index = np.where(labels == i)[0]
        w_sum = weight[to_index].sum()
        size_to_keep = int(rate * w_sum)
        if size_to_keep > 0:
            to_index = np.random.permutation(to_index) 
            curr_points = []
            curr_weight = []
            for j in to_index:
                if size_to_keep - weight[j] >= 0:
                    curr_points.append(points[j])
                    curr_weight.append(weight[j])
                    size_to_keep -= weight[j]
                else:
                    curr_points.append(points[j])
                    curr_weight.append(size_to_keep)
                    break
            centers[i,:] = np.average(curr_points, weights=curr_weight,axis=0)
            good_indices.append(i)
        else:
            pass
    centers = centers[good_indices,:]
    return w_k_means_cost(points, centers, weight)

def samplingResult(points, labels,  num_labels):
    sampling_cost = np.inf
    for i in range(1, 51):
        curr_error = sampling_baseline(points, labels, num_labels, i)[1]
        if curr_error < sampling_cost:
            sampling_cost = curr_error
    return sampling_cost

# 带权重版
'改'
def w_samplingResult(points, labels,  num_labels, weight):
    sampling_cost = np.inf
    for i in range(1, 51):
        curr_error = w_sampling_baseline(points, labels, num_labels,weight,  i)
        if curr_error < sampling_cost:
            sampling_cost = curr_error
    return sampling_cost

#sampling baseline
def sampling_baseline_medians(points, labels,  num_labels, rate = 50):
    n,d = np.shape(points)
    rate = rate/100.0
    centers = np.zeros((num_labels, d))
    good_indices = []
    for i in range(num_labels):
        to_index = np.where(labels == i)[0]
        size_to_keep = int(rate*len(to_index))
        if size_to_keep > 0:
            to_index = np.random.permutation(to_index)
            curr_points = points[to_index[:size_to_keep]]
            centers[i,:] = compute_geometric_median(curr_points).median
            good_indices.append(i)
        else:
            pass
    #print(len(good_indices))
    centers = centers[good_indices,:]
    return k_medians_cost(points, centers)

def samplingResultMedians(points, labels,  num_labels):
    sampling_cost = np.inf
    for i in range(1, 51):
        curr_error = sampling_baseline_medians(points, labels, num_labels, i)[1]
        if curr_error < sampling_cost:
            sampling_cost = curr_error
    return sampling_cost
            


def detAlg(points, oracle_labels, k, eps):
    st = time.time()
    n,d = points.shape
    centers = np.zeros((k, d))
    det_time = 0
    sort_time = 0
    p = 0
    
    # loop over each label
    for i in range(k):
        # at = time.time()
        points_with_labels = points[np.where(oracle_labels == i)[0]]
        # p += time.time() - at
        for j in range(d):
            # at = time.time()
            curr_dim_points = points_with_labels[:,j]
            # p += time.time() - at
            start = time.time()
            curr_dim_center= smallCluster(curr_dim_points, eps)
            # sort_time += _time
            det_time += time.time() - start
            centers[i, j] = curr_dim_center
    # print("总时间: ",time.time() - st)
    # print("small_time: ",det_time)
    # # print("sort: ",sort_time)
    # print("占比: ",det_time/(time.time() - st))
    return centers



def w_detAlg(points, weight, oracle_labels, k, eps):
    n,d = points.shape
    centers = np.zeros((k, d))
    time_sum1 = 0
    time_sum2 = 0
    time_sum3 = 0
    index_sum = []
    w_sum = []
    # start = time.time()
    for i in range(k):
        index_sum.append(np.where(oracle_labels == i)[0])
        w_sum.append(weight[index_sum[i]].sum())
        

    st = time.time()
    for i in range(k):
        points_with_labels = points[index_sum[i]]
        weight_with_labels = weight[index_sum[i]]
        w_sum_1 = w_sum[i]
        for j in range(d):
            # start = time.time()
            curr_dim_points = points_with_labels[:,j]
            sort_index = np.argsort(curr_dim_points)
            curr_point = curr_dim_points[sort_index]
            curr_weight = weight_with_labels[sort_index]
            # time_sum2 += time.time() - start
            # start = time.time()
            curr_dim_center= w_smallCluster(curr_point, curr_weight, w_sum_1,  eps)
            # time_sum1 += time.time() - start
            centers[i, j] = curr_dim_center

    return centers



def new_w_detAlg(points, weight, oracle_labels, k, eps):
    n,d = points.shape
    centers = np.zeros((k, d))
    time_sum1 = 0
    time_sum2 = 0
    time_sum3 = 0
    index_sum = []
    w_sum = []
    # start = time.time()
    for i in range(k):
        index_sum.append(np.where(oracle_labels == i)[0])
        w_sum.append(weight[index_sum[i]].sum())
        

    st = time.time()
    for i in range(k):
        points_with_labels = points[index_sum[i]]
        weight_with_labels = weight[index_sum[i]]
        w_sum_1 = w_sum[i]
        for j in range(d):
            # start = time.time()
            curr_dim_points = points_with_labels[:,j]
            sort_index = np.argsort(curr_dim_points)
            curr_point = curr_dim_points[sort_index]
            curr_weight = weight_with_labels[sort_index]
            # time_sum2 += time.time() - start
            # start = time.time()
            curr_dim_center= new_w_smallCluster(curr_point, curr_weight, w_sum_1,  eps)
            # time_sum1 += time.time() - start
            centers[i, j] = curr_dim_center
    
    return centers

@jit(nopython=True)
def w_smallCluster(L, weight ,w_sum, eps):
    K = int(np.floor(w_sum*(1-eps)))
    # 赋初值
    p = K
    l = r = flag= 0
    S_square=S_molecule=S_denominator= 0
    
    best_cost = np.inf
    costList = []
    square = np.zeros(np.shape(L))
    molecule = np.zeros(np.shape(L))
    square_2 = np.zeros(np.shape(L))
    # 预处理
    
    for i in range(len(L)):
        square[i] = weight[i] * L[i] * L[i]
        square_2[i] = L[i] * L[i]
        molecule[i] = weight[i] * L[i]
        if(flag == 0 and p < weight[i]):
            flag = 1
        if(flag == 0):
            p -= weight[i]
            S_square += square[r]
            S_molecule += molecule[r]
            r = i + 1

    r_cnt = weight[r] - p
    if(r == 0):
        l_cnt = p;
    else:
        l_cnt = weight[0]
    S_square += p * L[r] * L[r]
    S_molecule += p * L[r]
    S_denominator = K
    while(r < len(L)):
        cost_all = S_square - S_molecule**2/S_denominator
        costList.append(cost_all)
        if cost_all < best_cost:
            best_mean = S_molecule/S_denominator
            best_cost = cost_all
        r_cnt -= 1
        l_cnt -= 1
        S_square -= square_2[l]
        S_molecule -=  L [l] 
        S_square += square_2[r]
        S_molecule +=  L [r] 
        if(r_cnt <= 0):
            r += 1
            r_cnt = weight[r]
        if(l_cnt <= 0):
            l += 1
            l_cnt = weight[l]
   
    return best_mean

@jit(nopython=True)
def new_w_smallCluster(L, weight ,w_sum, eps):
    K = int(np.floor(w_sum*(1-eps)))
    # 赋初值
    p = K
    l = r = flag= 0
    S_square=S_molecule=S_denominator= 0
    best_cost = np.inf
    costList = []
    square = np.zeros(np.shape(L))
    molecule = np.zeros(np.shape(L))
    square_2 = np.zeros(np.shape(L))
    # 预处理
    
    for i in range(len(L)):
        square_2[i] = L[i] * L[i]
        square[i] = weight[i] * square_2[i]
        molecule[i] = weight[i] * L[i]
        if(flag == 0 and p < weight[i]):
            flag = 1
        if(flag == 0):
            p -= weight[i]
            S_square += square[r]
            S_molecule += molecule[r]
            r = i + 1

    r_cnt = weight[r] - p
    if(r == 0):
        l_cnt = p;
    else:
        l_cnt = weight[0]
    S_square += p * L[r] * L[r]
    S_molecule += p * L[r]
    S_denominator = K
    
    while(r < len(L)):
        cost_all = S_square - S_molecule**2/S_denominator
        costList.append(cost_all)
        if cost_all < best_cost:
            best_mean = S_molecule/S_denominator
            best_cost = cost_all
        out = min(r_cnt,l_cnt)
        r_cnt -= out
        l_cnt -= out
        S_square -= square_2[l] * out
        S_molecule -=  L [l] *out
        S_square += square_2[r] * out
        S_molecule +=  L [r] * out

        if(r_cnt <= 0):
            r += 1
            r_cnt = weight[r]
        if(l_cnt <= 0):
            l += 1
            l_cnt = weight[l]
    
    return best_mean

# 带权重
'改'
# def w_detAlg(points, weight, oracle_labels, k, eps):
#     n,d = points.shape
#     centers = np.zeros((k, d))
#     time_sum1 = 0
#     time_sum2 = 0
#     time_sum3 = 0
#     index_sum = []
#     w_sum = []
#     start = time.time()
#     for i in range(k):
#         index_sum.append(np.where(oracle_labels == i)[0])
#         w_sum.append(weight[index_sum[i]].sum())
        

#     st = time.time()
#     for i in range(k):
#         points_with_labels = points[index_sum[i]]
#         weight_with_labels = weight[index_sum[i]]
#         w_sum_1 = w_sum[i]
#         for j in range(d):
#             curr_dim_points = points_with_labels[:,j]
#             start = time.time()
#             curr_dim_center= w_smallCluster(curr_dim_points, weight_with_labels, w_sum_1,  eps)
#             # curr_dim_center= qifa_smallCluster(curr_dim_points, weight_with_labels, w_sum_1,  eps,30)
#             time_sum1 += time.time() - start
#             centers[i, j] = curr_dim_center

#     print("总时间: ",time.time() - st)
#     # print("结构体排序: ",time_sum2 )
#     print("time_smallcluster :",time_sum1)
#     print("占比: ",time_sum1/(time.time() - st))
    
#     return centers

@jit(nopython=True)
def smallCluster(L, eps):
    K = int(np.floor(len(L)*(1-eps)))
    # start = time.time()
    L = np.sort(L)
    # en = time.time() - start
    S = np.sum(L[:K])
    S_square = np.sum((L**2)[:K])    
    best_mean = S / K
    best_cost = S_square - S**2 / K
    costList = []
    costList.append(best_cost)
    for i in range(K, len(L)):
        S_square += L[i]**2 - L[i-K]**2 
        S += L[i] - L[i-K] 
        cost_all = S_square - S**2 / (K)
        costList.append(cost_all)
        if cost_all < best_cost:
            best_mean = S/K
            best_cost = cost_all

    return best_mean

def qifa_smallCluster(L, weight ,w_sum, eps , n):
    new_point = []
    sort_index = np.argsort(L)
    L = L[sort_index]
    weight = weight[sort_index]
    K = int(np.floor(w_sum*(1-eps)))
    best_cost = np.inf
    for i in range(n):
        new_index = np.random.choice(L.shape[0], size = K)
        new_point = L[new_index]
        new_weight = weight[new_index]
        center = np.average(new_point, weights=new_weight,axis=0)
        cost_all = w_k_means_cost(new_point,center,new_weight)
        if(cost_all < best_cost):
            best_cost = cost_all
            best_mean = center
    return best_mean


# 带权重
'改'
# @jit(nopython=True)
# def w_smallCluster(L, weight ,w_sum, eps):
#     sort_index = np.argsort(L)
#     L = L[sort_index]
#     weight = weight[sort_index]
#     K = int(np.floor(w_sum*(1-eps)))
#     # 赋初值
#     p = K
#     l = r = flag= 0
#     S_square=S_molecule=S_denominator= 0
    
#     best_cost = np.inf
#     costList = []
#     square = np.zeros(np.shape(L))
#     molecule = np.zeros(np.shape(L))
#     square_2 = np.zeros(np.shape(L))
#     # 预处理
    
#     for i in range(len(L)):
#         square[i] = weight[i] * L[i] * L[i]
#         square_2[i] = L[i] * L[i]
#         molecule[i] = weight[i] * L[i]
#         if(flag == 0 and p < weight[i]):
#             flag = 1
#         if(flag == 0):
#             p -= weight[i]
#             S_square += square[r]
#             S_molecule += molecule[r]
#             r = i + 1

#     r_cnt = weight[r] - p
#     l_cnt = weight[0]
#     S_square += p * L[r] * L[r]
#     S_molecule += p * L[r]
#     S_denominator = K
#     while(r < len(L)):
#         cost_all = S_square - S_molecule**2/S_denominator
#         costList.append(cost_all)
#         if cost_all < best_cost:
#             best_mean = S_molecule/S_denominator
#             best_cost = cost_all
#         r_cnt -= 1
#         l_cnt -= 1
#         S_square -= square_2[l]
#         S_molecule -=  L [l] 
#         S_square += square_2[r]
#         S_molecule +=  L [r] 
#         if(r_cnt <= 0):
#             r += 1
#             r_cnt = weight[r]
#         if(l_cnt <= 0):
#             l += 1
#             l_cnt = weight[l]
   
#     return best_mean

# @jit(nopython=True)
# def w_smallCluster(L, weight ,w_sum, eps):
#     K = int(np.floor(w_sum*(1-eps)))
#     # 赋初值
#     p = K
#     l = r = flag = 0
#     S_square=S_molecule=S_denominator= 0
#     cnt = weight[0]
#     best_cost = np.inf
#     costList = []
#     square = np.zeros(np.shape(L))
#     molecule = np.zeros(np.shape(L))
#     yu_time = 0
#     # 预处理
#     start =time.time()
#     for i in range(len(L)):
#         square[i] = L[i] * L[i]
#         # square[i] = weight[i] * L[i] * L[i]
#         molecule[i] = weight[i] * L[i]
#     yu_time += time.time() - start

#     while r<len(L):
#         p -= weight[r]
#         while p<0:
#             if flag == 0:
#                 flag = 1
#                 S_square += (weight[r] + p) * square[r]
#                 # S_square += square[r] / weight[r] * (weight[r] + p)
#                 S_molecule += (weight[r] + p) * L [r]
#                 S_denominator += weight[r] + p
#                 cost_all = S_square - S_molecule**2/S_denominator
#             else:
#                 S_square += square[r]
#                 S_molecule += L [r]
#                 S_denominator += 1
#                 flag -= 1
#                 cost_all = S_square - S_molecule**2/S_denominator
#             costList.append(cost_all)
#             if cost_all < best_cost:
#                 best_mean = S_molecule/S_denominator
#                 best_cost = cost_all
#             S_square -= square[l] 
#             S_molecule -=  L [l]
#             S_denominator -= 1
#             p += 1
#             cnt -=1
#             p += weight[r]  
#             if cnt == 0:
#                 l+=1 
#                 cnt = weight[l]
#         if flag == 1:
#             r +=1
#             flag = 0
#             continue
#         S_square += square[r] * weight[r]
#         # S_square += square[r]
#         S_molecule += molecule[r]
#         S_denominator += weight[r]
#         r+=1
    
#     costList.append(best_cost)
#     # time_ = time.time() - star
#     # return best_mean
#     return best_mean, yu_time

def algo1Medians(points, oracle_labels, k, eps, iterN = 1):
    n,d = points.shape
    centers = np.zeros((k, d))
    sampleN = int(1/eps**4 * (np.log(k/ eps))**2)

    # loop over each label
    for i in range(k):
        points_with_labels = np.where(oracle_labels == i)[0]
        if len(points_with_labels) < sampleN:
            #print("not enogh points for", k)
            #print(points[points_with_labels])
            centers[i] =  compute_geometric_median(points[points_with_labels]).median
        else:
            best = float('inf')
            for j in range(iterN):
                randSubset = points[np.random.choice(points_with_labels, sampleN)]
                gm = compute_geometric_median(randSubset).median
                if iterN > 1:
                    cost = k_medians_cost(points[points_with_labels], [gm])[1]
                    if cost < best:
                        best = cost
                        centers[i] = gm
                else:
                    centers[i] = gm
                    
    return centers

def algo2Medians(points, oracle_labels, k, eps, iterN = 1):

    n,d = points.shape
    centers = np.zeros((k, d))
    # loop over each label
    for i in range(k):
        points_with_labels = np.where(oracle_labels == i)[0]
        m_i = len(points_with_labels)
        best = float('inf')
        for j in range(iterN):
            randPoint = np.random.choice(points_with_labels)
            randDist = euclidean_distances(points[[randPoint]], points[points_with_labels])
            
            index_to_keep = np.argsort(randDist)[0,: int((1-eps) * m_i)]
            #print(np.argsort(randDist))
            #print(len(index_to_keep), len(points_with_labels))
            randSubset = points[points_with_labels[index_to_keep]]
            gm = compute_geometric_median(randSubset).median
            #print(np.average(randSubset, axis = 0))
            if iterN > 1:
                
                cost = k_medians_cost(points[points_with_labels], [gm])[1]
                if cost < best:
                    best = cost
                    centers[i] = gm
            else:
                centers[i] = gm

    return centers
    
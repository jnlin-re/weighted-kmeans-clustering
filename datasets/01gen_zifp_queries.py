import h5py
import numpy as np
import random
import math
from scipy import special

def generate_zipf_index(old_num, new_num):
    """
    a ： zipf 参数
    :param old_num: 原来不重复查询的数据量
    :param new_num: 符合zipf分布的重复数据量
    :return: 符合zipf分布的序列
    """
    a = 2.0  # parameter
    x = np.arange(1, old_num + 1) #x = [1 - 4000]
    y = x ** (-a) / special.zetac(a)

    total = 0
    for i in y:
        total += i
    y = y / total * new_num

    total = 0
    for i in range(len(y)):
        y[i] = math.ceil(y[i])
        total += y[i]
    y[0] -= (total - new_num)
    print("zipf[0]:{}   zipf[1]:{}".format(y[0], y[1]))
    return y

def convert2combine(dim, total_num):
    """
    根据数据的维度与想要改变的数量，在原数据及中选取需要改变几位
    :param dim:
    :param total_num:
    :return:
    """

    res_num = total_num

    b = 1
    choices_num = dim
    combine_list = [dim]
    all_choice = choices_num

    while choices_num < res_num:
        res_num -= choices_num

        b += 1
        choices_num = combine(dim, b)
        combine_list.append(choices_num)
        all_choice += choices_num

    return all_choice, combine_list

def convert2index(combine_list, num):
    """
    :param combine_list:从下标零开始改变
    :param num:从零开始
    :return:
    """
    res_num = num
    dim = combine_list[0]

    index = 0
    while res_num >= combine_list[index]:
        res_num -= combine_list[index]
        index += 1

    if index > 0:
        change_index = []
        a = combine_list[0]
        b = index + 1  # change b bit
        while b > 1:
            choice_num = combine(a - 1, b - 1)
            while res_num >= choice_num:
                res_num -= choice_num
                a -= 1
                choice_num = combine(a - 1, b - 1)
            change_index.append(dim - a)
            b -= 1

        change_index.append(dim - a + res_num + 1)

        return change_index
    else:
        return [res_num]

def combine(a, b):
    """
    生成组合种数
    :param a:
    :param b:
    :return: C(a, b)
    """
    sum = 1
    start = b
    while start > 0:
        sum *= (a - start + 1)
        start -= 1
    start = b
    while start > 1:
        sum /= start
        start -= 1
    return int(sum)

def generate_ZipfQueryI(increase_indexList, change_list, Clist, query, groundTruth, dataset, factor=0.2):
    new_queryMatrix = []
    start = 0
    for no, num in enumerate(increase_indexList):
        num = int(num)
        original_query = query[no]
        gt = dataset[int(groundTruth[no][0][0])]
        factor_query = (original_query - gt) * factor

        for i in range(num):
            change_bit = convert2index(Clist, change_list[start + i])  #数组：改变维度的下标
            # 增加改变维度的数量
            random_num = random.randint(1,10)
            while random_num != 0:
                # 随机选择维度
                rd = random.randint(0,99)
                if rd in change_bit:
                    continue
                change_bit.append(rd)
                random_num -= 1

            new_query = original_query.copy()
            flag_list = np.random.randint(0, 2, len(change_bit))  # choice + or -: 0是+，1是减
            for bit_index, bit in enumerate(change_bit):
                if flag_list[bit_index] == 0:  # add
                    change_factor = np.ceil(factor_query[bit])   #int类型
                    # change_factor = factor_query[bit]
                else:  # delete
                    change_factor = -np.ceil(factor_query[bit])  #int类型
                    # change_factor = -factor_query[bit]
                if new_query[bit] + change_factor < 0:
                    new_query[bit] -= change_factor
                else:
                    new_query[bit] += change_factor
            new_queryMatrix.append(new_query)
        start += num

    new_queryMatrix = np.asarray(new_queryMatrix)
    return new_queryMatrix


if __name__ == '__main__':
    original_query_size = 4000
    build_query_size = 20000

    new_index_list = generate_zipf_index(original_query_size, build_query_size - original_query_size)
    new_index_list = np.asarray(new_index_list)
    # for item in new_index_list:
    #     print(item)
    # for index, item in enumerate(new_index_list):
    #     new_index_list[index] = 6

    tmp = 0
    for i in new_index_list:
        tmp += i
    tmp = int(tmp)
    print("查询数据长度：", original_query_size, "扩展长度：", tmp)

    dataset_name  = 'spacev10M'
    # 读取数据集
    with open(f'./DataSet/{dataset_name}/convert_file/{dataset_name}_dataset.fbin', 'rb') as f:
        shape = np.fromfile(f, dtype=np.int32, count=2)
        n, d = shape
        print("dataset.shape = ",n , d)
        f.seek(2 * np.dtype(np.int32).itemsize)  # 跳过前两个 int32 数据
        base_data = np.fromfile(f, dtype=np.float32)
        Dataset = base_data.reshape(-1, shape[1])
    # 读取query和gt
    with h5py.File(f'./DataSet/{dataset_name}/{dataset_name}_query.hdf5', 'r') as f:
        Query = f['Query']
        Query = np.asarray(Query)
        GroundTruth = f['GroundTruth']
        GroundTruth = np.asarray(GroundTruth)

    all_choice, combine_list = convert2combine(d, tmp)  # choice change tmp need last dim
    print("total choice {}   total increase {}".format(all_choice, tmp))
    new_query_change_list = random.sample(range(all_choice), int(tmp))  # choice change which dim
    print(combine_list)

    #根据重复序列与最近值生成重复查询
    new_Query = None
    new_Query = generate_ZipfQueryI(new_index_list, new_query_change_list, combine_list, Query, GroundTruth, Dataset)
    new_Query = np.vstack((Query, new_Query))

    with h5py.File("./DataSet/{}/{}_zipf.hdf5".format(dataset_name, dataset_name), "w") as hf:
        hf.create_dataset('Query', data=new_Query)

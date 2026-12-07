import h5py

def delete_all_except_dataset(file_path, dataset_name):
    # 打开 HDF5 文件
    with h5py.File(file_path, 'a') as file:
        keys_to_delete = [key for key in file.keys() if key != dataset_name]
        # 遍历并删除不是指定数据集的所有其他项
        for key in keys_to_delete:
            del file[key]
            print(f"已删除: {key}")

# 替换 'your_file.hdf5' 为你的 HDF5 文件路径
file_path = r"C:\Users\86189\OneDrive\python\k-mean加权聚类\学习增强加权聚类数据集\sift1M.hdf5"
dataset_name = 'DataSet'  # 保留的数据集名称
delete_all_except_dataset(file_path, dataset_name)

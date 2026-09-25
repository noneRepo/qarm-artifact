# import numpy as np
# from torch.utils.data import Dataset

# def remove_invalid_values(data):
#     """
#     移除包含无效值（如 NaN 或零值）的时间步长。

#     参数：
#     - data: 原始时间序列数据 (3D 或 4D array)

#     返回：
#     - data_cleaned: 移除无效值后的数据
#     """
#     # 动态确定需要检查的维度
#     num_dims = data.ndim
#     if num_dims == 4:
#         axis_to_check = (2, 3)  # 对于 4D 数据，检查最后两个维度
#     elif num_dims == 3:
#         axis_to_check = (2,)  # 对于 3D 数据，检查最后一个维度
#     else:
#         raise ValueError(f"Unexpected data dimensions: {num_dims}")

#     # 检查数据中是否存在 NaN 或零值
#     valid_mask = ~np.any(np.isnan(data) | (data == 0), axis=axis_to_check)  # shape: (samples, time_steps)
#     print(f"Valid mask shape: {valid_mask.shape}")  # 调试输出 valid_mask 的形状

#     # 按样本逐个移除无效时间步长
#     cleaned_data = []
#     for sample_idx in range(data.shape[0]):  # 遍历每个样本
#         sample = data[sample_idx]  # shape: (time_steps, ...)
#         mask = valid_mask[sample_idx]  # 对应样本的有效时间步掩码
#         cleaned_sample = sample[mask]  # 使用布尔掩码进行时间步筛选
#         cleaned_data.append(cleaned_sample)

#     # 将清理后的数据重新拼接为数组
#     data_cleaned = np.array(cleaned_data, dtype=data.dtype)
#     return data_cleaned

# class TPDataset(Dataset):
#     def __init__(self, data_path, keys=('x', 'y')):
#         """
#         数据加载和预处理。

#         参数：
#         - data_path: 数据文件路径（.npz 格式）。
#         - keys: 数据中包含的关键字 (如 'x', 'y')。
#         """
#         self.data_path = data_path
#         self.keys = keys

#         # 加载数据
#         data_npz = np.load(data_path)
#         self.data = {k: data_npz[k] for k in self.keys}

#         # 对每个数据键进行无效值移除
#         for key in self.keys:
#             print(f"Before cleaning {key}: shape = {self.data[key].shape}")
#             self.data[key] = remove_invalid_values(self.data[key])
#             print(f"After cleaning {key}: shape = {self.data[key].shape}")

#     def fit(self, scaler):
#         """
#         对数据进行归一化处理。
#         """
#         key = self.keys[0]
#         self.data[key] = scaler.transform(self.data[key])

#         key = self.keys[-1]
#         self.data[key] = scaler.transform(self.data[key], axis=0)

#     def __getitem__(self, index: int):
#         """
#         获取指定索引的数据。
#         """
#         ret = [self.data[key][index] for key in self.keys]
#         return ret

#     def __len__(self):
#         """
#         返回数据集长度。
#         """
#         key = self.keys[-1]
#         return self.data[key].shape[0]
# class TPDataset2(Dataset):
#     def __init__(self, data_path, keys=('x',), clean_invalid_values=True):
#         """
#         初始化数据集类。
        
#         参数：
#         - data_path: .npz 数据文件路径。
#         - keys: 数据文件中的键，默认为 'x'。
#         - clean_invalid_values: 是否清理无效值。
#         """
#         self.data_path = data_path
#         self.keys = keys

#         data_npz = np.load(data_path)
#         self.data = {k: data_npz[k] for k in self.keys}

#         # 根据配置决定是否清理无效值
#         if clean_invalid_values:
#             for key in self.keys:
#                 self.data[key] = remove_invalid_values(self.data[key])

#     def fit(self, scaler):
#         key = self.keys[0]
#         self.data[key] = scaler.transform(self.data[key])

#     def __getitem__(self, index: int):
#         ret = [self.data[key][index] for key in self.keys]
#         return ret

#     def __len__(self):
#         key = self.keys[-1]
#         return self.data[key].shape[0]

import numpy as np
from torch.utils.data import Dataset


class TPDataset(Dataset):
    def __init__(self, data_path, keys=('x', 'y')):
        self.data_path = data_path
        self.keys = keys

        data_npz = np.load(data_path)
        self.data = {k: data_npz[k] for k in self.keys}

    def fit(self, scaler):
        key = self.keys[0]
        self.data[key] = scaler.transform(self.data[key])

        key = self.keys[-1]
        self.data[key] = scaler.transform(self.data[key], axis=0)

    def __getitem__(self, index: int):
        ret = [self.data[key][index] for key in self.keys]
        return ret

    def __len__(self):
        key = self.keys[-1]
        return self.data[key].shape[0]
    
class TPDataset2(Dataset):
    def __init__(self, data_path, keys=('x')):
        self.data_path = data_path
        self.keys = keys

        data_npz = np.load(data_path)
        self.data = {k: data_npz[k] for k in self.keys}

    def fit(self, scaler):
        key = self.keys[0]
        self.data[key] = scaler.transform(self.data[key])


    def __getitem__(self, index: int):
        ret = [self.data[key][index] for key in self.keys]
        return ret

    def __len__(self):
        key = self.keys[-1]
        return self.data[key].shape[0]

# import numpy as np
# import torch

# class TPDataset(torch.utils.data.Dataset):
#     def __init__(self, data_path, scaler=None):
#         self.data_path = data_path
#         self.scaler = scaler
#         self.data = self.load_data()

#     def load_data(self):
#         # 加载数据的逻辑
#         # 假设数据存储在 npz 文件中
#         data = np.load(self.data_path)
#         self.data = {
#             'x': data['x'],  # 输入特征
#             'y': data['y']   # 目标值
#         }
#         return self.data

#     def fit(self, scaler):
#         if scaler is not None:  # 直接用传入的 scaler
#             for key in self.data.keys():
#                 self.data[key] = scaler.transform(self.data[key])
#         else:
#             raise ValueError("Scaler is not initialized. Please provide a scaler instance.")


#     def __len__(self):
#         return len(self.data['x'])

#     def __getitem__(self, idx):
#         x = self.data['x'][idx]
#         y = self.data['y'][idx]
#         return torch.tensor(x, dtype=torch.float32), torch.tensor(y, dtype=torch.float32)
import numpy as np
from torch.utils.data import Dataset


class TPDataset(Dataset):
    def __init__(self, data_path, keys=('x', 'y'), target_feature_indices=None):
        self.data_path = data_path
        self.keys = keys
        self.target_feature_indices = tuple(target_feature_indices or (0,))

        data_npz = np.load(data_path)
        self.data = {k: data_npz[k] for k in self.keys}

    def fit(self, scaler):
        key = self.keys[0]
        self.data[key] = scaler.transform(self.data[key])

        key = self.keys[-1]
        target = self.data[key]
        if target.ndim == 3 and target.shape[1] == len(self.target_feature_indices):
            restored_channels = []
            for channel_index, feature_index in enumerate(self.target_feature_indices):
                channel = target[:, channel_index:channel_index + 1, :]
                restored_channels.append(scaler.transform(channel, axis=feature_index))
            self.data[key] = np.concatenate(restored_channels, axis=1)
        elif target.ndim == 3 and target.shape[1] == 1 and len(self.target_feature_indices) == 1:
            self.data[key] = scaler.transform(target, axis=self.target_feature_indices[0])
        else:
            raise ValueError(
                f"Target shape {target.shape} does not match configured target_feature_indices "
                f"{self.target_feature_indices}. Regenerate the dataset with matching targets."
            )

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

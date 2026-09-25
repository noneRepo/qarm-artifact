# import numpy as np
# from abc import ABC, abstractmethod

# class Scaler(ABC):
#     def __init__(self, axis=None):
#         self.axis = axis

#     @abstractmethod
#     def fit(self, data):
#         pass

#     @abstractmethod
#     def transform(self, data):
#         pass

#     @abstractmethod
#     def inverse_transform(self, data):
#         pass

# import numpy as np

# class StandardScaler:
#     def __init__(self, axis=None):
#         self.axis = axis
#         self.mean = None
#         self.std = None

#     def fit(self, data):
#         if not isinstance(data, np.ndarray):
#             data = np.array(data, dtype=np.float32)
        
#         # 计算均值和标准差，并保持正确的形状
#         self.mean = np.mean(data, axis=self.axis, keepdims=True)
#         self.std = np.std(data, axis=self.axis, keepdims=True) + 1e-8  # 避免除零

#         # **调试代码**
#         print("=== Debug: StandardScaler.fit() ===")
#         print("Data shape:", data.shape)
#         print("Mean shape:", self.mean.shape)
#         print("Std shape:", self.std.shape)
#         print("===============================")

#     def transform(self, data):
#         if self.mean is None or self.std is None:
#             raise ValueError("Scaler has not been fit yet")
#         if not isinstance(data, np.ndarray):
#             data = np.array(data, dtype=np.float32)
        
#         # **调试代码**
#         print("=== Debug: StandardScaler.transform() ===")
#         print("Data shape before transform:", data.shape)
#         print("Mean shape:", self.mean.shape)
#         print("Std shape:", self.std.shape)
#         print("===============================")

#         return (data - self.mean) / self.std

#     def inverse_transform(self, data):
#         if self.mean is None or self.std is None:
#             raise ValueError("Scaler has not been fit yet")
#         if not isinstance(data, np.ndarray):
#             data = np.array(data, dtype=np.float32)
#         return data * self.std + self.mean

# class MinMaxScaler(Scaler):
#     def __init__(self, axis=None):
#         super(MinMaxScaler, self).__init__(axis)
#         self.max = None
#         self.min = None

#     def fit(self, data):
#         if type(data) != np.ndarray:
#             data = np.array(data, dtype=np.float32)
#         if self.axis is None:
#             self.max = data.max()
#             self.min = data.min()
#         else:
#             self.max = data.max(axis=self.axis)
#             self.min = data.min(axis=self.axis)

#     def transform(self, data):
#         if self.max is None or self.min is None:
#             raise ValueError("Scaler has not been fit")
#         if type(data) != np.ndarray:
#             data = np.array(data, dtype=np.float32)
#         if self.axis is None:
#             return (data - self.min) / (self.max - self.min)
#         else:
#             return (data - self.min) / (self.max - self.min + 1e-8)  # 添加小常数防止除以零

#     def inverse_transform(self, data):
#         if self.max is None or self.min is None:
#             raise ValueError("Scaler has not been fit")
#         if type(data) != np.ndarray:
#             data = np.ndarray(data, dtype=np.float32)
#         if self.axis is None:
#             return data * (self.max - self.min) + self.min
#         else:
#             return data * (self.max - self.min) + self.min
import abc
import numpy as np


class Scaler:
    def __init__(self, axis=None):
        self.axis = axis

    @abc.abstractmethod
    def fit(self, data):
        pass

    @abc.abstractmethod
    def transform(self, data):
        pass

    @abc.abstractmethod
    def inverse_transform(self, data):
        pass


class StandardScaler(Scaler):
    def __init__(self, axis=None, **kwargs):
        super(StandardScaler, self).__init__(axis)
        self.mean = kwargs.get('mean', None)
        self.std = kwargs.get('std', None)

    def fit(self, data):
        if type(data) != np.ndarray:
            data = np.array(data, dtype=np.float32)

        self.mean = data.mean(axis=self.axis)
        self.std = data.std(axis=self.axis)

    def transform(self, data, axis=None):
        try:
            return (data - self.mean[axis]) / self.std[axis]
        except:
            return (data - self.mean) / self.std

    def inverse_transform(self, data, axis=None):
        try:
            return data * self.std[axis] + self.mean[axis]
        except:
            return data * self.std + self.mean


class MinMaxScaler(Scaler):
    def __init__(self, axis=None, **kwargs):
        super(MinMaxScaler, self).__init__(axis)
        self.max = kwargs.get('max', None)
        self.min = kwargs.get('min', None)

    def fit(self, data):
        if type(data) != np.ndarray:
            data = np.array(data, dtype=np.float32)

        self.max = data.max(axis=self.axis)
        self.min = data.min(axis=self.axis)

    def transform(self, data, axis=None):
        if axis is None:
            return (data - self.min) / (self.max - self.min)
        try:
            return (data - self.min[axis]) / (self.max[axis] - self.min[axis])
        except:
            return (data - self.min) / (self.max - self.min)

    def inverse_transform(self, data, axis=None):
        if axis is None:
            return data * (self.max - self.min) + self.min
        try:
            return data * (self.max[axis] - self.min[axis]) + self.min[axis]
        except:
            return data * (self.max - self.min) + self.min



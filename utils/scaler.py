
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
        self._safe_std = kwargs.get('_safe_std', None)
        self._zero_std_mask = kwargs.get('_zero_std_mask', None)

    def fit(self, data):
        if type(data) != np.ndarray:
            data = np.array(data, dtype=np.float32)

        self.mean = data.mean(axis=self.axis)
        self.std = data.std(axis=self.axis)
        self._zero_std_mask = (self.std == 0)
        self._safe_std = np.where(self._zero_std_mask, 1.0, self.std)

    def transform(self, data, axis=None):
        try:
            safe_std = np.where(self.std[axis] == 0, 1.0, self.std[axis])
            return (data - self.mean[axis]) / safe_std
        except:
            return (data - self.mean) / self._safe_std

    def inverse_transform(self, data, axis=None):
        try:
            safe_std = np.where(self.std[axis] == 0, 1.0, self.std[axis])
            restored = data * safe_std + self.mean[axis]
            if np.any(self.std[axis] == 0):
                restored = np.where(self.std[axis] == 0, self.mean[axis], restored)
            return restored
        except:
            restored = data * self._safe_std + self.mean
            if self._zero_std_mask is not None and np.any(self._zero_std_mask):
                restored = np.where(self._zero_std_mask, self.mean, restored)
            return restored


class MinMaxScaler(Scaler):
    def __init__(self, axis=None, **kwargs):
        super(MinMaxScaler, self).__init__(axis)
        self.max = kwargs.get('max', None)
        self.min = kwargs.get('min', None)
        self._safe_range = kwargs.get('_safe_range', None)
        self._zero_range_mask = kwargs.get('_zero_range_mask', None)

    def fit(self, data):
        if type(data) != np.ndarray:
            data = np.array(data, dtype=np.float32)

        self.max = data.max(axis=self.axis)
        self.min = data.min(axis=self.axis)
        self._zero_range_mask = ((self.max - self.min) == 0)
        self._safe_range = np.where(self._zero_range_mask, 1.0, self.max - self.min)

    def transform(self, data, axis=None):
        try:
            safe_range = np.where((self.max[axis] - self.min[axis]) == 0, 1.0, self.max[axis] - self.min[axis])
            return (data - self.min[axis]) / safe_range
        except:
            return (data - self.min) / self._safe_range

    def inverse_transform(self, data, axis=None):
        try:
            safe_range = np.where((self.max[axis] - self.min[axis]) == 0, 1.0, self.max[axis] - self.min[axis])
            restored = data * safe_range + self.min[axis]
            if np.any((self.max[axis] - self.min[axis]) == 0):
                restored = np.where((self.max[axis] - self.min[axis]) == 0, self.min[axis], restored)
            return restored
        except:
            restored = data * self._safe_range + self.min
            if self._zero_range_mask is not None and np.any(self._zero_range_mask):
                restored = np.where(self._zero_range_mask, self.min, restored)
            return restored

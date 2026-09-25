import os
import numpy as np


def _select_target_features(target, target_feature_indices):
    target = np.asarray(target)
    if target_feature_indices is None:
        target_feature_indices = (0,)

    selected = target[:, :, :, target_feature_indices]
    if selected.ndim == 4 and selected.shape[1] == 1:
        selected = selected[:, 0, :, :]

    if selected.ndim == 3:
        selected = np.transpose(selected, (0, 2, 1))

    return selected

def search_data(sequence_length, num_of_depend, label_start_idx,
                num_for_predict, units, points_per_minute):
    if points_per_minute <= 0:
        raise ValueError("points_per_minute should be greater than 0!")
    if label_start_idx + num_for_predict > sequence_length:
        return None

    x_idx = []
    for i in range(1, num_of_depend + 1):
        start_idx = label_start_idx - points_per_minute * units * i
        end_idx = start_idx + points_per_minute
        if start_idx >= 0:
            x_idx.append((start_idx, end_idx))
        else:
            return None

    if len(x_idx) != num_of_depend:
        return None

    return x_idx[::-1]

def get_sample_indices(data_sequence, num_of_minutes, label_start_idx, num_for_predict, points_per_minute=2):
    if label_start_idx + num_for_predict > data_sequence.shape[0]:
        return None, None

    minute_sample = None
    if num_of_minutes > 0:
        minute_indices = search_data(data_sequence.shape[0], num_of_minutes,
                                   label_start_idx, num_for_predict,
                                   1, points_per_minute)
        if not minute_indices:
            return None, None
        minute_sample = np.concatenate([data_sequence[i: j] for i, j in minute_indices], axis=0)

    target = data_sequence[label_start_idx: label_start_idx + num_for_predict]
    return minute_sample, target

def read_and_generate_dataset(graph_signal_matrix_filename,
                              num_of_minutes, num_for_predict,
                              points_per_minute=2, save=False,
                              target_feature_indices=(0,)):
    data_seq = np.load(graph_signal_matrix_filename)['x']
    print(f"Loaded data_seq with shape: {data_seq.shape}")

    all_samples = []
    for idx in range(data_seq.shape[0]):
        sample = get_sample_indices(data_seq, num_of_minutes, idx, num_for_predict, points_per_minute)
        if sample[0] is None or sample[1] is None:
            continue

        minute_sample, target = sample
        sample = []

        if num_of_minutes > 0:
            minute_sample = np.expand_dims(minute_sample, axis=0)
            sample.append(minute_sample)

        target = np.expand_dims(target, axis=0)
        target = _select_target_features(target, target_feature_indices)
        sample.append(target)

        all_samples.append(sample)

    if not all_samples:
        raise ValueError("No valid samples found in read_and_generate_dataset.")

    training_set = [np.concatenate(i, axis=0) for i in zip(*all_samples)]
    train_x = training_set[0]
    train_target = training_set[1]

    all_data = {
        'train': {
            'x': train_x,
            'target': train_target,
        },
    }
    print(f"train x: {all_data['train']['x'].shape}")
    print(f"train target: {all_data['train']['target'].shape}")

    if save:
        file = os.path.basename(graph_signal_matrix_filename).split('.')[0]
        dirpath = os.path.dirname(graph_signal_matrix_filename)
        filename = os.path.join(dirpath, file + '_r' + str(num_of_minutes))
        print(f"Saving to {filename}")
        np.savez_compressed(filename, x=all_data['train']['x'], y=all_data['train']['target'])

    return all_data

def predict_read_and_generate_dataset(graph_signal_matrix_filename,
                                      num_of_minutes, num_for_predict,
                                      points_per_minute=2, save=False,
                                      target_feature_indices=(0,)):
    # 加载数据
    data_seq = np.load(graph_signal_matrix_filename)['x']
    print(f"Loaded data_seq with shape: {data_seq.shape}")

    # 验证数据长度是否足够
    required_length = num_of_minutes * points_per_minute + num_for_predict
    if data_seq.shape[0] < required_length:
        raise ValueError(f"Insufficient data length: {data_seq.shape[0]}. "
                         f"Requires at least {required_length} time steps.")

    all_samples = []
    for idx in range(data_seq.shape[0]):
        # 调用函数获取样本
        minute_sample = predict_get_sample_indices(data_seq, num_of_minutes, idx, num_for_predict, points_per_minute)
        if minute_sample is None:
            print(f"Skipping index {idx}: no valid minute_sample found.")
            continue

        sample = []
        if num_of_minutes > 0:
            minute_sample = np.expand_dims(minute_sample, axis=0)
            sample.append(minute_sample)

        all_samples.append(sample)

    if not all_samples:
        # 提供更详细的错误信息
        raise ValueError(f"No valid samples found in predict_read_and_generate_dataset. "
                         f"Data shape: {data_seq.shape}, num_of_minutes: {num_of_minutes}, "
                         f"num_for_predict: {num_for_predict}, points_per_minute: {points_per_minute}")

    # 处理有效样本
    training_set = [np.concatenate(i, axis=0) for i in zip(*all_samples)]
    train_x = training_set[0]

    all_data = {
        'train': {
            'x': train_x,
        },
    }
    print(f"train x: {all_data['train']['x'].shape}")

    if save:
        file = os.path.basename(graph_signal_matrix_filename).split('.')[0]
        dirpath = os.path.dirname(graph_signal_matrix_filename)
        filename = os.path.join(dirpath, file + '_r' + str(num_of_minutes))
        print(f"Saving to {filename}")
        np.savez_compressed(filename, x=all_data['train']['x'])

    return all_data


def predict_get_sample_indices(data_sequence, num_of_minutes, label_start_idx, num_for_predict, points_per_minute=2):
    if label_start_idx >= data_sequence.shape[0]:
        return None

    minute_sample = None
    if num_of_minutes > 0:
        minute_indices = predict_search_data(data_sequence.shape[0], num_of_minutes,
                                           label_start_idx, num_for_predict,
                                           1, points_per_minute)
        if not minute_indices:
            return None

        minute_sample = np.concatenate([data_sequence[i: j] for i, j in minute_indices], axis=0)

    return minute_sample

def predict_search_data(sequence_length, num_of_depend, label_start_idx,
                        num_for_predict, units, points_per_minute):
    if points_per_minute <= 0:
        raise ValueError("points_per_minute should be greater than 0!")
    if label_start_idx >= sequence_length:
        return None

    x_idx = []
    for i in range(1, num_of_depend + 1):
        start_idx = label_start_idx - points_per_minute * units * i
        end_idx = start_idx + points_per_minute
        if start_idx >= 0:
            x_idx.append((start_idx, end_idx))
        else:
            return None

    if len(x_idx) != num_of_depend:
        return None

    return x_idx[::-1]
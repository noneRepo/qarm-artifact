import os
import numpy as np

def search_data(sequence_length, num_of_depend, label_start_idx,
                num_for_predict, units, points_per_hour):
    if points_per_hour <= 0:
        raise ValueError("points_per_hour should be greater than 0!")
    if label_start_idx + num_for_predict > sequence_length:
        return None

    x_idx = []
    for i in range(1, num_of_depend + 1):
        start_idx = label_start_idx - points_per_hour * units * i
        end_idx = start_idx + points_per_hour
        if start_idx >= 0:
            x_idx.append((start_idx, end_idx))
        else:
            return None

    if len(x_idx) != num_of_depend:
        return None

    return x_idx[::-1]

def get_sample_indices(data_sequence, num_of_hours, label_start_idx, num_for_predict, points_per_hour=12):
    if label_start_idx + num_for_predict > data_sequence.shape[0]:
        return None, None

    hour_sample = None
    if num_of_hours > 0:
        hour_indices = search_data(data_sequence.shape[0], num_of_hours,
                                   label_start_idx, num_for_predict,
                                   1, points_per_hour)
        if not hour_indices:
            return None, None
        hour_sample = np.concatenate([data_sequence[i: j] for i, j in hour_indices], axis=0)

    target = data_sequence[label_start_idx: label_start_idx + num_for_predict]
    return hour_sample, target

def read_and_generate_dataset(graph_signal_matrix_filename,
                              num_of_hours, num_for_predict,
                              points_per_hour=12, save=False):
    data_seq = np.load(graph_signal_matrix_filename)['x']
    print(f"Loaded data_seq with shape: {data_seq.shape}")

    all_samples = []
    for idx in range(data_seq.shape[0]):
        sample = get_sample_indices(data_seq, num_of_hours, idx, num_for_predict, points_per_hour)
        if sample[0] is None or sample[1] is None:
            continue

        hour_sample, target = sample
        sample = []

        if num_of_hours > 0:
            hour_sample = np.expand_dims(hour_sample, axis=0)
            sample.append(hour_sample)

        target = np.expand_dims(target, axis=0)[:, :, :, 0]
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
        filename = os.path.join(dirpath, file + '_r' + str(num_of_hours))
        print(f"Saving to {filename}")
        np.savez_compressed(filename, x=all_data['train']['x'], y=all_data['train']['target'])

    return all_data

def predict_read_and_generate_dataset(graph_signal_matrix_filename,
                                      num_of_hours, num_for_predict,
                                      points_per_hour=12, save=False):
    # 加载数据
    data_seq = np.load(graph_signal_matrix_filename)['x']
    print(f"Loaded data_seq with shape: {data_seq.shape}")

    # 验证数据长度是否足够
    required_length = num_of_hours * points_per_hour + num_for_predict
    if data_seq.shape[0] < required_length:
        raise ValueError(f"Insufficient data length: {data_seq.shape[0]}. "
                         f"Requires at least {required_length} time steps.")

    all_samples = []
    for idx in range(data_seq.shape[0]):
        # 调用函数获取样本
        hour_sample = predict_get_sample_indices(data_seq, num_of_hours, idx, num_for_predict, points_per_hour)
        if hour_sample is None:
            print(f"Skipping index {idx}: no valid hour_sample found.")
            continue

        sample = []
        if num_of_hours > 0:
            hour_sample = np.expand_dims(hour_sample, axis=0)
            sample.append(hour_sample)

        all_samples.append(sample)

    if not all_samples:
        # 提供更详细的错误信息
        raise ValueError(f"No valid samples found in predict_read_and_generate_dataset. "
                         f"Data shape: {data_seq.shape}, num_of_hours: {num_of_hours}, "
                         f"num_for_predict: {num_for_predict}, points_per_hour: {points_per_hour}")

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
        filename = os.path.join(dirpath, file + '_r' + str(num_of_hours))
        print(f"Saving to {filename}")
        np.savez_compressed(filename, x=all_data['train']['x'])

    return all_data


def predict_get_sample_indices(data_sequence, num_of_hours, label_start_idx, num_for_predict, points_per_hour=12):
    if label_start_idx >= data_sequence.shape[0]:
        return None

    hour_sample = None
    if num_of_hours > 0:
        hour_indices = predict_search_data(data_sequence.shape[0], num_of_hours,
                                           label_start_idx, num_for_predict,
                                           1, points_per_hour)
        if not hour_indices:
            return None

        hour_sample = np.concatenate([data_sequence[i: j] for i, j in hour_indices], axis=0)

    return hour_sample

def predict_search_data(sequence_length, num_of_depend, label_start_idx,
                        num_for_predict, units, points_per_hour):
    if points_per_hour <= 0:
        raise ValueError("points_per_hour should be greater than 0!")
    if label_start_idx >= sequence_length:
        return None

    x_idx = []
    for i in range(1, num_of_depend + 1):
        start_idx = label_start_idx - points_per_hour * units * i
        end_idx = start_idx + points_per_hour
        if start_idx >= 0:
            x_idx.append((start_idx, end_idx))
        else:
            return None

    if len(x_idx) != num_of_depend:
        return None

    return x_idx[::-1]
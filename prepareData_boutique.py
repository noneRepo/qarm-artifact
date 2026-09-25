import os
import numpy as np
import argparse
import configparser

def search_data(sequence_length, num_of_depend, label_start_idx, num_for_predict, units, points_per_hour):
    if points_per_hour < 0:
        raise ValueError("points_per_hour should be greater than 0!")

    if label_start_idx + num_for_predict > sequence_length:
        return None

    num_of_depend = int(num_of_depend * units)  # 转换为数据点数
    x_idx = []
    for i in range(1, num_of_depend + 1):
        start_idx = max(0, label_start_idx - i * points_per_hour * units)
        end_idx = min(sequence_length, start_idx + points_per_hour)
        x_idx.append((start_idx, end_idx))

    if len(x_idx) != num_of_depend:
        return None

    return x_idx[::-1]

def get_sample_indices(data_sequence, num_of_hours, label_start_idx, num_for_predict, points_per_hour=60):
    print(f"Label start index: {label_start_idx}, Num for predict: {num_for_predict}, Points per hour: {points_per_hour}")

    if label_start_idx + num_for_predict > data_sequence.shape[0]:
        print("Label start index plus num for predict exceeds data sequence length.")
        return None, None

    num_of_depend = int(num_of_hours * points_per_hour)
    hour_indices = search_data(data_sequence.shape[0], num_of_depend, label_start_idx, num_for_predict, 1, points_per_hour)

    # 添加调试输出，检查 hour_indices
    print(f"Computed hour indices: {hour_indices}")

    if not hour_indices:
        print("No valid hour indices found.")
        return None, None

    hour_sample = np.concatenate([data_sequence[i: j] for i, j in hour_indices], axis=0)
    target = data_sequence[label_start_idx: label_start_idx + num_for_predict]

    # 添加调试输出，检查 hour_sample 和 target 的形状
    print(f"Hour sample shape: {hour_sample.shape}, Target shape: {target.shape}")

    return hour_sample, target


def read_and_generate_dataset(graph_signal_matrix_filename, num_of_hours, num_for_predict, points_per_hour, save=False):
    data_seq = np.load(graph_signal_matrix_filename)['arr_0']  # (sequence_length, num_of_vertices, num_of_features)
    
    # 添加调试输出，检查加载的数据形状
    print('Loaded data shape:', data_seq.shape)

    num_of_samples = max(0, data_seq.shape[0] - num_for_predict)
    all_samples = []
    for idx in range(num_of_samples):
        sample = get_sample_indices(data_seq, num_of_hours, idx, num_for_predict, points_per_hour)
        if not sample or all(s is None for s in sample):
            continue

        hour_sample, target = sample

        if hour_sample is not None:
            hour_sample = np.expand_dims(hour_sample, axis=0)
            all_samples.append(hour_sample)

        if target is not None:
            target = np.expand_dims(target, axis=0)  # (1, num_of_vertices, num_of_features)
            all_samples.append(target)

    if not all_samples:
        print("No samples to train on.")
        return None

    training_set = [np.concatenate(i, axis=0) for i in zip(*all_samples)]
    train_x = training_set[0] if training_set else None
    train_target = training_set[1] if len(training_set) > 1 else None

    if train_x is None or train_target is None:
        print("Training data or target is missing.")
        return None

    all_data = {
        'train': {
            'x': train_x,
            'target': train_target,
        },
    }
    print('train x:', all_data['train']['x'].shape if train_x is not None else "None")
    print('train target:', all_data['train']['target'].shape if train_target is not None else "None")
    print()

    if save:
        file = os.path.basename(graph_signal_matrix_filename).split('.')[0]
        dirpath = os.path.dirname(graph_signal_matrix_filename)
        filename = os.path.join(dirpath, file + '_r' + str(int(num_of_hours * 24)) + '.npz')
        print('save file:', filename)
        if train_x is not None and train_target is not None:
            np.savez_compressed(filename, x=all_data['train']['x'], y=all_data['train']['target'])

    return all_data


def predict_read_and_generate_dataset(graph_signal_matrix_filename, num_of_hours, num_for_predict, points_per_hour=60, save=False):
    data_seq = np.load(graph_signal_matrix_filename)['arr_0']  # (sequence_length, num_of_vertices, num_of_features)

    all_samples = []
    for idx in range(data_seq.shape[0]):
        sample = predict_get_sample_indices(data_seq, num_of_hours, idx, num_for_predict, points_per_hour)
        if sample is None:
            continue

        hour_sample = sample

        if num_of_hours > 0:
            hour_sample = np.expand_dims(hour_sample, axis=0)
            all_samples.append(hour_sample)

    print(f"Total valid samples: {len(all_samples)}")

    training_set = [np.concatenate(i, axis=0) for i in zip(*all_samples)] if all_samples else []
    train_x = training_set[0] if training_set else None

    all_data = {
        'train': {
            'x': train_x,
        },
    }
    print('train x:', all_data['train']['x'].shape if train_x is not None else "None")
    print()

    if save:
        file = os.path.basename(graph_signal_matrix_filename).split('.')[0]
        dirpath = os.path.dirname(graph_signal_matrix_filename)
        filename = os.path.join(dirpath, file + '_r' + str(num_of_hours) + '.npz')
        print('save file:', filename)
        if train_x is not None:
            np.savez_compressed(filename, x=all_data['train']['x'])

    return all_data

def predict_get_sample_indices(data_sequence, num_of_hours, label_start_idx, num_for_predict, points_per_hour=60):
    if label_start_idx > data_sequence.shape[0]:
        return None

    num_of_depend = int(num_of_hours * points_per_hour)
    hour_indices = predict_search_data(data_sequence.shape[0], num_of_depend, label_start_idx, num_for_predict, 1, points_per_hour)
    if not hour_indices:
        return None

    hour_sample = np.concatenate([data_sequence[i: j] for i, j in hour_indices], axis=0)

    return hour_sample


def predict_search_data(sequence_length, num_of_depend, label_start_idx, num_for_predict, units, points_per_hour):
    if points_per_hour < 0:
        raise ValueError("points_per_hour should be greater than 0!")

    if label_start_idx > sequence_length:
        return None

    x_idx = []
    for i in range(1, num_of_depend + 1):
        start_idx = max(0, label_start_idx - i * points_per_hour * units)
        end_idx = min(sequence_length, start_idx + points_per_hour)
        x_idx.append((start_idx, end_idx))

    if len(x_idx) != num_of_depend:
        return None

    return x_idx[::-1]



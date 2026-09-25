import os
import shutil
import numpy as np
import torch
import yaml

from metrics_fetch_boutique import save_all_fetch_data
from prepareData_minute import read_and_generate_dataset


services = [
    "adservice", "cartservice", "checkoutservice", "currencyservice",
    "emailservice", "frontend", "paymentservice", "productcatalogservice",
    "recommendationservice", "shippingservice",
]
metrics = ['req', 'cpu', 'res', 'pod', 'mem']

with open('./config/data_split.yaml', 'r', encoding='utf-8') as f:
    split_config = yaml.safe_load(f)

# 你这次的全量采集区间
time_ranges = [tuple(item) for item in split_config['auto_ranges']]

history_minutes = split_config['history_minutes']
points_per_minute = split_config['points_per_minute']
history_points = history_minutes * points_per_minute
target_feature_indices = tuple(split_config['target_feature_indices'])

# 7:1.5:1.5 的时间切分，适合周期性负载的初版训练/验证/测试
train_ratio = split_config['auto_split']['train_ratio']
valid_ratio = split_config['auto_split']['valid_ratio']
test_ratio = split_config['auto_split']['test_ratio']


def load_and_stack(root_dir, services, metrics, file_prefix='1_'):
    data_by_metric = {}
    for metric in metrics:
        metric_values = []
        for service in services:
            file_path = os.path.join(root_dir, f"{file_prefix}{service}_{metric}.log")
            values = np.genfromtxt(file_path, dtype=np.double)
            metric_values.append(np.asarray(values).reshape(-1, 1))
        min_len = min(arr.shape[0] for arr in metric_values)
        if any(arr.shape[0] != min_len for arr in metric_values):
            print(f"Warning: truncating {metric} series to {min_len} points to align service lengths")
        aligned_values = [arr[:min_len] for arr in metric_values]
        data_by_metric[metric] = np.concatenate(aligned_values, axis=1)

    global_min_len = min(data_by_metric[metric].shape[0] for metric in metrics)
    if any(data_by_metric[metric].shape[0] != global_min_len for metric in metrics):
        print(f"Warning: truncating all metrics to {global_min_len} points to align metric lengths")
        for metric in metrics:
            data_by_metric[metric] = data_by_metric[metric][:global_min_len]

    time_len = data_by_metric[metrics[0]].shape[0]
    time_series = []
    for i in range(time_len):
        metric_tensors = [torch.tensor(data_by_metric[metric][i], dtype=torch.float32).unsqueeze(1) for metric in metrics]
        time_series.append(torch.cat(metric_tensors, dim=1))

    return torch.stack(time_series, dim=0).numpy()


def split_with_overlap(series, train_ratio, valid_ratio, history_points):
    total_len = series.shape[0]
    train_end = int(total_len * train_ratio)
    valid_end = int(total_len * (train_ratio + valid_ratio))

    train_raw = series[:train_end]
    valid_raw = series[max(0, train_end - history_points):valid_end]
    test_raw = series[max(0, valid_end - history_points):]
    return train_raw, valid_raw, test_raw


def save_raw_npz(path, x):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    np.savez(path, x=x)
    print(f"Saved raw npz: {path} shape={x.shape}")


def main():
    raw_root = './data/boutique/'
    fetch_root = './data/boutique/auto_raw/'

    if os.path.exists(fetch_root):
        shutil.rmtree(fetch_root)
    os.makedirs(fetch_root, exist_ok=True)

    save_all_fetch_data(
        time_ranges,
        root_dir=fetch_root,
        interval=split_config['interval'],
        services=services,
        metrics=metrics,
    )

    x = load_and_stack(fetch_root, services, metrics)
    print(f"Loaded full series shape: {x.shape}")

    train_raw, valid_raw, test_raw = split_with_overlap(x, train_ratio, valid_ratio, history_points)
    print(f"Split raw shapes: train={train_raw.shape}, valid={valid_raw.shape}, test={test_raw.shape}")

    save_raw_npz(os.path.join(raw_root, 'train.npz'), train_raw)
    save_raw_npz(os.path.join(raw_root, 'valid.npz'), valid_raw)
    save_raw_npz(os.path.join(raw_root, 'test.npz'), test_raw)

    read_and_generate_dataset(
        graph_signal_matrix_filename=os.path.join(raw_root, 'train.npz'),
        num_of_minutes=history_minutes,
        num_for_predict=1,
        points_per_minute=points_per_minute,
        save=True,
        target_feature_indices=target_feature_indices,
    )
    read_and_generate_dataset(
        graph_signal_matrix_filename=os.path.join(raw_root, 'valid.npz'),
        num_of_minutes=history_minutes,
        num_for_predict=1,
        points_per_minute=points_per_minute,
        save=True,
        target_feature_indices=target_feature_indices,
    )
    read_and_generate_dataset(
        graph_signal_matrix_filename=os.path.join(raw_root, 'test.npz'),
        num_of_minutes=history_minutes,
        num_for_predict=1,
        points_per_minute=points_per_minute,
        save=True,
        target_feature_indices=target_feature_indices,
    )


if __name__ == '__main__':
    main()
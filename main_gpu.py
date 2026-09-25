import os
import sys
import yaml
import torch
import argparse
import numpy as np
from shutil import copyfile
import trainer
from utils import scaler
from models import AdapGL
from dataset import TPDataset
from torch.utils.data import DataLoader
import matplotlib.pyplot as plt
torch.backends.cudnn.benchmark = True
torch.backends.cudnn.deterministic = False
torch.backends.cuda.matmul.allow_tf32 = True

def load_config(data_path):
    with open(data_path, 'r', encoding='utf-8') as f:
        config = yaml.safe_load(f)
    return config

def main(args):
    model_config = load_config(args.model_config_path)
    train_config = load_config(args.train_config_path)
    torch.manual_seed(train_config['seed'])

    # ----------------------- Load data ------------------------
    Scaler = getattr(sys.modules['utils.scaler'], train_config['scaler'])
    data_scaler = Scaler(axis=(0, 1, 2))

    data_config = model_config['dataset']
    target_features = data_config.get('target_feature_indices', [0])
    # 指定使用 GPU 0
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    data_names = ('train_r76.npz', 'test_r76.npz', 'valid_r76.npz')
    data_loaders = []
    for data_name in data_names:
        dataset = TPDataset(
            os.path.join(data_config['train_data_dir'], data_name),
            target_feature_indices=target_features,
        )
        if data_name == 'train_r76.npz':
            data_scaler.fit(dataset.data['x'])
        dataset.fit(data_scaler)
        data_loader = DataLoader(
            dataset,
            batch_size=data_config['batch_size'],
            num_workers=data_config.get('num_workers', 0),
            pin_memory=data_config.get('pin_memory', False)
)
        data_loaders.append(data_loader)

    # --------------------- Trainer setting --------------------
    net_name = args.model_name
    net_config = model_config[net_name]
    net_config.update(data_config)
    net_config['output_size'] = args.output_size if args.output_size else len(target_features)

    Model = getattr(AdapGL, net_name, None)
    if Model is None:
        raise ValueError('Model {} is not right!'.format(net_name))

    # 将模型放置到指定的设备
    net_pred = Model(**net_config).to(device)
    net_graph = AdapGL.GraphLearn(net_config['num_nodes'], net_config['init_feature_num']).to(device)

    optimizer_pred = torch.optim.Adam(
        net_pred.parameters(),
        lr=train_config['learning_rate'],
        weight_decay=train_config['weight_decay']
    )
    optimizer_graph = torch.optim.Adam(net_graph.parameters(), lr=train_config['learning_rate'])

    sc = train_config.get('lr_scheduler', None)
    if sc is None:
        scheduler_pred, scheduler_graph = None, None
    else:
        Scheduler = getattr(sys.modules['torch.optim.lr_scheduler'], sc.pop('name'))
        scheduler_pred = Scheduler(optimizer_pred, **sc)
        scheduler_graph = None

    # --------------------------- Train -------------------------
    net_trainer = trainer.AdapGLTrainer(
        net_config['adj_mx_path'], net_pred, net_graph, optimizer_pred, optimizer_graph,
        scheduler_pred, scheduler_graph, args.num_epoch, args.num_iter,
        args.max_graph_num, data_scaler, args.model_save_path,
        train_config.get('early_stop_patience', 4)
    )
    net_trainer.target_feature_indices = target_features

    net_trainer.train(data_loaders[0], data_loaders[1])
    y_pred, y_true = net_trainer.test(data_loaders[-1])
    model_save_dir = os.path.dirname(args.model_save_path)
    result_base_name = os.path.splitext(os.path.basename(args.model_save_path))[0]
    plot_path = os.path.join(model_save_dir, f'{result_base_name}_compare_frontend.png')
    save_eval_artifacts(
        y_true=y_true,
        y_pred=y_pred,
        data_scaler=data_scaler,
        target_feature_indices=target_features,
        save_dir=model_save_dir,
        result_base_name=result_base_name,
    )
    plot_results(
        y_true,
        y_pred,
        target_feature_indices=target_features,
        save_path=plot_path,
    )
    copyfile(plot_path, 'compare_frontend.png')
    print(f'Copied latest plot to compare_frontend.png')


def _target_display_config(target_name, true_series, pred_series):
    target_name = str(target_name).lower()
    true_series = np.asarray(true_series, dtype=np.float32)
    pred_series = np.asarray(pred_series, dtype=np.float32)
    series_max = float(np.nanmax([true_series.max(initial=0.0), pred_series.max(initial=0.0)]))

    if 'cpu' in target_name:
        # 训练时 CPU 常是 0~1 的利用率，这里统一转成百分比展示
        display_scale = 100.0 if series_max <= 1.5 else 1.0
        ylabel = 'CPU Utilization (%)'
        ylim = (0.0, 100.0 if display_scale == 100.0 else max(1.0, series_max * 1.1))
    elif 'pod' in target_name:
        display_scale = 1.0
        ylabel = 'Replicas'
        ylim = (0.0, max(1.0, series_max * 1.1))
    else:
        display_scale = 1.0
        ylabel = 'Value'
        ylim = (0.0, max(1.0, series_max * 1.1))

    return display_scale, ylabel, ylim


def plot_results(y_true, y_pred, node_index=5, dpi=300, save_path='compare_frontend.png', target_feature_indices=None):
    if y_true.ndim == 3 and y_true.shape[1] > 1:
        target_name_map = {3: 'pod', 1: 'cpu_utilization'}
        if target_feature_indices is None:
            target_names = [f'target_{idx}' for idx in range(y_true.shape[1])]
        else:
            target_names = [target_name_map.get(feature_idx, f'target_{feature_idx}')
                            for feature_idx in target_feature_indices[:y_true.shape[1]]]
        fig, axes = plt.subplots(y_true.shape[1], 1, figsize=(20, 10), sharex=True)
        if y_true.shape[1] == 1:
            axes = [axes]
        for idx, ax in enumerate(axes):
            true_series = y_true[:, idx, node_index].flatten()
            pred_series = y_pred[:, idx, node_index].flatten()
            display_scale, ylabel, ylim = _target_display_config(target_names[idx], true_series, pred_series)
            true_display = np.maximum(true_series * display_scale, 0.0)
            pred_display = np.maximum(pred_series * display_scale, 0.0)
            ax.plot(true_display, label='True', linestyle='-', color='b')
            ax.plot(pred_display, label='Predicted', linestyle='--', color='r')
            ax.set_title(f'True vs Predicted - {target_names[idx]}')
            ax.set_ylabel(ylabel)
            ax.set_ylim(*ylim)
            ax.grid(True)
            ax.legend(loc='upper right')
        axes[-1].set_xlabel('Time Step')
    else:
        y_true = y_true[:, :, node_index].flatten()
        y_pred = y_pred[:, :, node_index].flatten()
        plt.figure(figsize=(20, 10))
        plt.plot(y_true, label='True', linestyle='-', color='b')
        plt.plot(y_pred, label='Predicted', linestyle='--', color='r')
        plt.title('True vs Predicted')
        plt.xlabel('Time Step')
        plt.ylabel('Value')
        plt.legend(loc='upper right')
        plt.grid(True)
        plt.savefig(save_path, dpi=dpi)
        plt.close()
        return

    plt.tight_layout()
    plt.savefig(save_path, dpi=dpi)
    plt.close()


def _serialize_scaler(data_scaler):
    scaler_type = type(data_scaler).__name__
    payload = {'scaler_type': scaler_type}
    if hasattr(data_scaler, 'axis'):
        payload['axis'] = np.asarray(data_scaler.axis if data_scaler.axis is not None else [], dtype=np.int64)
    if hasattr(data_scaler, 'mean') and getattr(data_scaler, 'mean', None) is not None:
        payload['mean'] = np.asarray(data_scaler.mean)
    if hasattr(data_scaler, 'std') and getattr(data_scaler, 'std', None) is not None:
        payload['std'] = np.asarray(data_scaler.std)
    if hasattr(data_scaler, 'min') and getattr(data_scaler, 'min', None) is not None:
        payload['min'] = np.asarray(data_scaler.min)
    if hasattr(data_scaler, 'max') and getattr(data_scaler, 'max', None) is not None:
        payload['max'] = np.asarray(data_scaler.max)
    return payload


def save_eval_artifacts(y_true, y_pred, data_scaler, target_feature_indices, save_dir, result_base_name):
    os.makedirs(save_dir, exist_ok=True)
    artifact_path = os.path.join(save_dir, f'{result_base_name}_eval_results.npz')
    scaler_path = os.path.join(save_dir, f'{result_base_name}_scaler.npz')
    np.savez_compressed(
        artifact_path,
        y_true=np.asarray(y_true),
        y_pred=np.asarray(y_pred),
        target_feature_indices=np.asarray(target_feature_indices, dtype=np.int64),
    )
    np.savez_compressed(scaler_path, **_serialize_scaler(data_scaler))
    print(f'Saved eval artifacts to {artifact_path}')
    print(f'Saved scaler snapshot to {scaler_path}')

if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--model_config_path', type=str, default='config/train_dataset_speed_gpu.yaml',
                        help='Config path of models')
    parser.add_argument('--train_config_path', type=str, default='config/train_config.yaml',
                        help='Config path of Trainer')
    parser.add_argument('--model_name', type=str, default='AdapGLA', help='Model name to train')
    parser.add_argument('--num_epoch', type=int, default=50, help='Training times per epoch')
    parser.add_argument('--num_iter', type=int, default=20, help='Maximum value for iteration')
    parser.add_argument('--model_save_path', type=str, default='model_states/AdapGLA_boutique/AdapGLA_boutique.pkl',
                        help='Model save path')                 
    parser.add_argument('--max_graph_num', type=int, default=1, help='Volume of adjacency matrix set')
    parser.add_argument('--output_size', type=int, default=2, help='Number of target variables to predict')
    args = parser.parse_args()

    main(args)



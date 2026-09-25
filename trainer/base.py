import os
import sys
import torch
import numpy as np
from shutil import copyfile
from utils.train_tool import EarlyStop, time_decorator
from utils.metrics import get_mae, get_mape, get_rmse


class Trainer:
    @staticmethod
    def get_eval_result(y_pred, y_true, metrics=('mae', 'rmse', 'mape')):
        module = sys.modules[__name__]
        eval_results = []
        for metric_name in metrics:
            try:
                eval_func = getattr(module, 'get_{}'.format(metric_name))
                eval_results.append(eval_func(y_pred, y_true))
            except AttributeError:
                print(f"Warning: Evaluation function 'get_{metric_name}' not found.")
        return eval_results

    def train(self, *args, **kwargs):
        raise NotImplementedError

    def train_one_epoch(self, *args, **kwargs):
        raise NotImplementedError

    def evaluate(self, *args, **kwargs):
        raise NotImplementedError

    def model_loss_func(self, y_pred, y_true, *args):
        # 计算损失，例如使用 MSE 作为损失函数
        loss = torch.nn.MSELoss()(y_pred, y_true)  # 确保返回的是 Tensor 类型
        return loss


class TFTrainer(Trainer):
    def __init__(self, model, optimizer, lr_scheduler, max_epoch_num, scaler, model_save_path, early_stop_patience=4):
        self.model = model
        self.optimizer = optimizer
        self.lr_scheduler = lr_scheduler
        self.max_epoch_num = max_epoch_num
        self.scaler = scaler
        self.model_save_path = model_save_path
        self.model_save_dir = os.path.dirname(model_save_path)
        self.early_stop = EarlyStop(early_stop_patience, min_is_best=True)
        self.device = next(self.model.parameters()).device

        if not os.path.exists(self.model_save_dir):
            os.mkdir(self.model_save_dir)

    def _inverse_transform_targets(self, values):
        # try to get target_feature_indices from self, otherwise fall back to outer_obj if present
        target_feature_indices = getattr(self, 'target_feature_indices', None)
        if target_feature_indices is None:
            outer = getattr(self, 'outer_obj', None)
            if outer is not None:
                target_feature_indices = getattr(outer, 'target_feature_indices', None)
        values = np.asarray(values)

        if not target_feature_indices or values.ndim != 3 or values.shape[1] != len(target_feature_indices):
            # fallback to elementwise inverse transform along feature axis
            return self.scaler.inverse_transform(values, axis=0)

        restored_channels = []
        for channel_index, feature_index in enumerate(target_feature_indices):
            channel_values = values[:, channel_index:channel_index + 1, :]
            restored_channels.append(self.scaler.inverse_transform(channel_values, axis=feature_index))

        return np.concatenate(restored_channels, axis=1)

    @time_decorator
    def train(self, train_data_loader, eval_data_loader, metrics=('mae', 'rmse', 'mape')):
        tmp_state_save_path = os.path.join(self.model_save_dir, 'temp.pkl')
        min_loss = float('inf')  # 修改为普通 Python 浮点数

        for epoch in range(1, self.max_epoch_num + 1):
            # train one epoch
            self.train_one_epoch(train_data_loader)

            # evaluate
            print('Epoch {}'.format(epoch), end='  ')
            eval_loss, _, _ = self.evaluate(eval_data_loader, metrics)

            # Criteria for early stopping
            if self.early_stop.reach_stop_criteria(eval_loss):
                break

            # save model state when meeting minimum loss
            if eval_loss < min_loss:
                torch.save(self.model.state_dict(), tmp_state_save_path)
                min_loss = eval_loss

            # learning rate decay
            if self.lr_scheduler is not None:
                self.lr_scheduler.step()

        self.early_stop.reset()
        copyfile(tmp_state_save_path, self.model_save_path)
        os.remove(tmp_state_save_path)

    def train_one_epoch(self, train_data_loader):
        self.model.train()
        batches_seen = len(train_data_loader)  # 直接获取批次数量

        for x, y in train_data_loader:
            x = x.type(torch.float32).to(self.device)
            y = y.type(torch.float32).to(self.device)

            self.optimizer.zero_grad()
            y_pred = self.model(x, batches_seen=batches_seen)  # 将 batches_seen 传递给模型
            loss = self.model_loss_func(y_pred, y)  # 计算损失
            loss.backward()  # 反向传播
            self.optimizer.step()  # 更新模型参数

            # 打印日志
            print(f'Loss: {loss.item()}')

    @torch.no_grad()
    def evaluate(self, data_loader, metrics, **kwargs):
        self.model.eval()

        y_true, y_pred, loss, data_num = [], [], 0, 0
        for x, y in data_loader:
            x = x.type(torch.float32).to(self.device)
            y = y.type(torch.float32).to(self.device)
            pred = self.model(x, **kwargs).detach()
            loss += self.model_loss_func(pred, y).item()
            data_num += len(x)  # 修改此处
            y_true.append(y)
            y_pred.append(pred)

        y_true = self._inverse_transform_targets(torch.cat(y_true, dim=0).cpu().numpy())
        y_pred = self._inverse_transform_targets(torch.cat(y_pred, dim=0).cpu().numpy())

        eval_results = self.get_eval_result(y_pred, y_true, metrics)
        for metric_name, eval_ret in zip(metrics, eval_results):
            print('{}:  {:.4f}'.format(metric_name.upper(), eval_ret), end='  ')
        print()

        return loss / data_num, y_true, y_pred

    def print_test_result(self, y_pred, y_true, metrics):
        for i in range(y_true.shape[1]):
            metric_results = self.get_eval_result(y_pred[:, i], y_true[:, i], metrics)
            print('Horizon {}'.format(i + 1), end='  ')
            for j in range(len(metrics)):
                print('{}:  {:.4f}'.format(metrics[j], metric_results[j]), end='  ')
            print()

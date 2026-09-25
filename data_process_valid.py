import torch
import numpy as np
import datetime
from metrics_fetch_boutique import save_all_fetch_data
from prepareData_minute import read_and_generate_dataset

# 收集数据

services = ["adservice", "cartservice", "checkoutservice","currencyservice", "emailservice","frontend","paymentservice","productcatalogservice","recommendationservice","shippingservice"]
metrics = ['req','cpu','res','pod','mem']
times_valid = [
    ('2026-05-21 06:14:46', '2026-05-21  08:47:28')
]
save_all_fetch_data(times_valid, root_dir='./data/boutique/valid/', interval=30, services=services, metrics=metrics)  # interval 间隔

data_by_metric = {}
for metric in metrics:
    metric_values = []
    for service in services:
        file = './data/boutique/valid/1_{}_{}.log'.format(service, metric)
        values = np.genfromtxt(file, dtype=np.double)
        metric_values.append(np.asarray(values).reshape(-1, 1))
    data_by_metric[metric] = np.concatenate(metric_values, axis=1)

timeLen = data_by_metric[metrics[0]].shape[0]
time_series = []
for i in range(timeLen):
    metric_tensors = [torch.tensor(data_by_metric[metric][i], dtype=torch.float32).unsqueeze(1) for metric in metrics]
    time_series.append(torch.cat(metric_tensors, dim=1))

xx = torch.stack(time_series, dim=0).numpy()

print(xx.shape)
np.savez("./data/boutique/valid", x=xx)  # 生成原始的序列数据



print("Starting to read and generate dataset...")  # 调试输出

history_minutes = 76

all_data = read_and_generate_dataset(
    graph_signal_matrix_filename='./data/boutique/valid.npz',
    num_of_minutes=history_minutes,
    num_for_predict=1,
    points_per_minute=2,
    save=True,
)

print("Dataset generated.")  # 调试输出
if all_data is not None:
    print("Generated data shape:", all_data['train']['x'].shape, all_data['train']['target'].shape)
else:
    print("No data was generated.")
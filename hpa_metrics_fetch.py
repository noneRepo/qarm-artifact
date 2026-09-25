import urllib.parse
import requests
import time
import datetime
import os

# 采集模板
template = {
    "cpu": "sum(irate(container_cpu_usage_seconds_total{{container=~'{1}',namespace=~'{0}'}}[1m]))/sum(container_spec_cpu_quota{{container=~'{1}',namespace=~'{0}'}}/container_spec_cpu_period{{container=~'{1}',namespace=~'{0}'}})",
    "mem": "sum(container_memory_usage_bytes{{namespace='{0}',container='{1}'}})",
    "res": "sum(rate(istio_request_duration_milliseconds_sum{{reporter='destination',destination_workload_namespace='{0}',destination_workload='{1}'}}[{2}]))/sum(rate(istio_request_duration_milliseconds_count{{reporter='destination',destination_workload_namespace='{0}',destination_workload='{1}'}}[{2}]))/1000",
    "req": "sum(rate(istio_requests_total{{destination_workload_namespace='{0}',destination_workload='{1}'}}[{2}]))",
    "pod": "count(container_spec_cpu_period{{namespace='{0}',container='{1}'}})"
}

prefix_api = "http://203.0.113.10:30090/api/v1/query?query="

namespace = 'boutique'
interval = 30
services = ["adservice", "cartservice", "checkoutservice", "currencyservice", "emailservice", "frontend", "paymentservice", "productcatalogservice", "recommendationservice", "shippingservice"]
metrics = ['cpu', 'mem', 'res', 'req', 'pod']

def fetch_data(svc_name, metric, interval=30):
    """根据服务名和指标获取数据"""
    api_str = template[metric].format(namespace, svc_name, str(interval) + 's')
    url = prefix_api + urllib.parse.quote_plus(api_str)
    res = requests.get(url).json()["data"]
    value = 0
    if "result" in res and len(res["result"]) > 0 and "value" in res["result"][0]:
        value = res["result"][0]["value"][1]
    return value

def save_fetch_data(svc_name, metric, start_time, lasted_time, interval, save_file):
    """按时间间隔保存每个服务的指标数据"""
    with open(save_file, 'w') as f:
        for i in range(0, lasted_time, int(interval)):
            t = start_time + datetime.timedelta(seconds=i)
            unixtime = time.mktime(t.timetuple())
            value = fetch_data(svc_name, metric, interval)
            print(value, file=f)

def save_all_fetch_data(times, start_iter=1, root_dir='./data/boutique/', interval=30, services=services, metrics=metrics):
    """收集并保存所有服务的所有指标数据"""
    if not os.path.exists(root_dir):
        os.makedirs(root_dir)
    for i, (start_time, end_or_lasted) in enumerate(times):
        start_time = datetime.datetime.strptime(start_time, '%Y-%m-%d %H:%M:%S')
        if isinstance(end_or_lasted, str):
            end_time = datetime.datetime.strptime(end_or_lasted, '%Y-%m-%d %H:%M:%S')
            lasted_time = int((end_time - start_time).total_seconds())
        else:
            lasted_time = int(end_or_lasted)
        for svc in services:
            for m in metrics:
                save_file = os.path.join(root_dir, f"{start_iter+i}_{svc}_{m}.log")
                save_fetch_data(svc, m, start_time, lasted_time, interval, save_file)
                print(f"Saved file: {save_file}")

if __name__ == '__main__':
    # 设置时间范围和间隔
    times_train = [
        ('2025-02-12 12:06:00', '2025-02-12 14:01:00')
    ]

    # 调用函数收集数据
    save_all_fetch_data(times_train, 1, root_dir='./data/boutique/hpa/', interval=30, services=services, metrics=metrics)
    print("Data collection complete!")


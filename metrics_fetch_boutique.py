import requests
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry
import urllib.parse
import os
import datetime
import time
import pandas as pd
import numpy as np
from urllib.parse import quote_plus


template = {
    "vCPU": "sum(rate(container_cpu_usage_seconds_total{{namespace='{0}',container='{1}'}}[{2}]))",
    "cpu": "sum(irate(container_cpu_usage_seconds_total{{container=~'{1}',namespace=~'{0}'}}[1m]))/sum(container_spec_cpu_quota{{container=~'{1}',namespace=~'{0}'}}/container_spec_cpu_period{{container=~'{1}',namespace=~'{0}'}})",
    "mem": "sum(container_memory_usage_bytes{{namespace='{0}',container='{1}'}}) / sum(container_spec_memory_limit_bytes{{namespace='{0}',container='{1}'}})",
    "mem_": "sum(container_memory_usage_bytes{{namespace='{0}',container='{1}'}})",
    "res": "sum(rate(istio_request_duration_milliseconds_sum{{reporter='destination',destination_workload_namespace='{0}',destination_workload='{1}'}}[{2}]))/sum(rate(istio_request_duration_milliseconds_count{{reporter='destination',destination_workload_namespace='{0}',destination_workload='{1}'}}[{2}]))/1000",
    "req": "sum(rate(istio_requests_total{{destination_workload_namespace='{0}',destination_workload='{1}'}}[{2}]))",
    "pod": "count(container_spec_cpu_period{{namespace='{0}',container='{1}'}})"
}

# API 前缀
prefix_api = "http://192.168.100.4:30090/api/v1/query?query="

namespace = 'boutique'
interval = 30
services = ["adservice", "cartservice", "checkoutservice", "currencyservice", "emailservice", 
            "frontend", "paymentservice","productcatalogservice", "recommendationservice", "shippingservice"]

metrics = ['cpu','res','req','pod','mem']
training_root_dir = ''


def fetch_cpu_usage(svc_name, namespace=namespace, interval=30):
    cpu_api = template["cpu"].format(namespace, svc_name, str(interval) +'s')
    url = prefix_api + urllib.parse.quote_plus(cpu_api)
    session = requests.Session()
    retry = Retry(connect=3, backoff_factor=0.5)
    adapter = HTTPAdapter(max_retries=retry)
    session.mount('http://', adapter)
    try:
        res = session.get(url, timeout=10).json()["data"]
        v = 0
        if "result" in res and len(res["result"]) > 0 and "value" in res["result"][0]:
            v = res["result"][0]["value"][1]
        return float(v)
    except requests.exceptions.RequestException as e:
        print(f"Error fetching CPU data: {e}")
        return 0


def fetch_mem_usage(svc_name, namespace=namespace):
    mem_api = template["mem"].format(namespace, svc_name)
    url = prefix_api + urllib.parse.quote_plus(mem_api)
    session = requests.Session()
    retry = Retry(connect=3, backoff_factor=0.5)
    adapter = HTTPAdapter(max_retries=retry)
    session.mount('http://', adapter)
    try:
        res = session.get(url, timeout=10).json()["data"]
        v = 0
        if "result" in res and len(res["result"]) > 0 and "value" in res["result"][0]:
            v = res["result"][0]["value"][1]
        return float(v)
    except requests.exceptions.RequestException as e:
        print(f"Error fetching memory data: {e}")
        return 0


def fetch_res_time(svc_name, namespace=namespace, interval=30):
    res_api = template["res"].format(namespace, svc_name, str(interval) +'s')
    url = prefix_api + urllib.parse.quote_plus(res_api)
    session = requests.Session()
    retry = Retry(connect=3, backoff_factor=0.5)
    adapter = HTTPAdapter(max_retries=retry)
    session.mount('http://', adapter)
    try:
        res = session.get(url, timeout=10).json()["data"]
        if "result" in res and len(res["result"]) > 0 and "value" in res["result"][0]:
            v = res["result"][0]["value"]
            if v[1] != 'NaN':
                return float(v[1])
        return 0
    except requests.exceptions.RequestException as e:
        print(f"Error fetching response time data: {e}")
        return 0


def fetch_req(svc_name, namespace=namespace, interval=30):
    req_api = template["req"].format(namespace, svc_name, str(interval) +'s')
    url = prefix_api + urllib.parse.quote_plus(req_api)
    session = requests.Session()
    retry = Retry(connect=3, backoff_factor=0.5)
    adapter = HTTPAdapter(max_retries=retry)
    session.mount('http://', adapter)
    try:
        req = session.get(url, timeout=10).json()["data"]
        if "result" in req and len(req["result"]) > 0 and "value" in req["result"][0]:
            v = req["result"][0]["value"]
            if v[1] != 'NaN':
                return int(float(v[1]))
        return 0
    except requests.exceptions.RequestException as e:
        print(f"Error fetching request data: {e}")
        return 0


def fetch_prior_req(svc_name, namespace=namespace, interval=30, delta=30):
    req_api = template["req"].format(namespace, svc_name, str(interval) +'s')
    url = prefix_api + urllib.parse.quote_plus(req_api) + "&time=" + str(time.time() - delta)
    session = requests.Session()
    retry = Retry(connect=3, backoff_factor=0.5)
    adapter = HTTPAdapter(max_retries=retry)
    session.mount('http://', adapter)
    try:
        req = session.get(url, timeout=10).json()["data"]
        if "result" in req and len(req["result"]) > 0 and "value" in req["result"][0]:
            v = req["result"][0]["value"]
            if v[1] != 'NaN':
                return int(float(v[1]))
        return 0
    except requests.exceptions.RequestException as e:
        print(f"Error fetching prior request data: {e}")
        return 0


def fetch_pods(svc_name, namespace=namespace):
    pod_api = template["pod"].format(namespace, svc_name)
    url = prefix_api + urllib.parse.quote_plus(pod_api)
    session = requests.Session()
    retry = Retry(connect=3, backoff_factor=0.5)
    adapter = HTTPAdapter(max_retries=retry)
    session.mount('http://', adapter)
    try:
        pod = session.get(url, timeout=10).json()["data"]
        if "result" in pod and len(pod["result"]) > 0 and "value" in pod["result"][0]:
            v = pod["result"][0]["value"]
            if v[1] != 'NaN':
                return int(float(v[1]))
        return 0
    except requests.exceptions.RequestException as e:
        print(f"Error fetching pod data: {e}")
        return 0


def save_fetch_data(svc_name, mode, start_time, lasted_time, interval, save_file):
    print(f"Fetching data for service: {svc_name}, metric: {mode}, start_time: {start_time}, lasted_time: {lasted_time}, interval: {interval}, file_path: {save_file}")
    api_str = template[mode].format(namespace, svc_name, str(interval)+'s')
    session = requests.Session()
    retry = Retry(connect=3, backoff_factor=0.5)
    adapter = HTTPAdapter(max_retries=retry)
    session.mount('http://', adapter)
    with open(save_file, 'w') as f:
        for i in range(0, lasted_time, int(interval)):
            t = start_time + datetime.timedelta(seconds=i)
            unixtime = time.mktime(t.timetuple())
            url = prefix_api + urllib.parse.quote_plus(api_str) + "&time=" + str(unixtime)
            try:
                res = session.get(url, timeout=10).json()["data"]
                if "result" in res and len(res["result"]) > 0 and "value" in res["result"][0]:
                    v = res["result"][0]["value"]
                    if v[1] == 'NaN':
                        print("0", file=f)
                    else:
                        print(str(v[1]), file=f)
                else:
                    print("0", file=f)
            except requests.exceptions.RequestException as e:
                print(f"Error fetching data: {e}")
                print("0", file=f)


def save_all_fetch_data(times=[], start_iter=1, root_dir='./data/', interval=interval, services=services, metrics=metrics):
    print(f"save_all_fetch_data called with times: {times}, start_iter: {start_iter}, root_dir: {root_dir}, interval: {interval}, services: {services}, metrics: {metrics}")
    if not os.path.exists(root_dir):
        os.makedirs(root_dir)
    for i, (start_time, end_or_lasted) in enumerate(times):
        start_time = datetime.datetime.strptime(start_time, '%Y-%m-%d %H:%M:%S')
        if type(end_or_lasted) == str:
            end_time = datetime.datetime.strptime(end_or_lasted, '%Y-%m-%d %H:%M:%S')
            lasted_time = int((end_time - start_time).total_seconds())
        else:
            lasted_time = int(end_or_lasted)
        for svc in services:
            for m in metrics:
                save_fetch_data(svc, m, start_time, lasted_time, interval, root_dir + "{}_{}_{}.log".format(start_iter + i, svc, m))
                print("saved file:" + root_dir + "{}_{}_{}.log".format(start_iter + i, svc, m))


def load_fetch_data(root_dir, start_iter=1, end_iter=None, services=services, metrics=metrics) -> pd.DataFrame:
    if not end_iter:
        end_iter = start_iter
    data = {}
    for svc in services:
        data[svc] = {}
        for m in metrics:
            data[svc][m] = []
    for svc in services:
        for m in metrics:
            for iternum in range(start_iter, end_iter + 1):
                path = root_dir + '{}_{}_{}.log'.format(iternum, svc, m)
                with open(path, 'r') as f:
                    lines = f.readlines()
                data[svc][m] += list(map(lambda x: float(x), lines))
    D = [data[svc][m] for svc in services for m in metrics]
    data_df = pd.DataFrame(np.array(D).T, columns=[svc + "_" + m for svc in services for m in metrics])
    return data_df


def load_processed_fetch_data(iternums=[1, 2], root_dir=training_root_dir, metrics=metrics):
    data_df = load_fetch_data(iternums, root_dir, metrics)
    D, l = [], len(metrics)
    for r in data_df.values:
        D.append([1] + list(r[:l]))
        D.append([2] + list(r[l:2 * l]))
        D.append([3] + list(r[2 * l:3 * l]))
        D.append([4] + list(r[3 * l:]))
    data_df = pd.DataFrame(D, columns=['svc'] + metrics)
    data_df['pod'] = data_df['pod'].astype(int)
    return data_df


if __name__ == '__main__':
    times = [
        ('2026-05-11 02:32:50', '2026-05-11 06:22:08')
    ]
    save_all_fetch_data(times, 1, root_dir='./data/boutique/', interval=30, services=services)
    print("ok")
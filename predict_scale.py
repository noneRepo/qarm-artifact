import os
import json
import subprocess
import datetime
import math
import time

import numpy as np
import torch

from utils import scaler
from models import AdapGL
from metrics_fetch_boutique import (
    fetch_cpu_usage, fetch_mem_usage, fetch_pods, fetch_req, fetch_res_time,
    save_all_fetch_data
)
# 注意：只有开启 --enable_arm 才会真正使用
try:
    from arm import Adaptive_Resource_Manager
except ImportError:
    Adaptive_Resource_Manager = None

PREDICT_METRICS = ['req', 'cpu', 'res', 'pod', 'mem']
PREDICT_METRIC_INDEX = {name: idx for idx, name in enumerate(PREDICT_METRICS)}

FIXED_CPU_REQUESTS_MILLICORES = {
    "adservice": 200, "cartservice": 200, "checkoutservice": 200,
    "currencyservice": 200, "emailservice": 200, "frontend": 200,
    "paymentservice": 200, "productcatalogservice": 200,
    "recommendationservice": 200, "shippingservice": 200,
}

FIXED_PRIORITY = {
    "frontend": 5, "checkoutservice": 5, "paymentservice": 5,
    "cartservice": 4, "productcatalogservice": 4,
    "recommendationservice": 3, "shippingservice": 3,
    "adservice": 2, "currencyservice": 2, "emailservice": 1,
}

svc_ls = [
    "frontend", "checkoutservice", "paymentservice",
    "cartservice", "productcatalogservice",
    "recommendationservice", "shippingservice",
    "adservice", "currencyservice" ,"emailservice"
]

def load_config(data_path):
    import yaml
    with open(data_path, 'r', encoding='utf-8') as f:
        return yaml.safe_load(f)

def _npz_scalar(value):
    value = np.asarray(value)
    return value.item() if value.shape == () else value

def default_scaler_path(model_save_path):
    model_dir = os.path.dirname(model_save_path)
    model_name = os.path.splitext(os.path.basename(model_save_path))[0]
    return os.path.join(model_dir, f'{model_name}_scaler.npz')

def load_inference_scaler(train_config, model_save_path, scaler_path=''):
    path = scaler_path or default_scaler_path(model_save_path)
    Scaler = getattr(scaler, train_config['scaler'])
    payload = np.load(path, allow_pickle=True)
    scaler_type = str(_npz_scalar(payload['scaler_type'])) if 'scaler_type' in payload.files else train_config['scaler']
    Scaler = getattr(scaler, scaler_type, Scaler)
    axis = payload['axis'] if 'axis' in payload.files else None
    if axis is not None:
        axis = np.asarray(axis)
        axis = None if axis.size == 0 else tuple(int(v) for v in axis.tolist())

    kwargs = {}
    for k in ('mean', 'std', 'min', 'max'):
        if k in payload.files:
            kwargs[k] = np.asarray(payload[k])
    s = Scaler(axis=axis, **kwargs)
    if hasattr(s, 'std'):
        s._zero_std_mask = s.std == 0
        s._safe_std = np.where(s._zero_std_mask, 1.0, s.std)
    if hasattr(s, 'max'):
        s._zero_range_mask = (s.max - s.min) == 0
        s._safe_range = np.where(s._zero_range_mask, 1.0, s.max - s.min)
    return s, path

def build_k8s_op():
    from k8sop import K8sOp
    return K8sOp()

def _int_or_default(v, d=0):
    return int(v) if v is not None else int(d)

def _normalize_replica_state(state):
    return {
        "spec": _int_or_default(state.get("spec"), 0),
        "ready": _int_or_default(state.get("ready"), 0),
        "available": _int_or_default(state.get("available"), 0),
        "updated": _int_or_default(state.get("updated"), 0),
        "unavailable": _int_or_default(state.get("unavailable"), 0),
    }

def get_current_replica_states_fast(k8s_op, services, namespace):
    # if k8s_op is None:
    #     return get_current_replica_states(services, namespace)
    # try:
    #     current = k8s_op.get_deployments_replicas(namespace, services=services)
    #     return {s: {"spec": int(current.get(s,1)), "ready": int(current.get(s,1)),
    #                 "available": int(current.get(s,1)), "updated": int(current.get(s,1)),
    #                 "unavailable": 0} for s in services}
    # except Exception:
    #     return get_current_replica_states(services, namespace)
    return get_current_replica_states(services, namespace)

def get_current_replica_states(services, namespace="boutique"):
    res = {s: {"spec":0,"ready":0,"available":0,"updated":0,"unavailable":0} for s in services}
    try:
        out = subprocess.check_output(["kubectl", "get", "deploy", "-n", namespace, "-o", "json"], text=True)
        items = json.loads(out)["items"]
        for it in items:
            name = it["metadata"]["name"]
            if name not in services:
                continue
            spec = it.get("spec", {}).get("replicas", 0)
            st = it.get("status", {})
            res[name] = {
                "spec": _int_or_default(spec),
                "ready": _int_or_default(st.get("readyReplicas")),
                "available": _int_or_default(st.get("availableReplicas")),
                "updated": _int_or_default(st.get("updatedReplicas")),
                "unavailable": _int_or_default(st.get("unavailableReplicas")),
            }
    except Exception:
        for s in services:
            res[s] = {"spec":1,"ready":1,"available":1,"updated":1,"unavailable":0}
    return res

def replica_field_map(states, field, fallback=None, d=0):
    return {s: _int_or_default(stat.get(field, stat.get(fallback, d))) for s, stat in states.items()}

def get_cluster_cpu_usage():
    try:
        out = subprocess.check_output("kubectl top nodes --no-headers --insecure-skip-tls-verify".split(), text=True)
        total = []
        for line in out.strip().split("\n"):
            col = line.split()
            if len(col) >= 3:
                total.append(int(col[2].replace('%', '')))
        return sum(total) / len(total) if total else 0
    except Exception:
        return 0

def _safe_metric_value(v):
    try:
        v = float(v)
    except Exception:
        return 0.0
    return 0.0 if np.isnan(v) or np.isinf(v) else v

def clean_metric_series(data, metric):
    s = np.asarray(data, dtype=np.float32).reshape(-1).copy()
    invalid = ~np.isfinite(s)
    if metric == 'pod':
        invalid |= s <= 0
        val = 1.0
    elif metric in ('cpu', 'mem', 'req'):
        invalid |= s < 0
        val = 0.0
    elif metric == 'res':
        invalid |= s < 0
        val = 0.0
    else:
        invalid |= s < 0
        val = 0.0

    valid_idx = np.where(~invalid)[0]
    if len(valid_idx) == 0:
        return np.full_like(s, val)
    for i in np.where(invalid)[0]:
        left = valid_idx[valid_idx < i]
        right = valid_idx[valid_idx > i]
        lv = s[left[-1]] if len(left) else None
        rv = s[right[0]] if len(right) else None
        if lv is not None and rv is not None:
            s[i] = (lv + rv) / 2
        elif lv is not None:
            s[i] = lv
        elif rv is not None:
            s[i] = rv
        else:
            s[i] = val
    if metric == 'pod':
        s = np.maximum(np.rint(s), 1.0)
    return s

def clean_metric_window(arr, metrics=None):
    arr = arr.copy()
    metrics = metrics or PREDICT_METRICS[:arr.shape[2]]
    for svc_i in range(arr.shape[1]):
        for m_i in range(arr.shape[2]):
            m = metrics[m_i] if m_i < len(metrics) else f"m{m_i}"
            arr[:, svc_i, m_i] = clean_metric_series(arr[:, svc_i, m_i], m)
    return arr

def fetch_latest_metric_point(services, metrics, namespace='boutique', interval=30):
    from concurrent.futures import ThreadPoolExecutor
    fetchers = {
        'pod': lambda s: fetch_pods(s, namespace),
        'cpu': lambda s: fetch_cpu_usage(s, namespace, interval),
        'res': lambda s: fetch_res_time(s, namespace, interval),
        'req': lambda s: fetch_req(s, namespace),
        'mem': lambda s: fetch_mem_usage(s, namespace),
    }
    out = np.zeros((len(services), len(metrics)), dtype=np.float32)
    tasks = []
    with ThreadPoolExecutor(16) as e:
        for si, s in enumerate(services):
            for mi, m in enumerate(metrics):
                f = fetchers.get(m)
                if f:
                    tasks.append((e.submit(f, s), si, mi))
    for f, si, mi in tasks:
        try:
            out[si, mi] = _safe_metric_value(f.result())
        except Exception:
            out[si, mi] = 0.0
    return out

def append_metric_window(win, latest, max_len, metrics=None):
    latest = clean_metric_window(latest[None,:,:], metrics)[0]
    latest = latest[None,:,:]
    win = latest if win is None else np.concatenate([win, latest], axis=0)
    if win.shape[0] > max_len:
        win = win[-max_len:]
    return clean_metric_window(win, metrics)

def collect_history_metric_window(now, services, metrics, args, hist_len):
    intv = args.prometheus_interval
    start = now - datetime.timedelta(seconds=hist_len * intv)
    times = [(start.strftime('%Y-%m-%d %H:%M:%S'), now.strftime('%Y-%m-%d %H:%M:%S'))]
    save_all_fetch_data(times, root_dir=args.predict_data_dir, interval=intv, services=services, metrics=metrics)

    data_dict = {}
    for m in metrics:
        data_dict[m] = {}
        for s in services:
            p = os.path.join(args.predict_data_dir, f"1_{s}_{m}.log")
            if os.path.exists(p):
                d = np.genfromtxt(p, dtype=np.float32)
            else:
                d = np.full(hist_len, np.nan)
            if len(d) > hist_len:
                d = d[-hist_len:]
            elif len(d) < hist_len:
                d = np.concatenate([np.full(hist_len - len(d), np.nan), d])
            data_dict[m][s] = d.reshape(-1, 1)

    arr = np.zeros((hist_len, len(services), len(metrics)), dtype=np.float32)
    for mi, m in enumerate(metrics):
        cols = [data_dict[m][s].reshape(-1)[:hist_len] for s in services]
        arr[:,:,mi] = np.vstack(cols).T
    return clean_metric_window(arr, metrics)

def build_predict_input_from_window(win, num_hours, pph):
    req_len = num_hours * pph + 1
    if win.shape[0] < req_len:
        pad = np.zeros((req_len - win.shape[0], win.shape[1], win.shape[2]))
        win = np.concatenate([pad, win], axis=0)
    else:
        win = win[-req_len:]
    samples = []
    for i in range(num_hours, 0, -1):
        s = win.shape[0] - 1 - pph * i
        samples.append(win[s:s+pph])
    return np.expand_dims(np.concatenate(samples, axis=0), axis=0)

def sanitize_replicas(val, s, min_r=1, max_r=100, th=0.35):
    v = _safe_metric_value(val)
    r = math.floor(v) if (v - math.floor(v)) < th else math.ceil(v)
    return max(min_r, min(max_r, int(r)))

def inverse_transform_multitarget(scaler, values, target_indices):
    values = np.asarray(values)
    if not target_indices or values.ndim != 3 or values.shape[1] != len(target_indices):
        return scaler.inverse_transform(values, axis=0)
    parts = []
    for ci, fi in enumerate(target_indices):
        ch = values[:, ci:ci+1, :]
        parts.append(scaler.inverse_transform(ch, axis=fi))
    return np.concatenate(parts, axis=1)
def get_target_channel(target_indices, metric_name):
    feature_idx = PREDICT_METRIC_INDEX[metric_name]
    target_indices = [int(x) for x in target_indices]
    return target_indices.index(feature_idx) if feature_idx in target_indices else None


def build_latest_observed_cpu_util(win, services):
    return {
        s: _safe_metric_value(win[-1, i, PREDICT_METRIC_INDEX["cpu"]])
        for i, s in enumerate(services)
    }
    
def apply_scale_plan(k8s_op, ns, services, desired, current_spec, dry_run):
    changed = {}
    for s in services:
        dst = max(1, int(desired.get(s, current_spec.get(s, 1))))
        cur = int(current_spec.get(s, -1))
        if dst != cur:
            changed[s] = dst

    if dry_run:
        print("[DRY RUN] scale plan:", changed if changed else "no change")
        return changed, None

    # ✅ 只有非 dry_run 模式才执行真正的扩缩容
    try:
        k8s_op.scale_deployments_by_replicas(
            namespace=ns,
            replicas_by_service=desired,
            current_replicas=current_spec
        )
    except Exception as e:
        # print("Scale error:", e)
        print("Scale error:", e, file=sys.stderr)
        
    return changed, None
def print_scale_summary(services, current_spec, current_ready, predicted, final):
    print("\nScale summary:")
    print(
        f"{'service':<28} "
        f"{'spec':>5} "
        f"{'ready':>5} "
        f"{'pred':>5} "
        f"{'final':>5} "
        f"{'delta':>6}"
    )
    print("-" * 62)

    for s in services:
        spec = int(current_spec.get(s, 0))
        ready = int(current_ready.get(s, 0))
        pred = int(predicted.get(s, 0))
        dst = int(final.get(s, spec))
        delta = dst - spec

        print(
            f"{s:<28} "
            f"{spec:>5} "
            f"{ready:>5} "
            f"{pred:>5} "
            f"{dst:>5} "
            f"{delta:>+6}"
        )
    print()
def main(args):
    os.makedirs("logs", exist_ok=True)
    # k8s_op = None if args.dry_run else build_k8s_op()
    k8s_op = build_k8s_op()
    metrics = PREDICT_METRICS

    model_cfg = load_config(args.model_config_path)
    train_cfg = load_config(args.train_config_path)
    data_cfg = model_cfg['dataset']
    step_num_in = int(data_cfg.get('step_num_in', 152))

    if args.num_of_hours is None or args.points_per_hour is None:
        num_hours, pph = 1, step_num_in
    else:
        num_hours, pph = int(args.num_of_hours), int(args.points_per_hour)
    req_len = num_hours * pph + 1
    hist_len = int(args.history_points) if args.history_points else req_len
    hist_len = max(hist_len, req_len)
    # 如果提供了预先采集好的历史窗口数据文件，直接加载，避免首次 Prometheus 回溯采集
    # if args.pre_collected_data:
    #     print(f"Loading pre-collected history window from {args.pre_collected_data}")
    #     if not os.path.exists(args.pre_collected_data):
    #         raise FileNotFoundError(f"Pre-collected data file not found: {args.pre_collected_data}")
    #     win_raw = np.load(args.pre_collected_data)
    #     # 验证形状：应为 (时间步, 服务数, 指标数)
    #     if win_raw.ndim != 3 or win_raw.shape[1] != len(svc_ls) or win_raw.shape[2] != len(metrics):
    #         raise ValueError(
    #             f"Pre-collected data shape {win_raw.shape} does not match expected "
    #             f"(T, {len(svc_ls)}, {len(metrics)})"
    #         )
    #     # 截取（或补齐）到 hist_len 长度
    #     if win_raw.shape[0] >= hist_len:
    #         win = win_raw[-hist_len:].copy()
    #     else:
    #         pad = np.full((hist_len - win_raw.shape[0], win_raw.shape[1], win_raw.shape[2]), np.nan)
    #         win = np.concatenate([pad, win_raw], axis=0)
    #     # 清洗无效值，保证数据质量
    #     win = clean_metric_window(win, metrics)
    #     print(f"Initial window shape: {win.shape}")
    # else:
    win = None
    target_indices = data_cfg.get('target_feature_indices', [0])
    Model = getattr(AdapGL, args.model_name, None)
    net_cfg = dict(model_cfg[args.model_name])
    net_cfg.update(data_cfg)
    net_cfg['output_size'] = len(target_indices)

    device = torch.device('cuda:0' if torch.cuda.is_available() else 'cpu')
    if not torch.cuda.is_available():
        print("⚠️ CUDA not available, using CPU")
    net = Model(**net_cfg).to(device)
    ckpt = torch.load(args.model_save_path, map_location=device)
    if isinstance(ckpt, dict) and 'state_dict' in ckpt:
        ckpt = ckpt['state_dict']
    net.load_state_dict(ckpt)
    adj = np.load(args.adj_path or os.path.join(os.path.dirname(args.model_save_path), 'best_adj_mx.npy'))
    torch_adj = torch.from_numpy(adj).float().to(device)
    net.eval()

    data_scaler, _ = load_inference_scaler(train_cfg, args.model_save_path, args.scaler_path)
    win = None

    while True:
        t0 = time.time()
        now = datetime.datetime.now()

        if win is None:
            win = collect_history_metric_window(now, svc_ls, metrics, args, hist_len)
        else:
            pt = fetch_latest_metric_point(svc_ls, metrics, args.namespace, args.prometheus_interval)
            win = append_metric_window(win, pt, hist_len, metrics)

        x = build_predict_input_from_window(win, num_hours, pph)
        x_norm = torch.from_numpy(data_scaler.transform(x)).float().to(device)

        with torch.no_grad():
            pred = net(x_norm, torch_adj)
        pred_raw = pred.cpu().numpy()
        pred = inverse_transform_multitarget(data_scaler, pred_raw, target_indices)

        pod_ch = get_target_channel(target_indices, "pod")
        cpu_ch = get_target_channel(target_indices, "cpu")

        if pod_ch is None:
            raise ValueError(f"target_feature_indices={target_indices} does not contain pod index")

        pod_pred = {
            s: _safe_metric_value(pred[-1, pod_ch, i])
            for i, s in enumerate(svc_ls)
        }

        cpu_pred = {}
        if cpu_ch is not None and cpu_ch < pred.shape[1]:
            cpu_pred = {
                s: _safe_metric_value(pred[-1, cpu_ch, i])
                for i, s in enumerate(svc_ls)
            }

        for s in svc_ls:
            if np.isnan(pod_pred[s]) or np.isinf(pod_pred[s]):
                pod_pred[s] = 1

        replicas = {s: sanitize_replicas(pod_pred[s], s, args.min_replicas, args.max_replicas) for s in svc_ls}
        states = get_current_replica_states_fast(k8s_op, svc_ls, args.namespace)
        current_ready = replica_field_map(states, "ready", "spec")
        current_spec = replica_field_map(states, "spec", "ready")
        latest_cpu_util = build_latest_observed_cpu_util(win, svc_ls)

        # ARM 优先使用模型预测 CPU；如果模型没有输出 cpu，就退回最新观测 CPU
        cpu_util_for_arm = {
            s: cpu_pred.get(s, latest_cpu_util[s])
            for s in svc_ls
        }
        total_cpu = sum(replicas[s] * FIXED_CPU_REQUESTS_MILLICORES[s] for s in svc_ls)
        quota = float(args.resource_quota_cpu_millicores)
        current_total_cpu = sum(current_spec[s] * FIXED_CPU_REQUESTS_MILLICORES[s] for s in svc_ls)
        print(f"[INFO] Total CPU current: {current_total_cpu}m, predicted: {total_cpu}m, Quota: {quota}m")

        # ===================== 最终双模式逻辑 =====================
        final = replicas.copy()

        if total_cpu > quota:
            print(f"⚠️ QUOTA EXCEEDED: predicted={total_cpu}m > quota={quota}m")

            if args.enable_arm:
                if Adaptive_Resource_Manager is None:
                    raise ImportError("ARM module not found but --enable_arm is set.")

                print("🔧 MODE: PD+ARM → running ARM policy")

                pred_clean = {s: max(1, int(replicas[s])) for s in svc_ls}
                curr_clean = {s: max(1, int(current_spec[s])) for s in svc_ls}

                latest_cpu_util = {
                    s: float(win[-1, i, PREDICT_METRIC_INDEX["cpu"]])
                    for i, s in enumerate(svc_ls)
                }

                microservices_data = {
                    s: {
                        "cpu_request_per_pod": FIXED_CPU_REQUESTS_MILLICORES[s],
                        "priority": FIXED_PRIORITY[s],
                        "min_replicas": args.min_replicas,
                        "guarantee_threshold": 0.750,
                        "predicted_cpu_utilization": cpu_util_for_arm[s],
                        "current_cpu_utilization": latest_cpu_util[s],
                    }
                    for s in svc_ls
                }

                current_total_cpu = sum(
                    curr_clean[s] * FIXED_CPU_REQUESTS_MILLICORES[s]
                    for s in svc_ls
                )
                extra_available_cpu = max(0.0, quota - current_total_cpu)

                final = Adaptive_Resource_Manager(
                    microservices_data=microservices_data,
                    predicted_resources=pred_clean,
                    current_resources=curr_clean,
                    service_names=svc_ls,
                    performance_cpu_threshold=0.750,
                    extra_available_cpu=extra_available_cpu,
                    system_state="tight",
                )
                    # 👇 只有这里才确保有报告
                import json
                print(json.dumps(Adaptive_Resource_Manager.last_report, indent=2))
            else:
                print("📌 MODE: PD-only → shrink-first, priority-based max scale within quota")

                current_total_cpu = sum(
                    current_spec[s] * FIXED_CPU_REQUESTS_MILLICORES[s]
                    for s in svc_ls
                )
                predicted_total_cpu = sum(
                    replicas[s] * FIXED_CPU_REQUESTS_MILLICORES[s]
                    for s in svc_ls
                )

                # 1. 先做缩容/保持：预测比当前低的服务先缩下来
                final = {}
                for s in svc_ls:
                    desired = int(replicas[s])
                    current = int(current_spec[s])

                    if desired <= current:
                        final[s] = desired
                    else:
                        final[s] = current

                base_total_cpu = sum(
                    final[s] * FIXED_CPU_REQUESTS_MILLICORES[s]
                    for s in svc_ls
                )
                remaining = max(0.0, quota - base_total_cpu)

                print(
                    f"[PD-only] current_total_cpu={current_total_cpu}m, "
                    f"predicted_total_cpu={predicted_total_cpu}m, "
                    f"base_after_shrink_cpu={base_total_cpu}m, "
                    f"remaining_for_scale_up={remaining}m, quota={quota}m"
                )

                # 2. 只对需要扩容的服务排序
                scale_up_services = [
                    s for s in svc_ls
                    if int(replicas[s]) > int(current_spec[s])
                ]

                ordered_services = sorted(
                    scale_up_services,
                    key=lambda s: (-FIXED_PRIORITY[s], FIXED_CPU_REQUESTS_MILLICORES[s])
                )

                print(f"📌 PD-only scale-up order: {ordered_services}")

                # 3. 按优先级分配缩容后释放出来的资源
                for s in ordered_services:
                    cpu_per = FIXED_CPU_REQUESTS_MILLICORES[s]
                    desired = int(replicas[s])
                    current = int(current_spec[s])

                    if remaining < cpu_per:
                        final[s] = current
                        continue

                    max_add = int(remaining / cpu_per)
                    new_rep = min(desired, current + max_add)

                    final[s] = new_rep
                    remaining -= (new_rep - current) * cpu_per
        
        # changed, _ = apply_scale_plan(k8s_op, args.namespace, svc_ls, final, current_spec, args.dry_run)
        # print(f"📦 predicted: {replicas}")
        # print(f"✅ final: {final}")
        # print(f"🔁 changed: {changed}")
        # print(f"⏱️ loop time: {time.time() - t0:.2f}s\n")
        # 打印预测的 CPU 利用率（基于最新采集点）
        print("\n[CPU Util] observed/latest vs predicted-for-ARM:")
        for s in svc_ls:
            print(
                f"  {s}: observed={latest_cpu_util[s]:.4f}, "
                f"predicted={cpu_util_for_arm[s]:.4f}"
            )
        print("pred_raw.shape:", pred_raw.shape)
        print("pred_restored.shape:", pred.shape)
        print("target_indices:", target_indices) 
               
        changed, _ = apply_scale_plan(k8s_op, args.namespace, svc_ls, final, current_spec, args.dry_run)

        # 打印详细的对比表格
        print_scale_summary(svc_ls, current_spec, current_ready, replicas, final)

        # 可选：如果需要单独看 changed 列表
        if changed:
            print(f"🔁 changed: {changed}")

        print(f"⏱️ loop time: {time.time() - t0:.2f}s\n")

        if args.once:
            break
        loop_time = time.time() - t0
        if loop_time < args.loop_interval_seconds:
            time.sleep(args.loop_interval_seconds - loop_time)

if __name__ == '__main__':
    import argparse
    p = argparse.ArgumentParser()
    p.add_argument('--model_config_path', default='config/train_dataset_speed_gpu.yaml')
    p.add_argument('--train_config_path', default='config/train_config.yaml')
    p.add_argument('--model_name', default='AdapGLA')
    p.add_argument('--model_save_path', required=True)
    p.add_argument('--scaler_path', default='')
    p.add_argument('--min_replicas', type=int, default=1)
    p.add_argument('--max_replicas', type=int, default=30)
    p.add_argument('--num_of_hours', type=int, default=None)
    p.add_argument('--points_per_hour', type=int, default=None)
    p.add_argument('--history_points', type=int, default=None)
    p.add_argument('--prometheus_interval', type=int, default=30)
    p.add_argument('--loop_interval_seconds', type=float, default=30.0)
    p.add_argument('--predict_data_dir', default='./data/boutique/predict/')
    p.add_argument('--namespace', default='boutique')
    p.add_argument('--adj_path', default='')
    p.add_argument('--resource_quota_cpu_millicores', type=float, default=7000.0)
    p.add_argument('--enable_arm', action='store_true', help='Enable ARM policy')
    p.add_argument('--dry_run', action='store_true')
    p.add_argument('--once', action='store_true')
    args = p.parse_args()
    main(args)
# Q-ARM — Artifact Guide

Q-ARM is a quota-aware coordination layer that turns a predictive autoscaler's replica
decisions into a **quota-feasible** execution plan under a Kubernetes namespace
`ResourceQuota`.

This package is prepared for double-blind review. Author-identifying absolute paths,
internal host addresses and the upstream project's name have been removed or replaced with
documentation-range placeholders; the predictor Q-ARM builds on is cited in the paper's
reference list and is referred to here only as **SDP**. Cluster bring-up, benchmark
deployment, load generation and predictor training are in
[`SETUP.md`](SETUP.md).

---

## 1. File map

| Path | Role |
|---|---|
| `arm.py` | **Q-ARM's realization layer.** Performance floor, donor floor, natural reclaim, self adjustment, priority squeeze, two-stage allocation, composite criticality score. |
| `predict_scale.py` | Control loop: metric fetch → SDP prediction → quota check → `Adaptive_Resource_Manager()` or PD-only fallback → Kubernetes write. |
| `k8sop.py` | Kubernetes write path. Patches `Deployment.spec.replicas` directly (`AppsV1Api.patch_namespaced_deployment`). |
| `main.py`, `trainer/`, `models/` | SDP training and model zoo (AdapGL, ASTGCN, DCRNN, GCN, LSTM). |
| `model_states/AdapGLA_boutique/` | Trained SDP checkpoint **and** the learned adjacency matrix used for topology scores. |
| `config/train_config.yaml`, `config/train_dataset_speed*.yaml`, `config/data_split.yaml` | SDP hyper-parameters and dataset windows. |
| `sendFlow/` | Locust load generators and the FIFA-derived intensity trace (`random-100max.req`, `random-100max-low.req`). |
| `benchmarks/bookinfo/`, `benchmarks/boutique/`, `benchmarks/train-ticket/` | Istio-injected benchmark manifests. |
| `metrics_fetch_boutique.py`, `metrics_fetch_bookinfo.py`, `hpa_metrics_fetch.py` | Prometheus/Istio queries for cpu / mem / res / req / pod. |
| `data_process_*.py`, `calculate.py`, `similarity.py`, `grafana.json` | Dataset slicing, result aggregation, graph-similarity analysis, dashboards. |
| `SETUP.md` | Environment bring-up: Docker, Kubernetes, Prometheus, Istio, Locust, Jaeger; benchmark deployment; workload generation; SDP training. |

The only Q-ARM-specific files are `arm.py` plus the `--enable_arm` branch of
`predict_scale.py` and `k8sop.py`. Everything else is the predictor and the harness.

---

## 2. Environment

Tested configuration used for the paper:

| Component | Version |
|---|---|
| OS / kernel | Ubuntu 24.04, kernel 6.8.0 |
| Nodes | 2 (1 control-plane, 1 worker with 440 GB RAM); dual 96-core Intel Xeon 8468V, 192 threads per node |
| Kubernetes | v1.28.2 |
| Istio | v1.18.2 (sidecars injected; sidecar CPU requests count toward the namespace quota) |
| Prometheus | scrape interval **30 s** |
| Python | 3.10 (`requirement.txt`) |
| Load generator | Locust |
| Benchmark | Online Boutique, 10 scalable services (+ `loadgenerator`, not scaled) |

Bring-up procedure: [`SETUP.md`](SETUP.md) §I–§IV. To collect the training dataset and
export an SDP checkpoint, follow `SETUP.md` §V.

> **Before running:** `k8sop.py` reads `~/.kube/config` and disables TLS verification
> (`verify_ssl = False`). Point it at your own kubeconfig and re-enable verification unless
> your API server uses a self-signed certificate.

---

## 3. ResourceQuota setup

Q-ARM is driven entirely by one number: the namespace CPU `ResourceQuota`. The paper
evaluates four regimes.

```yaml
# quotas/boutique-quota-6825.yaml  (also: -7125.yaml, -7425.yaml, bookinfo-quota-7125.yaml)
apiVersion: v1
kind: ResourceQuota
metadata:
  name: boutique-cpu-quota
  namespace: boutique
spec:
  hard:
    requests.cpu: "6825m"     # one of 6825m / 7125m / 7425m; omit the object for "sufficient"
```

```bash
kubectl apply -f quotas/boutique-quota-7125.yaml
kubectl -n boutique describe resourcequota boutique-cpu-quota   # verify Used / Terminating
```

| Regime | `--resource_quota_cpu_millicores` | `requests.cpu` | Paper description |
|---|---|---|---|
| Sufficient | *(no quota object)* | — | reference only; Q-ARM is inactive |
| Scarcity 1 | `6825` | `6825m` | ≈54 % of peak demand |
| Scarcity 2 | `7125` | `7125m` | ≈56 % |
| Scarcity 3 | `7425` | `7425m` | ≈59 % |

Peak demand and the pod ceilings (21 / 22 / 23 pods) are derived by one reference run with
no quota, per §IV.B of the paper.

> **Open item.** The paper's pod ceilings imply ≈325 mCores per pod (6825/21), whereas
> `arm.py` declares a uniform **200 mCores** per pod for all ten services. Reproduce the
> per-pod figure with
> `kubectl -n boutique get pods -o jsonpath='{range .items[*]}{.spec.containers[*].resources.requests.cpu}'`
> **including the `istio-proxy` container**, and make the manifest, the paper and
> `FIXED_CPU_REQUESTS_MILLICORES` agree.

---

## 4. Running

All methods use the same predictor checkpoint; only the realization layer changes.

```bash
# Q-ARM (SDP + quota-aware realization)
python predict_scale.py \
  --model_name AdapGLA \
  --model_save_path model_states/AdapGLA_boutique \
  --namespace boutique \
  --resource_quota_cpu_millicores 7125 \
  --loop_interval_seconds 30 \
  --enable_arm 2>&1 | tee runs/qarm_7125_r1.log

# SDP-only (predicted replicas submitted without coordination)
python predict_scale.py ... --resource_quota_cpu_millicores 7125   # drop --enable_arm

# HPA baseline: see SETUP.md §VI
# Offline sanity check of a single decision, no cluster writes:
python predict_scale.py ... --enable_arm --dry_run --once
```

Start the load generator **before** the autoscaler and let it cover one full cycle
(≈78.5 min):

```bash
sh sendFlow/sendLoop.sh
```

The generator's `host` and the Prometheus endpoints in `metrics_fetch_*.py` ship as
`203.0.113.10` (RFC 5737 documentation range). Replace with your cluster's gateway and
Prometheus addresses.

Useful flags (`predict_scale.py`):

| Flag | Default | Meaning |
|---|---|---|
| `--resource_quota_cpu_millicores` | `7000.0` | Quota ceiling; **must** be set to 6825 / 7125 / 7425 per regime |
| `--enable_arm` | off | Enable Q-ARM; off = PD-only fallback |
| `--loop_interval_seconds` | `30.0` | Control period |
| `--prometheus_interval` | `30` | Metric resolution |
| `--min_replicas` | `1` | Global lower bound applied to every service |
| `--max_replicas` | `30` | Upper bound |
| `--dry_run` / `--once` | off | No cluster writes / single iteration |

---

## 5. Parameters (paper §III-C, Eq. 2 and 3)

These are the values actually used to produce the reported runs. Source lines are given so
every number can be checked against the code.

### Criticality score — Eq. (2)

`w_i = α·t_i + β·û_i + γ·b_i + δ·ℓ_i`, computed in `arm.py:320-336`:

| Symbol | Value | Definition in code |
|---|---|---|
| α (topology) | **0.25** | `0.25 * topo_score` |
| β (resource pressure) | **0.20** | `0.20 * min(cpu_pressure, 1.0)` |
| γ (business priority) | **0.45** | `0.45 * (static_priority / 5.0)` |
| δ (latency pressure) | **0.10** | `0.10 * latency_pressure` |

Sums to 1.00, i.e. a convex combination as stated.

- `cpu_pressure = 0.7·u_pred + 0.3·u_cur` (`arm.py:326`); utilization values are normalized
  to [0,1] by `_normalize_ratio`, and default to 0.0 when missing (`arm.py:77-86`).
- `t_i`: `topo_score` = min–max normalization of
  `0.65·in_degree_strength + 0.35·out_degree_strength` over the learned adjacency
  (`arm.py:149-209`). Matrix:
  `model_states/AdapGLA_boutique/AdapGLA_boutique/best_adj_mx.npy`. Falls back to 0.5 when
  absent.
- `b_i` (static priority, larger = more important), `arm.py:24-35`:

  | Service | b_i | Service | b_i |
  |---|---|---|---|
  | frontend | 5 | recommendationservice | 3 |
  | checkoutservice | 5 | shippingservice | 3 |
  | paymentservice | 5 | adservice | 2 |
  | cartservice | 4 | currencyservice | 2 |
  | productcatalogservice | 4 | emailservice | 1 |

- `ℓ_i` = `min(max(latency/SLO, 0), 2) / 2`, and **0.0 whenever `slo_latency` is unset**
  (`arm.py:327-330`). The reported runs do not pass `slo_latency`, so the δ term is
  inactive: effectively `w_i = 0.25·t_i + 0.20·û_i + 0.45·b_i`.

### Performance floor — Eq. (3)

`q_i = max(min_i, ⌈p_i · û_i / τ⌉)` (`arm.py:212-222, 463-477`).

| Parameter | Value | Notes |
|---|---|---|
| τ (`performance_cpu_threshold`) | **0.750** | Passed at `predict_scale.py:514`; `arm.py` defaults to 0.70. See deviation D3. |
| `guarantee_threshold` | **0.750** | `predict_scale.py:496`. Equal to τ, so the two floors collapse to one at run time. |
| `min_i` | **1** for all services | `arm.py:37-48`; overridden by the global `--min_replicas` |
| û_i | predicted CPU utilization, falling back to current | `arm.py:460-462` |
| r_i (per-pod CPU request) | **200 mCores** | `arm.py:16-21`; see the open item in §3 |
| Donor floor h_i | `max(min_i, min(c_i, q_i))` | `arm.py:477` |

### SDP / predictor

| Parameter | Value |
|---|---|
| Model | `AdapGLA` (adaptive-graph spatiotemporal GNN; method cited in the paper) |
| Input window | 157 monitoring samples (paper §IV.B); set via `--history_points` |
| Optimizer / LR / seed | Adam, 1e-4, weight_decay 1e-4, seed 2021 (`config/train_config.yaml`) |
| Scheduler | CosineAnnealingLR, `T_max=20`, `eta_min=5e-5` |
| Scaler | `StandardScaler` |
| Full hyper-parameters | `config/train_config.yaml`, `config/train_dataset_speed_gpu.yaml`, `config/data_split.yaml` |

---

## 6. Verifying that reclamation actually fires

`Adaptive_Resource_Manager` returns its full decision record as `last_report`
(`arm.py:679`), which `predict_scale.py` prints as JSON on every cycle where the quota
binds. That record is the evidence for §III-C2 of the paper:

```bash
# Cycles on which each stage executed, per run
grep -c '"lazy_squeeze_needed": true' runs/qarm_7125_r1.log   # priority squeeze entered
grep -c 'QUOTA EXCEEDED' runs/qarm_7125_r1.log                # scarcity detector fired
python - <<'PY'
import re, json
txt = open('runs/qarm_7125_r1.log').read()
squeeze = txt.count('"action": "squeeze_low_priority_donor"')
reclaim = txt.count('"action": "reclaim_from_redundant"')
floors  = txt.count('"action": "allocate_performance_floor"')
growth  = txt.count('"action": "allocate_growth"')
unmet   = txt.count('"unmet_replicas"')
print(f"squeeze_events={squeeze} natural_reclaims={reclaim} "
      f"floor_grants={floors} growth_grants={growth} unmet_deficit={unmet}")
PY
```

Report `squeeze_events > 0` counts alongside every table cell; they are what distinguish
the regimes in which Q-ARM coordinated from the regimes in which it merely passed the
prediction through.

---

## 7. Metrics and analysis

| Metric | Source |
|---|---|
| Mean / weighted-mean / p95 / p99 latency, error rate, goodput | Locust output + `istio_request_duration_milliseconds_*`, `istio_requests_total` via `metrics_fetch_boutique.py`; aggregated by `calculate.py` |
| CPU core·minutes, mean pod count | `container_cpu_usage_seconds_total`, `container_spec_cpu_period` (`metrics_fetch_boutique.py`; query templates in `SETUP.md` §V.2) |
| Scaling actions | deployment-spec diffs emitted by `apply_scale_plan()` and `print_scale_summary()` (`predict_scale.py`) |
| Graph-similarity analysis | `similarity.py` |

```bash
python calculate.py            # aggregates the run logs into the paper's tables
python data_process_hpa.py     # HPA-run slicing
```

---

## 8. Known deviations between this artifact and the paper

Listed so reviewers and future readers can tell which claims the code supports. Each item
is an action for the revision, not a claim that the paper is unreproducible.

| # | Deviation | Where |
|---|---|---|
| **D1** | Scarcity-triggered execution acceleration is not implemented. No code sets or shortens a scale-down stabilization window, and no `HorizontalPodAutoscaler` object is written. Quota is released as soon as `Deployment.spec.replicas` is patched. | `k8sop.py`, `predict_scale.py` |
| **D2** | The paper's Algorithm 1 donor rule differs from the implementation. The pseudocode selects `Donors ← {i | f_i > h_i}` after self-adjustment; at that point `f_i = min(c_i, q_i) = h_i` identically, so the set is provably empty. The code selects on the **pre-reclaim** allocation `c_i > h_i` over *all three* service classes (`arm.py:562-564`) and squeezes by `final_replicas − h_i` (`arm.py:571-572`). Corrected pseudocode: select on `c_i > h_i`, squeeze `f_i − h_i`, loop over all services. | `arm.py:559-590` |
| **D3** | τ is hard-coded to **0.750**, while Table I reports τ = 0.7 (6825), 0.8 (7125), 0.7 (7425), and `arm.py`'s default is 0.70. τ is not exposed as a CLI flag, so the Table III sweep cannot be reproduced from this snapshot. | `predict_scale.py:514` |
| **D4** | The PD-only branch is itself quota-aware and priority-ordered (shrink first, then grant scale-ups in descending `FIXED_PRIORITY`, `predict_scale.py:522-584`). It is not the "submit predictions directly without coordination" baseline described in §IV.B. Confirm which branch produced the SDP-only rows and align the description. | `predict_scale.py:522-584` |
| **D5** | CPU requests only. Memory is fetched (`metrics_fetch_*.py`) but never enters the pool, the floors, or the quota check, matching the paper's stated limitation. | `arm.py` |
| **D6** | `min_i` is applied as a single global value from `--min_replicas`, not per service as §III-A states; the per-service `MIN_REPLICA` dict is bypassed at the call site. | `predict_scale.py:495` |
| **D7** | Control period is 30 s here; §III-E of the paper says "default 15 s". | `predict_scale.py` |

---

## 9. Reproducibility notes

- The `ResourceQuota` object in §3 is the paper's central constraint and must be applied
  before any Q-ARM run; without it the namespace is unbounded and Q-ARM never fires.
- Per-run logs (`runs/*.log`) are the raw evidence for §6 and for the scaling-action counts
  in Table II. They are produced by the commands in §4 and are not part of this snapshot.
- Sidecar accounting: quota arithmetic must include `istio-proxy` requests, otherwise the
  ceiling in §3 does not correspond to the pod counts reported in the paper.

## Contact

Questions about the Q-ARM realization layer: open an issue in this repository.

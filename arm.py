import math
import os

try:
    import torch
except ImportError:  # pragma: no cover - torch is optional for ARM inputs.
    torch = None

try:
    import numpy as np
except ImportError:  # pragma: no cover - numpy is optional for ARM inputs.
    np = None


# CPU request per pod, in millicores.
FIXED_CPU_REQUESTS_MILLICORES = {
    "adservice": 200, "cartservice": 200, "checkoutservice": 200,
    "currencyservice": 200, "emailservice": 200, "frontend": 200,
    "paymentservice": 200, "productcatalogservice": 200,
    "recommendationservice": 200, "shippingservice": 200,
}

# Larger number means higher business priority.
FIXED_PRIORITY = {
    "frontend": 5,
    "checkoutservice": 5,
    "paymentservice": 5,
    "cartservice": 4,
    "productcatalogservice": 4,
    "recommendationservice": 3,
    "shippingservice": 3,
    "adservice": 2,
    "currencyservice": 2,
    "emailservice": 1,
}

MIN_REPLICA = {
    "frontend": 1,
    "checkoutservice": 1,
    "paymentservice": 1,
    "cartservice": 1,
    "productcatalogservice": 1,
    "recommendationservice": 1,
    "shippingservice": 1,
    "adservice": 1,
    "currencyservice": 1,
    "emailservice": 1,
}

SERVICE_ORDER = tuple(FIXED_CPU_REQUESTS_MILLICORES.keys())
DEFAULT_ADJACENCY_MATRIX_PATH = os.path.join(
    os.path.dirname(os.path.abspath(__file__)),
    "model_states",
    "AdapGLA_boutique",
    "AdapGLA_boutique",
    "best_adj_mx.npy",
)


def _to_scalar(value):
    """Convert tensors, numpy scalars and numeric strings to float."""
    if torch is not None and isinstance(value, torch.Tensor):
        value = value.item() if value.numel() == 1 else value.squeeze().tolist()
    if np is not None and isinstance(value, np.generic):
        return float(value)
    if np is not None and isinstance(value, np.ndarray):
        value = value.reshape(-1)[0]
    if isinstance(value, (list, tuple)):
        value = value[0]
    return float(value)


def _to_replicas(value):
    return max(0, int(round(_to_scalar(value))))


def _normalize_ratio(value, default=0.0):
    if value is None:
        return default
    try:
        value = _to_scalar(value)
    except (TypeError, ValueError):
        return default
    if not math.isfinite(value):
        return default
    return value / 100.0 if value > 1 else value


def _service_metadata(microservices_data, service):
    default = {
        "cpu_request_per_pod": FIXED_CPU_REQUESTS_MILLICORES.get(service, 200),
        "priority": FIXED_PRIORITY.get(service, 3),
        "min_replicas": MIN_REPLICA.get(service, 1),
        "guarantee_threshold": 0.70,
        "predicted_cpu_utilization": None,
        "current_cpu_utilization": None,
        "current_latency": None,
        "slo_latency": None,
    }

    if microservices_data is None:
        return default

    if isinstance(microservices_data, dict):
        raw = microservices_data.get(service, {})
    else:
        raw = next((item for item in microservices_data if item.get("name") == service), {})

    metadata = default.copy()
    metadata["cpu_request_per_pod"] = raw.get(
        "cpu_request_per_pod",
        raw.get("cpu_request_millicores", default["cpu_request_per_pod"]),
    )
    metadata["priority"] = raw.get("priority", default["priority"])
    metadata["min_replicas"] = raw.get("min_replicas", default["min_replicas"])
    metadata["guarantee_threshold"] = raw.get(
        "guarantee_threshold",
        raw.get("resource_guarantee", default["guarantee_threshold"]),
    )
    metadata["predicted_cpu_utilization"] = raw.get(
        "predicted_cpu_utilization",
        raw.get("predicted_cpu_usage_rate", raw.get("u_predict", None)),
    )
    metadata["current_cpu_utilization"] = raw.get(
        "current_cpu_utilization",
        raw.get("current_cpu_usage_rate", raw.get("u_current", None)),
    )
    metadata["current_latency"] = raw.get("current_latency", default["current_latency"])
    metadata["slo_latency"] = raw.get("slo_latency", default["slo_latency"])
    return metadata


def _load_adjacency_matrix(adjacency_matrix=None, adjacency_matrix_path=None):
    if adjacency_matrix is not None:
        if torch is not None and isinstance(adjacency_matrix, torch.Tensor):
            return adjacency_matrix.detach().cpu().numpy()
        if np is not None and isinstance(adjacency_matrix, np.ndarray):
            return adjacency_matrix
        return adjacency_matrix

    if adjacency_matrix_path is None:
        adjacency_matrix_path = DEFAULT_ADJACENCY_MATRIX_PATH

    if np is None or not os.path.exists(adjacency_matrix_path):
        return None
    return np.load(adjacency_matrix_path)


def _adjacency_scores(adjacency_matrix=None, adjacency_matrix_path=None, service_names=None):
    matrix = _load_adjacency_matrix(adjacency_matrix, adjacency_matrix_path)
    service_names = tuple(service_names or SERVICE_ORDER)

    if matrix is None:
        return service_names, None
    if np is None:
        raise ImportError("numpy is required to use adjacency-matrix topology scores")

    matrix = np.asarray(matrix, dtype=float)
    if matrix.ndim > 2:
        matrix = np.squeeze(matrix)
    if matrix.ndim != 2:
        raise ValueError(f"adjacency_matrix must be 2D after squeeze, got shape={matrix.shape}")
    if matrix.shape != (len(service_names), len(service_names)):
        raise ValueError(
            f"adjacency_matrix shape {matrix.shape} does not match service count {len(service_names)}"
        )

    matrix = np.maximum(matrix, 0.0)
    incoming = matrix.sum(axis=0)
    outgoing = matrix.sum(axis=1)
    return service_names, 0.65 * incoming + 0.35 * outgoing


def _priority_from_rank(rank, total):
    if total <= 1:
        return 5
    return max(1, min(5, 5 - int(rank * 5 / total)))


def derive_priority_map_from_adj_matrix(adjacency_matrix=None, adjacency_matrix_path=None, service_names=None):
    """Derive service priority from a learned adjacency matrix.

    The score combines incoming and outgoing edge strength. Higher score means
    more important. The score is then discretized to a 1~5 priority scale.
    """
    service_names, scores = _adjacency_scores(adjacency_matrix, adjacency_matrix_path, service_names)
    if scores is None:
        return {service: FIXED_PRIORITY.get(service, 3) for service in service_names}
    order = np.argsort(-scores)

    priority_map = {}
    for rank, index in enumerate(order):
        priority_map[service_names[index]] = _priority_from_rank(rank, len(service_names))
    return priority_map


def derive_topology_score_from_adj_matrix(adjacency_matrix=None, adjacency_matrix_path=None, service_names=None):
    """Derive normalized topology scores in [0, 1] from an adjacency matrix."""
    service_names, scores = _adjacency_scores(adjacency_matrix, adjacency_matrix_path, service_names)
    if scores is None:
        return {service: 0.5 for service in service_names}

    min_score = float(scores.min())
    max_score = float(scores.max())
    if max_score - min_score <= 1e-12:
        return {service: 0.5 for service in service_names}

    normalized = (scores - min_score) / (max_score - min_score)
    return {service_names[index]: float(normalized[index]) for index in range(len(service_names))}


def _replicas_for_cpu_threshold(predicted, utilization, threshold, min_replicas):
    """
    Estimate replicas needed to keep CPU utilization under a threshold.
    CPU request cancels out: replicas * request * util / (request * threshold).
    """
    if utilization is None:
        return max(min_replicas, predicted)

    threshold = max(0.01, _normalize_ratio(threshold, default=0.70))
    utilization = max(0.0, _normalize_ratio(utilization))
    return max(min_replicas, int(math.ceil(predicted * utilization / threshold)))


def _guaranteed_replicas(predicted, guarantee, utilization, min_replicas):
    return _replicas_for_cpu_threshold(predicted, utilization, guarantee, min_replicas)


def classify_microservices(microservices_data, predicted_resources, current_resources):
    if not isinstance(predicted_resources, dict):
        raise TypeError("predicted_resources must be dict {service: replicas}")
    if not isinstance(current_resources, dict):
        raise TypeError("current_resources must be dict {service: replicas}")

    services = list(dict.fromkeys(list(current_resources.keys()) + list(predicted_resources.keys())))
    total_alloc_cpu = 0.0
    records = []

    for service in services:
        metadata = _service_metadata(microservices_data, service)
        cpu_per_pod = float(metadata["cpu_request_per_pod"])
        current = _to_replicas(current_resources.get(service, 0))
        predicted = _to_replicas(predicted_resources.get(service, current))
        min_replicas = max(1, _to_replicas(metadata["min_replicas"]))
        control_utilization = metadata["predicted_cpu_utilization"]
        if control_utilization is None:
            control_utilization = metadata["current_cpu_utilization"]
        guaranteed = _guaranteed_replicas(
            predicted=predicted,
            guarantee=metadata["guarantee_threshold"],
            utilization=control_utilization,
            min_replicas=min_replicas,
        )
        qos_target = max(min_replicas, min(predicted, guaranteed))
        desired_target = max(min_replicas, predicted)
        alloc_cpu = current * cpu_per_pod
        qos_cpu = qos_target * cpu_per_pod
        desired_cpu = desired_target * cpu_per_pod
        total_alloc_cpu += alloc_cpu

        if current > desired_target:
            state = "over"
            excess_replicas = current - desired_target
            deficit_replicas = 0
        elif current < desired_target:
            state = "under"
            excess_replicas = 0
            deficit_replicas = desired_target - current
        else:
            state = "self_sufficient"
            excess_replicas = 0
            deficit_replicas = 0

        qos_deficit_replicas = max(0, qos_target - current)
        desired_deficit_replicas = max(0, desired_target - max(current, qos_target))
        sacrifice_capacity_replicas = max(0, current - qos_target)

        records.append({
            "name": service,
            "state": state,
            "current": current,
            "predicted": predicted,
            "target": desired_target,
            "qos_target": qos_target,
            "cpu_request_per_pod": cpu_per_pod,
            "priority": int(metadata["priority"]),
            "min_replicas": min_replicas,
            "alloc_cpu": alloc_cpu,
            "target_cpu": desired_cpu,
            "qos_cpu": qos_cpu,
            "excess_replicas": excess_replicas,
            "excess_cpu": excess_replicas * cpu_per_pod,
            "deficit_replicas": deficit_replicas,
            "deficit_cpu": deficit_replicas * cpu_per_pod,
            "qos_deficit_replicas": qos_deficit_replicas,
            "qos_deficit_cpu": qos_deficit_replicas * cpu_per_pod,
            "desired_deficit_replicas": desired_deficit_replicas,
            "desired_deficit_cpu": desired_deficit_replicas * cpu_per_pod,
            "sacrifice_capacity_replicas": sacrifice_capacity_replicas,
            "sacrifice_capacity_cpu": sacrifice_capacity_replicas * cpu_per_pod,
        })

    for record in records:
        record["resource_share"] = record["alloc_cpu"] / total_alloc_cpu if total_alloc_cpu > 0 else 0.0

    return records


def _ceil_replicas_for_cpu_threshold(predicted_replicas, utilization,
                                     performance_cpu_threshold, min_replicas):
    """CPU-threshold floor used by ARM when the cluster is resource-tight."""
    return _replicas_for_cpu_threshold(
        predicted_replicas,
        utilization,
        performance_cpu_threshold,
        min_replicas,
    )


def _composite_priority(metadata, topo_score, predicted_cpu_utilization=None,
                        current_cpu_utilization=None,
                        current_latency=None, slo_latency=None):
    static_priority = float(max(1, min(5, int(metadata["priority"]))))
    predicted_pressure = _normalize_ratio(predicted_cpu_utilization, default=0.0)
    current_pressure = _normalize_ratio(current_cpu_utilization, default=predicted_pressure)
    cpu_pressure = 0.7 * predicted_pressure + 0.3 * current_pressure
    if current_latency is not None and slo_latency:
        latency_pressure = min(max(_to_scalar(current_latency) / max(_to_scalar(slo_latency), 1e-6), 0.0), 2.0) / 2.0
    else:
        latency_pressure = 0.0
    return (
        0.45 * (static_priority / 5.0) +
        0.25 * float(topo_score) +
        0.20 * min(cpu_pressure, 1.0) +
        0.10 * latency_pressure
    )


def _topology_score_map(adjacency_matrix, adjacency_matrix_path, service_names):
    if adjacency_matrix is None and adjacency_matrix_path is None and service_names != SERVICE_ORDER:
        return {service: 0.5 for service in service_names}

    if adjacency_matrix is None and adjacency_matrix_path is None:
        adjacency_matrix_path = DEFAULT_ADJACENCY_MATRIX_PATH

    return derive_topology_score_from_adj_matrix(
        adjacency_matrix=adjacency_matrix,
        adjacency_matrix_path=adjacency_matrix_path,
        service_names=service_names,
    )


def _target_gap_pods(svc, final_replicas, target_key):
    return max(0, int(svc[target_key]) - int(final_replicas[svc["name"]]))


def _target_gap_cpu(services, final_replicas, target_key):
    return sum(
        _target_gap_pods(svc, final_replicas, target_key) * svc["cpu_per_pod"]
        for svc in services
    )


def _grant_replicas(svc, requested_pods, public_pool_cpu, final_replicas,
                    exchange_report, stage, action):
    if requested_pods <= 0:
        return public_pool_cpu, 0

    grant_pods = min(requested_pods, int(public_pool_cpu // svc["cpu_per_pod"]))
    if grant_pods > 0:
        final_replicas[svc["name"]] += grant_pods
        public_pool_cpu -= grant_pods * svc["cpu_per_pod"]

    exchange_report["allocated_to"].append({
        "name": svc["name"],
        "requested_replicas": requested_pods,
        "granted_replicas": grant_pods,
        "cpu_request_per_pod": svc["cpu_per_pod"],
        "priority_score": svc["score"],
        "stage": stage,
    })
    if grant_pods > 0:
        exchange_report["public_pool_events"].append({
            "action": action,
            "to": svc["name"],
            "cpu": grant_pods * svc["cpu_per_pod"],
            "public_pool_left": public_pool_cpu,
        })

    return public_pool_cpu, grant_pods


def Adaptive_Resource_Manager(
    microservices_data,
    predicted_resources,
    current_resources,
    adjacency_matrix=None,
    adjacency_matrix_path=None,
    service_names=None,
    performance_cpu_threshold=0.70,
    system_state="tight",
    extra_available_cpu=0.0,
):
    """Cost-aware ARM scheduler for resource-tight K8S states.

    The policy is shrink-first and lazy-squeeze:
      1. Reclaim naturally redundant replicas into a public CPU pool.
      2. Check whether predicted scale-up services already meet their
         performance floor, or can reach it with the public pool.
      3. Squeeze self-sufficient/redundant donors only when the public pool
         cannot cover the floor gap.
      4. After floors are handled, allocate leftover whole-pod CPU to original
         deficit services by composite priority until they reach desired.
    """
    if not isinstance(predicted_resources, dict):
        raise TypeError("predicted_resources must be dict {service: replicas}")
    if not isinstance(current_resources, dict):
        raise TypeError("current_resources must be dict {service: replicas}")

    service_names = tuple(service_names or sorted(set(current_resources) | set(predicted_resources)))
    topo_score_map = _topology_score_map(adjacency_matrix, adjacency_matrix_path, service_names)

    final_replicas = {service: max(0, _to_replicas(current_resources.get(service, 0))) for service in service_names}
    redundant_list = []
    deficit_list = []
    sufficient_list = []
    priority_scores = {}
    exchange_report = {
        "system_state": system_state,
        "performance_cpu_threshold": _normalize_ratio(performance_cpu_threshold, default=0.70),
        "extra_available_cpu": float(extra_available_cpu or 0.0),
        "reclaimed_from": [],
        "allocated_to": [],
        "squeezed_from": [],
        "unmet_deficit": [],
        "public_pool_events": [],
        "public_pool_cpu": 0.0,
        "public_pool_initial_cpu": 0.0,
        "floor_need_cpu": 0.0,
        "floor_need_after_squeeze_cpu": 0.0,
        "floor_satisfied_by_current": [],
        "floor_candidates": [],
        "natural_pool_can_cover_floor": False,
        "lazy_squeeze_needed": False,
        "growth_candidates": [],
        "growth_skipped_reason": "",
        "leftover_cpu": 0.0,
        "fragment_leftover_cpu": 0.0,
        "topology_score_map": topo_score_map,
        "priority_scores": priority_scores,
        "classification": {},
    }

    for service in service_names:
        metadata = _service_metadata(microservices_data, service)
        cpu_per_pod = float(metadata["cpu_request_per_pod"])
        min_replicas = max(1, _to_replicas(metadata["min_replicas"]))
        current = final_replicas[service]
        predicted = max(min_replicas, _to_replicas(predicted_resources.get(service, current)))
        control_utilization = metadata.get("predicted_cpu_utilization")
        if control_utilization is None:
            control_utilization = metadata.get("current_cpu_utilization")
        perf_floor = _ceil_replicas_for_cpu_threshold(
            predicted_replicas=predicted,
            utilization=control_utilization,
            performance_cpu_threshold=performance_cpu_threshold,
            min_replicas=min_replicas,
        )
        guaranteed = max(perf_floor, _guaranteed_replicas(
            predicted=predicted,
            guarantee=metadata.get("guarantee_threshold", 0.70),
            utilization=control_utilization,
            min_replicas=min_replicas,
        ))
        qos_target = max(min_replicas, guaranteed)
        desired_target = max(predicted, qos_target)
        donor_floor = max(min_replicas, min(current, qos_target))

        topo_score = float(topo_score_map.get(service, 0.5))
        priority_scores[service] = _composite_priority(
            metadata,
            topo_score,
            predicted_cpu_utilization=metadata.get("predicted_cpu_utilization"),
            current_cpu_utilization=metadata.get("current_cpu_utilization"),
            current_latency=metadata.get("current_latency"),
            slo_latency=metadata.get("slo_latency"),
        )

        svc_info = {
            "name": service,
            "cpu_per_pod": cpu_per_pod,
            "current": current,
            "predicted": predicted,
            "qos_target": qos_target,
            "desired_target": desired_target,
            "donor_floor": donor_floor,
            "performance_floor": perf_floor,
            "score": priority_scores[service],
            "min_replicas": min_replicas,
            "predicted_cpu_utilization": metadata.get("predicted_cpu_utilization"),
            "current_cpu_utilization": metadata.get("current_cpu_utilization"),
        }

        if predicted < current:
            state = "redundant"
            redundant_list.append(svc_info)
        elif predicted > current:
            state = "deficit"
            deficit_list.append(svc_info)
        else:
            state = "self_sufficient"
            sufficient_list.append(svc_info)
        svc_info["state"] = state
        exchange_report["classification"][service] = state

    public_pool_cpu = float(extra_available_cpu or 0.0)

    for svc in redundant_list:
        reclaim_target = max(svc["min_replicas"], min(svc["current"], max(svc["predicted"], svc["donor_floor"])))
        excess_pods = max(0, svc["current"] - reclaim_target)
        public_pool_cpu += excess_pods * svc["cpu_per_pod"]
        final_replicas[svc["name"]] = svc["current"] - excess_pods
        if excess_pods > 0:
            exchange_report["reclaimed_from"].append({
                "name": svc["name"],
                "released_replicas": excess_pods,
                "released_cpu": excess_pods * svc["cpu_per_pod"],
                "target_after_reclaim": final_replicas[svc["name"]],
                "priority_score": svc["score"],
            })
            exchange_report["public_pool_events"].append({
                "action": "reclaim_from_redundant",
                "from": svc["name"],
                "cpu": excess_pods * svc["cpu_per_pod"],
                "public_pool_left": public_pool_cpu,
            })
    for svc in deficit_list:
        if svc["current"] > svc["qos_target"]:
            release = svc["current"] - svc["qos_target"]
            final_replicas[svc["name"]] = svc["qos_target"]
            public_pool_cpu += release * svc["cpu_per_pod"]
            # 记录到回收日志，方便追踪
            exchange_report["reclaimed_from"].append({
                "name": svc["name"],
                "released_replicas": release,
                "released_cpu": release * svc["cpu_per_pod"],
                "target_after_self_adjust": svc["qos_target"],
                "priority_score": svc["score"],
            })
            # 同步更新内存中的 current，后续流程基于新值
            svc["current"] = svc["qos_target"]
            
    exchange_report["public_pool_initial_cpu"] = public_pool_cpu

    floor_need_cpu = _target_gap_cpu(deficit_list, final_replicas, "qos_target")
    exchange_report["floor_need_cpu"] = floor_need_cpu
    exchange_report["natural_pool_can_cover_floor"] = public_pool_cpu >= floor_need_cpu

    if public_pool_cpu < floor_need_cpu:
        exchange_report["lazy_squeeze_needed"] = True
        # 扩展捐献者池：所有服务，只要当前副本 > donor_floor 即可被挤压
        all_services = redundant_list + sufficient_list + deficit_list
        potential_donors = [svc for svc in all_services 
                            if svc["current"] > svc["donor_floor"]]
        potential_donors.sort(key=lambda item: item["score"])   # 低分优先被挤压

        for donor in potential_donors:
            if public_pool_cpu >= floor_need_cpu:
                break

            current_set = final_replicas[donor["name"]]
            squeezable_pods = max(0, current_set - donor["donor_floor"])

            if squeezable_pods > 0:
                final_replicas[donor["name"]] -= squeezable_pods
                public_pool_cpu += squeezable_pods * donor["cpu_per_pod"]
                event = {
                    "name": donor["name"],
                    "released_replicas": squeezable_pods,
                    "released_cpu": squeezable_pods * donor["cpu_per_pod"],
                    "target_after_squeeze": final_replicas[donor["name"]],
                    "priority_score": donor["score"],
                }
                exchange_report["squeezed_from"].append(event)
                exchange_report["public_pool_events"].append({
                    "action": "squeeze_low_priority_donor",
                    "from": donor["name"],
                    "cpu": squeezable_pods * donor["cpu_per_pod"],
                    "public_pool_left": public_pool_cpu,
                })

    floor_need_after_squeeze_cpu = _target_gap_cpu(deficit_list, final_replicas, "qos_target")
    exchange_report["floor_need_after_squeeze_cpu"] = floor_need_after_squeeze_cpu

    floor_candidates = [
        svc for svc in deficit_list
        if _target_gap_pods(svc, final_replicas, "qos_target") > 0
    ]
    floor_candidates.sort(key=lambda item: item["score"], reverse=True)
    exchange_report["floor_candidates"] = [svc["name"] for svc in floor_candidates]
    exchange_report["floor_satisfied_by_current"] = [
        svc["name"] for svc in deficit_list
        if _target_gap_pods(svc, final_replicas, "qos_target") == 0
    ]

    if public_pool_cpu >= floor_need_after_squeeze_cpu:
        for svc in floor_candidates:
            pods_needed = _target_gap_pods(svc, final_replicas, "qos_target")
            public_pool_cpu, granted = _grant_replicas(
                svc,
                pods_needed,
                public_pool_cpu,
                final_replicas,
                exchange_report,
                stage="performance_floor",
                action="allocate_performance_floor",
            )
            svc["current"] = final_replicas[svc["name"]]

        # 收集本轮被压缩过的服务（包括自我调整和挤压）
        compressed_services = set()
        for entry in exchange_report["reclaimed_from"]:
            compressed_services.add(entry["name"])
        for entry in exchange_report["squeezed_from"]:
            compressed_services.add(entry["name"])

        growth_candidates = [
            svc for svc in deficit_list
            if _target_gap_pods(svc, final_replicas, "desired_target") > 0
        ]
        # 排序规则：未被压缩的优先，再按原优先级降序（分数高者先）
        growth_candidates.sort(key=lambda item: (item["name"] in compressed_services, -item["score"]))
        exchange_report["growth_candidates"] = [svc["name"] for svc in growth_candidates]

        # Only original deficit services compete for desired growth. Donors
        # squeezed in this round are not immediately scaled back, which avoids
        # churny shrink-then-grow plans in a single control loop.
        for svc in growth_candidates:
            ideal_gap = _target_gap_pods(svc, final_replicas, "desired_target")
            public_pool_cpu, granted = _grant_replicas(
                svc,
                ideal_gap,
                public_pool_cpu,
                final_replicas,
                exchange_report,
                stage="priority_growth",
                action="allocate_growth",
            )
            svc["current"] = final_replicas[svc["name"]]
    else:
        exchange_report["growth_skipped_reason"] = "performance_floor_unmet"
        for svc in floor_candidates:
            pods_needed = _target_gap_pods(svc, final_replicas, "qos_target")
            public_pool_cpu, grant_pods = _grant_replicas(
                svc,
                pods_needed,
                public_pool_cpu,
                final_replicas,
                exchange_report,
                stage="best_effort_performance_floor",
                action="allocate_best_effort_floor",
            )
            svc["current"] = final_replicas[svc["name"]]
            if grant_pods < pods_needed:
                exchange_report["unmet_deficit"].append({
                    "name": svc["name"],
                    "unmet_replicas": pods_needed - grant_pods,
                    "unmet_cpu": (pods_needed - grant_pods) * svc["cpu_per_pod"],
                    "priority_score": svc["score"],
                })

    exchange_report["public_pool_cpu"] = public_pool_cpu
    exchange_report["leftover_cpu"] = public_pool_cpu
    exchange_report["fragment_leftover_cpu"] = public_pool_cpu
    exchange_report["final_replicas"] = final_replicas.copy()
    exchange_report["redundant_list"] = redundant_list
    exchange_report["deficit_list"] = deficit_list
    exchange_report["sufficient_list"] = sufficient_list
    Adaptive_Resource_Manager.last_report = exchange_report
    return final_replicas

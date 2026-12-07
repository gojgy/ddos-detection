"""Проверка Parquet и статистика записей."""

from collections import Counter, defaultdict
from datetime import datetime, timezone
from math import sqrt
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq


INPUTS = (
    "ts", "src_ip", "method", "path", "query", "http_version",
    "user_agent", "referer", "request_body_len", "status_code", "response_bytes",
)
LABELS = ("is_attack", "attack_type")
ATTACKS = ("hoic", "cache_busting", "low_rate_botnet")
KIND_CODES = {kind: i for i, kind in enumerate(("normal", *ATTACKS))}


def _check_schema(schema, test):
    expected = INPUTS + LABELS if test else INPUTS
    if len(schema.names) != len(expected) or set(schema.names) != set(expected):
        raise ValueError(f"Неверные столбцы: {schema.names}")
    if not pa.types.is_float64(schema.field("ts").type):
        raise ValueError("Для ts требуется float64")
    for name in expected:
        dtype = schema.field(name).type
        if name == "ts":
            continue
        if name in ("request_body_len", "status_code", "response_bytes", "is_attack"):
            valid = pa.types.is_integer(dtype) or (name == "is_attack" and pa.types.is_boolean(dtype))
        else:
            valid = pa.types.is_string(dtype) or pa.types.is_large_string(dtype)
        if not valid:
            raise ValueError(f"Неверный тип {name}: {dtype}")


def _utc(ts):
    return datetime.fromtimestamp(ts, timezone.utc).isoformat()


def _overlap(normal_seconds, normal_minutes, attack_seconds):
    attack_minutes = {second // 60 for second in attack_seconds}
    return {
        "normal_same_second": sum(normal_seconds[second] for second in attack_seconds),
        "normal_same_minute": sum(normal_minutes[minute] for minute in attack_minutes),
    }


def _check_mix(kind, seconds, order):
    """Два свойства случайной перестановки при заданном числе меток в секунде."""
    transitions = pairs = mixed = interleaved = total_pairs = 0
    expected_transitions = transition_variance = pair_variance = 0.0
    code = KIND_CODES[kind]
    for second in sorted(seconds):
        labels = [v for v in order[second] if v in (0, code)]
        n_normal = labels.count(0)
        if not n_normal:
            continue
        mixed += 1
        n = len(labels)
        product = n_normal * (n - n_normal)
        total_pairs += product
        changes = sum(a != b for a, b in zip(labels, labels[1:]))
        transitions += changes
        interleaved += changes > 1
        expected_transitions += 2 * product / n
        transition_variance += 2 * product * (2 * product - n) / (n * n * (n - 1))
        pair_variance += product * (n + 1) / 12
        preceding = 0
        for value in labels:
            if value == 0:
                preceding += 1
            else:
                pairs += preceding
    if not mixed:
        raise ValueError(f"{kind}: ни одна секунда атаки не содержит фона")
    if (expected_transitions - transitions > 5 * sqrt(transition_variance)
            or abs(pairs - total_pairs / 2) > 5 * sqrt(pair_variance)):
        raise ValueError(f"{kind}: порядок меток внутри секунд отличается от случайного")
    return {
        "mixed_seconds": mixed, "seconds_with_at_least_two_transitions": interleaved,
        "label_transitions": transitions, "expected_label_transitions": expected_transitions,
        "fraction_normal_before_attack": pairs / total_pairs, "passed": True,
    }


def _low_rate_report(times_by_ip, normal_seconds, window):
    first = min(times[0] for times in times_by_ip.values())
    last = max(times[-1] for times in times_by_ip.values())
    start, duration = window if window is not None else (first, last - first + 1)
    if not start <= first <= last < start + duration:
        raise ValueError("Записи low_rate_botnet выходят за границы окна")
    normal = sum(n for ts, n in normal_seconds.items() if start <= ts < start + duration)
    requests = sum(len(times) for times in times_by_ip.values())
    if not normal or (window is not None and not 0.25 <= requests / normal <= 0.35):
        raise ValueError(f"В окне low_rate_botnet {requests} записей атаки на {normal} фоновых")
    cvs = []
    max_per_second = 0
    for address, times in times_by_ip.items():
        intervals = np.diff(times)
        if len(intervals) < 2 or times[-1] == times[0]:
            raise ValueError(f"Недостаточно данных для оценки CV у {address}")
        max_per_second = max(max_per_second, max(Counter(times).values()))
        cv = float(np.std(intervals) / np.mean(intervals))
        if cv < 1:
            raise ValueError(f"CV интервалов low_rate_botnet у {address} равен {cv}")
        cvs.append(cv)
    return {
        "start_utc": _utc(start), "duration_seconds": duration, "normal_rows": normal,
        "attack_rows": requests, "normal_rps": normal / duration, "attack_rps": requests / duration,
        "attack_to_normal_ratio": requests / normal, "unique_ips": len(times_by_ip),
        "max_requests_per_ip_per_second": max_per_second,
        "interval_cv_per_ip": {"min": min(cvs), "median": float(np.median(cvs)), "max": max(cvs)},
    }


def _verify_split(path, test, expected_normal, previous_end, low_rate_window):
    counts = Counter()
    ips = defaultdict(set)
    normal_seconds = Counter()
    attack_seconds = defaultdict(set)
    order = defaultdict(bytearray)
    low_rate_times = defaultdict(list)
    fractional_ts = 0
    response_nulls = {"status_code": 0, "response_bytes": 0}
    attack_response_nulls = dict.fromkeys(response_nulls, 0)
    normal_start, normal_end = float("inf"), float("-inf")
    first, last = None, None
    with pq.ParquetFile(path) as source:
        _check_schema(source.schema_arrow, test)
        for batch in source.iter_batches(batch_size=32768):
            batch.validate(full=True)
            if not batch.num_rows:
                continue
            ts = batch["ts"].to_numpy()
            if not np.all(np.isfinite(ts)) or np.any(ts[1:] < ts[:-1]):
                raise ValueError(f"{path}: неверная метка времени или нарушен порядок")
            fractional_ts += int(np.count_nonzero(ts != np.floor(ts)))
            for name in response_nulls:
                missing = batch[name].null_count
                response_nulls[name] += missing
                if missing and test:
                    labels = pc.filter(batch["is_attack"], pc.is_null(batch[name]))
                    attack_response_nulls[name] += int(pc.sum(labels).as_py() or 0)
            if last is not None and ts[0] < last:
                raise ValueError(f"{path}: строки не упорядочены по времени")
            if first is None:
                first = float(ts[0])
            last = float(ts[-1])

            addresses = batch["src_ip"]
            if addresses.null_count or pc.any(pc.equal(addresses, "")).as_py():
                raise ValueError(f"{path}: пустой src_ip")
            if not test:
                counts["normal"] += batch.num_rows
                ips["normal"].update(pc.unique(addresses).to_pylist())
                continue

            kinds = batch["attack_type"].to_pylist()
            labels = batch["is_attack"].to_pylist()
            for timestamp, address, kind, label in zip(ts, addresses.to_pylist(), kinds, labels):
                normal = kind == "normal"
                if (not normal and kind not in ATTACKS) or label != int(not normal):
                    raise ValueError(f"{path}: несовместимые метки {kind!r}, {label!r}")
                counts[kind] += 1
                ips[kind].add(address)
                second = int(timestamp)
                order[second].append(KIND_CODES[kind])
                if normal:
                    normal_seconds[second] += 1
                    normal_start = min(timestamp, normal_start)
                    normal_end = max(timestamp, normal_end)
                else:
                    attack_seconds[kind].add(second)
                    if kind == "low_rate_botnet":
                        low_rate_times[address].append(second)
        if sum(counts.values()) != source.metadata.num_rows:
            raise ValueError(f"{path}: число строк отличается от метаданных Parquet")

    if first is None or (previous_end is not None and first <= previous_end):
        raise ValueError(f"{path}: выборка пуста или её время пересекается с предыдущей")
    if counts["normal"] != expected_normal:
        raise ValueError(f"{path}: ожидалось {expected_normal} фоновых строк, получено {counts['normal']}")
    if fractional_ts or any(response_nulls.values()):
        raise ValueError(f"{path}: дробные ts: {fractional_ts}, пропуски в ответах: {response_nulls}")
    report = {
        "first_utc": _utc(first),
        "last_utc": _utc(last),
        "rows": sum(counts.values()),
        "normal": counts["normal"],
        "added_attacks": sum(counts[kind] for kind in ATTACKS),
        "unique_ips": len(set().union(*ips.values())),
        "checks": {
            "fractional_ts_rows": fractional_ts, "fractional_ts_fraction": fractional_ts / sum(counts.values()),
            "response_null_counts": response_nulls,
            "response_null_fractions": {k: v / sum(counts.values()) for k, v in response_nulls.items()},
            "normal_response_null_fractions": {
                name: (n - attack_response_nulls[name]) / counts["normal"]
                for name, n in response_nulls.items()
            },
        },
        "by_attack_type": {
            kind: {"rows": counts[kind], "unique_ips": len(ips[kind])}
            for kind in (("normal", *ATTACKS) if test else ("normal",))
        },
    }
    if test:
        if any(not counts[kind] for kind in ATTACKS) or first != normal_start or last != normal_end:
            raise ValueError(f"{path}: отсутствует сценарий или атака за границами фонового журнала")
        report["checks"]["attack_response_null_fractions"] = {
            name: n / report["added_attacks"] for name, n in attack_response_nulls.items()
        }
        normal_minutes = Counter()
        for second, n in normal_seconds.items():
            normal_minutes[second // 60] += n
        attack_seconds["any_attack"] = set().union(*attack_seconds.values())
        report["overlap"] = {
            kind: _overlap(normal_seconds, normal_minutes, seconds)
            for kind, seconds in attack_seconds.items()
        }
        report["unique_attacking_ips"] = len(set().union(*(ips[kind] for kind in ATTACKS)))
        report["checks"]["within_second_mixing"] = {
            kind: _check_mix(kind, attack_seconds[kind], order) for kind in ATTACKS
        }
        for kind in ATTACKS:
            start, end = min(attack_seconds[kind]), max(attack_seconds[kind])
            n = sum(count for second, count in normal_seconds.items() if start <= second <= end)
            if not n or not report["overlap"][kind]["normal_same_second"]:
                raise ValueError(f"{path}: в окне {kind} отсутствует фон")
            report["overlap"][kind]["normal_first_to_last_attack_second"] = n
        report["low_rate_window"] = _low_rate_report(low_rate_times, normal_seconds, low_rate_window)
    return report, last


def _check_attack_headers(path, report, include_distribution):
    attacks = pq.read_table(path, columns=["attack_type", "src_ip", "user_agent", "referer"],
                            filters=[("is_attack", "=", 1)])
    for kind in ATTACKS:
        rows = attacks.filter(pc.equal(attacks["attack_type"], kind))
        if kind != "hoic":
            ua_by_ip, referer_by_ip = defaultdict(set), defaultdict(set)
            for record in rows.to_pylist():
                address = record["src_ip"]
                if not record["user_agent"]:
                    raise ValueError(f"{path}: пустой User-Agent у {kind}, IP {address}")
                ua_by_ip[address].add(record["user_agent"])
                referer_by_ip[address].add(record["referer"])
            max_ua = max(map(len, ua_by_ip.values()))
            max_referer = max(map(len, referer_by_ip.values()))
            if max_ua != 1 or max_referer != 1:
                raise ValueError(f"{path}: в {kind} на IP приходится до {max_ua} User-Agent и {max_referer} Referer")
            report["checks"].setdefault("headers_per_ip", {})[kind] = {
                "max_unique_ua_per_attack_ip": max_ua,
                "max_unique_referer_per_attack_ip": max_referer,
            }
        if include_distribution:
            groups = rows.group_by("user_agent").aggregate([
                ("src_ip", "count"), ("src_ip", "count_distinct"),
            ]).sort_by([("src_ip_count", "descending"), ("user_agent", "ascending")])
            report["by_attack_type"][kind]["user_agents"] = [
                {"user_agent": row["user_agent"], "requests": row["src_ip_count"],
                 "unique_ips": row["src_ip_count_distinct"]} for row in groups.to_pylist()
            ]


def verify_service(directory: Path, service: str, expected_normal: dict[str, int],
                   *, low_rate_window: tuple[int, int] | None = None) -> dict:
    """Читает все столбцы трёх файлов и сверяет число фоновых строк."""
    report = {}
    previous_end = None
    for split in ("train", "val", "test"):
        path = directory / f"{service}_{split}.parquet"
        report[split], previous_end = _verify_split(
            path, split == "test", expected_normal[split], previous_end, low_rate_window
        )
        if split == "test":
            _check_attack_headers(path, report[split], include_distribution=service == "ait_mail")
    return report

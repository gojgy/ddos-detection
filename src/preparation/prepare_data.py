"""Подготовка архивных выборок."""

import json
from ipaddress import IPv4Address
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq

from .prepare_access import ACCESS_SCHEMA, load_background
from .prepare_report import verify_service
from .prepare_scenarios import CACHE_SECONDS, build_scenarios
from .prepare_trace import read_hoic_trace


ROOT = Path(__file__).resolve().parents[2]
PAGES = {
    "zanbil": "/filter",
    "ait_mail": "/login.php",
    "ait_cloud": "/index.php/login",
}
SEED = 20261206


def chronological(table: pa.Table) -> pa.Table:
    ts = table["ts"].to_numpy()
    if (ts[1:] < ts[:-1]).any():
        return table.take(np.argsort(ts, kind="stable"))
    return table


def split_background(table: pa.Table) -> dict[str, pa.Table]:
    table = chronological(table)
    ts = table["ts"].to_numpy()
    a, b = np.searchsorted(ts, ts[[len(ts) * 70 // 100, len(ts) * 85 // 100]])
    if not 0 < a < b < len(ts):
        raise ValueError("Недостаточно различных меток времени для разбиения")
    return {"train": table.slice(0, a), "val": table.slice(a, b - a), "test": table.slice(b)}


def scenario_windows(test, trace_seconds):
    """Выбрать секунды с фоном и оставить последнюю треть для low_rate_botnet."""
    ts = test["ts"].to_numpy()
    cuts = [int(ts[len(ts) * i // 3]) for i in range(3)]
    starts = []
    for left, right, duration in zip(cuts[:-1], cuts[1:], (trace_seconds, CACHE_SECONDS), strict=True):
        eligible = ts[(ts >= left) & (ts + duration <= right)]
        if not len(eligible):
            raise ValueError("В тестовой выборке недостаточно места для сценария")
        starts.append(int(eligible[len(eligible) // 2]))
    return starts[0], starts[1], cuts[-1]


def public_addresses(count, used, rng):
    """Адреса служат идентификаторами строк локальной таблицы."""
    addresses = []
    while len(addresses) < count:
        ip = IPv4Address(int(rng.integers(0, 2**32)))
        address = str(ip)
        if ip.is_global and not ip.is_multicast and address not in used:
            used.add(address)
            addresses.append(address)
    return np.array(addresses)


def mark(table: pa.Table, kind: str) -> pa.Table:
    label = pa.scalar(int(kind != "normal"), pa.int8())
    return table.append_column("is_attack", pa.repeat(label, len(table))).append_column(
        "attack_type", pa.repeat(pa.scalar(kind), len(table))
    )


def replace(table: pa.Table, **columns) -> pa.Table:
    for name, array in columns.items():
        field = ACCESS_SCHEMA.field(name)
        table = table.set_column(ACCESS_SCHEMA.get_field_index(name), field, pa.array(array, type=field.type))
    return table


def path_requests(train, path):
    mask = pc.and_(pc.equal(train["path"], path), pc.equal(train["method"], "GET"))
    rows = train.filter(mask)
    if not len(rows):
        raise ValueError(f"В train нет GET для {path}")
    return rows


def align_trace(trace, start, train, path, rng):
    if pc.unique(trace["path"]).to_pylist() != ["/"] or pc.unique(trace["query"]).to_pylist() != [""]:
        raise ValueError("Отрывок HOIC содержит неизвестную цель")
    if pc.unique(trace["status_code"]).to_pylist() != [200]:
        raise ValueError("Ожидался отрывок CIC с наблюдавшимися ответами HTTP 200")

    candidates = path_requests(train, path)
    successful = candidates.filter(pc.equal(candidates["status_code"], 200))
    if not len(successful):
        raise ValueError(f"В train нет ответа HTTP 200 для {path}")
    query = max(pc.value_counts(successful["query"]).to_pylist(), key=lambda row: row["counts"])["values"]
    sample = successful.take(rng.integers(len(successful), size=len(trace)))
    ts = trace["ts"].to_numpy()
    shift = start - int(ts[0])
    aligned = replace(
        trace, ts=np.floor(ts + shift), path=pa.repeat(pa.scalar(path), len(trace)),
        query=pa.repeat(pa.scalar(query), len(trace)), referer=sample["referer"],
        response_bytes=sample["response_bytes"],
    )
    return aligned, shift


def sample_responses(rows, train, rng):
    (path,) = pc.unique(rows["path"]).to_pylist()
    candidates = path_requests(train, path)
    indices = rng.integers(len(candidates), size=len(rows))
    sample = candidates.select(["status_code", "response_bytes"]).take(indices)
    return replace(rows, status_code=sample["status_code"], response_bytes=sample["response_bytes"])


def build_test(splits, trace, service, rng):
    train, test = splits["train"], splits["test"]
    source_ts = trace["ts"].to_numpy()
    duration = int(source_ts[-1]) - int(source_ts[0]) + 1
    hoic_start, cache_start, low_rate_earliest = scenario_windows(test, duration)
    hoic, shift = align_trace(trace, hoic_start, train, PAGES[service], rng)
    used = set(pc.unique(trace["src_ip"]).to_pylist())
    for split in splits.values():
        used.update(pc.unique(split["src_ip"]).to_pylist())
    addresses = public_addresses(68, used, rng)
    cache, botnet, scenarios = build_scenarios(
        train, test, service, cache_start, low_rate_earliest, addresses, rng
    )
    combined = pa.concat_tables([
        mark(test, "normal"), mark(hoic, "hoic"),
        mark(sample_responses(cache, train, rng), "cache_busting"),
        mark(sample_responses(botnet, train, rng), "low_rate_botnet"),
    ])
    order = np.lexsort((rng.permutation(len(combined)), combined["ts"].to_numpy()))
    scenarios.update({
        "start_unix_seconds": {
            "hoic": hoic_start, "cache_busting": cache_start,
            "low_rate_botnet": scenarios["botnet_start"],
        },
        "hoic_path": PAGES[service], "hoic_time_shift_seconds": shift,
        "hoic_seconds": duration, "comparison_threshold_requests_per_ip_per_second": 2,
    })
    return combined.take(order), scenarios, order[order < len(test)]


def prepare_service(service, trace, rng, directory):
    background, source = load_background(ROOT / "data_raw", service)
    splits = split_background(background)
    del background
    expected = {name: len(rows) for name, rows in splits.items()}
    for name in ("train", "val", "test"):
        rows = splits[name]
        if name == "test":
            rows, scenarios, background_order = build_test(splits, trace, service, rng)
        path = directory / f"{service}_{name}.parquet"
        pq.write_table(rows, path, compression="zstd", row_group_size=65_536)
        saved = pq.read_table(path)
        if not saved.equals(rows):
            raise ValueError(f"Данные изменились при записи {path.name}")
        if name == "test":
            normal = saved.filter(pc.equal(saved["is_attack"], 0)).select(ACCESS_SCHEMA.names)
            if not normal.equals(splits[name].take(background_order)):
                raise ValueError(f"Фоновые записи изменились в {path.name}")
        del saved
    report = verify_service(
        directory, service, expected,
        low_rate_window=(scenarios["botnet_start"], scenarios["botnet_seconds"]),
    )
    return {"source": source, "scenarios": scenarios, "splits": report}


def main():
    directory = ROOT / "data_processed"
    directory.mkdir(exist_ok=True)
    results = ROOT / "results"
    results.mkdir(exist_ok=True)
    trace, origin = read_hoic_trace(ROOT / "data_raw/cic2018_wed/logs_part2/http.log")
    report = {
        "seed": SEED, "split_percent_by_background_rows": [70, 15, 15],
        "normal_definition": "Исходный журнал сервиса. Внешней разметки фоновых строк нет.",
        "injected_responses": (
            "Для HOIC сохранён код ответа CIC, размер взят из ответов HTTP 200 на GET этого пути в train. "
            "Для cache_busting и low_rate_botnet пара (status_code, response_bytes) "
            "выбрана из ответов на GET этого пути в train."
        ),
        "hoic_source": origin, "services": {},
    }
    with TemporaryDirectory(dir=directory) as tmp:
        stage = Path(tmp)
        for i, service in enumerate(PAGES):
            rng = np.random.default_rng([SEED, i])
            report["services"][service] = prepare_service(service, trace, rng, stage)
        content = json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False)
        report_file = stage / "prepare_data.json"
        report_file.write_text(content + "\n", encoding="utf-8")
        for path in sorted(stage.glob("*.parquet")):
            path.replace(directory / path.name)
        report_file.replace(results / report_file.name)
    print(content)


if __name__ == "__main__":
    main()

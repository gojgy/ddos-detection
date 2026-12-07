"""Выбор наблюдавшихся запросов HOIC из журнала HTTP CSE-CIC-IDS2018."""

import json
from datetime import datetime, timezone
from pathlib import Path

import pyarrow as pa

from .prepare_access import ACCESS_SCHEMA


CIC_SOURCE = "https://www.unb.ca/cic/datasets/ids-2018.html"
LABEL_SOURCE = (
    "https://github.com/GintsEngelen/CNS2022_Code/blob/main/"
    "Labelling/CICIDS2018_labelling_fixed_CICFlowMeter.ipynb"
)
HOIC_CLIENTS = {
    "18.218.115.60", "18.219.9.1", "18.219.32.43", "18.218.55.126",
    "52.14.136.135", "18.219.5.43", "18.216.200.189", "18.218.229.235",
    "18.218.11.51", "18.216.24.42",
}
HOIC_SERVER = "172.31.69.28"
TRACE_START = datetime(2018, 2, 21, 18, 12, tzinfo=timezone.utc)
TRACE_SECONDS = 10


def read_hoic_trace(log_path: Path) -> tuple[pa.Table, dict]:
    """Вернуть все запросы заданного интервала и сведения для проверки отбора."""
    start = TRACE_START.timestamp()
    stop = start + TRACE_SECONDS
    records = []
    with log_path.open("rb") as source:
        for line in source:
            row = json.loads(line)
            if not start <= row["ts"] < stop:
                continue
            if (
                row["id.orig_h"] not in HOIC_CLIENTS
                or row["id.resp_h"] != HOIC_SERVER
                or row["id.resp_p"] != 80
                or not row.get("method")
            ):
                continue
            path, _, query = row["uri"].partition("?")
            records.append({
                "ts": row["ts"],
                "src_ip": row["id.orig_h"],
                "method": row["method"],
                "path": path,
                "query": query,
                "http_version": "HTTP/" + row["version"] if row.get("version") else None,
                "user_agent": row.get("user_agent"),
                "referer": row.get("referrer"),
                "request_body_len": row.get("request_body_len", 0),
                "status_code": row.get("status_code"),
                "response_bytes": row.get("response_body_len"),
            })
    if not records:
        raise ValueError(f"{log_path}: заданный интервал HOIC пуст")
    records.sort(key=lambda row: row["ts"])
    metadata = {
        "source_file": log_path.name,
        "schedule_url": CIC_SOURCE,
        "label_source_url": LABEL_SOURCE,
        "source_ip_filter": sorted(HOIC_CLIENTS),
        "destination_ip": HOIC_SERVER,
        "destination_port": 80,
        "capture_start_inclusive_utc": TRACE_START.isoformat(),
        "capture_stop_exclusive_utc": datetime.fromtimestamp(stop, timezone.utc).isoformat(),
        "capture_first_ts": records[0]["ts"],
        "capture_last_ts": records[-1]["ts"],
        "requests": len(records),
        "distinct_source_ips": len({row["src_ip"] for row in records}),
        "distinct_user_agents": len({row["user_agent"] for row in records}),
    }
    return pa.Table.from_pylist(records, schema=ACCESS_SCHEMA), metadata

"""Чтение журналов HTTP-сервисов в схему из SPEC.md."""

import re
from datetime import datetime
from functools import lru_cache
from itertools import islice
from pathlib import Path
from typing import BinaryIO, Iterable
from urllib.parse import urlsplit
from zipfile import ZipFile

import pyarrow as pa


ACCESS_SCHEMA = pa.schema([
    ("ts", pa.float64()),
    ("src_ip", pa.string()),
    ("method", pa.string()),
    ("path", pa.string()),
    ("query", pa.string()),
    ("http_version", pa.string()),
    ("user_agent", pa.string()),
    ("referer", pa.string()),
    ("request_body_len", pa.int64()),
    ("status_code", pa.int64()),
    ("response_bytes", pa.int64()),
])
ZANBIL_LINES = 1_200_000
BATCH_SIZE = 32_768

QUOTED = r'"([^"\\]*(?:\\.[^"\\]*)*)"'
ACCESS_LINE = re.compile(
    r"(\S+) \S+ \S+ \[([^\]]+)\] " + QUOTED
    + r" (\d{3}) (\d+|-) " + QUOTED + " " + QUOTED
    + "(?: " + QUOTED + ")?"
)
HTTP_REQUEST = re.compile(r"(\S+) (.+) (HTTP/\d+(?:\.\d+)?)")


@lru_cache(maxsize=4096)
def unix_seconds(date: str) -> float:
    return datetime.strptime(date, "%d/%b/%Y:%H:%M:%S %z").timestamp()


def parse_line(line: bytes) -> tuple:
    match = ACCESS_LINE.fullmatch(line.decode("utf-8").rstrip("\r\n"))
    if match is None:
        raise ValueError("неизвестный формат строки журнала")
    ip, date, request, status, size, referer, user_agent, _ = match.groups()

    method = path = query = version = None
    if http := HTTP_REQUEST.fullmatch(request):
        method, target, version = http.groups()
        if target.lower().startswith(("http://", "https://")):
            parts = urlsplit(target)
            path, query = parts.path or "/", parts.query
        else:
            path, _, query = target.partition("?")

    return (
        unix_seconds(date), ip, method, path, query, version,
        None if user_agent == "-" else user_agent,
        None if referer == "-" else referer,
        0, int(status), None if size == "-" else int(size),
    )


def record_batch(rows: list[tuple]) -> pa.RecordBatch:
    arrays = [
        pa.array(column, type=field.type)
        for column, field in zip(zip(*rows), ACCESS_SCHEMA, strict=True)
    ]
    return pa.RecordBatch.from_arrays(arrays, schema=ACCESS_SCHEMA)


def read_lines(lines: Iterable[bytes], name: str) -> tuple[list[pa.RecordBatch], dict]:
    batches = []
    rows = []
    count = unknown = 0
    for count, line in enumerate(lines, start=1):
        try:
            row = parse_line(line)
        except ValueError as exc:
            raise ValueError(f"{name}, строка {count}: {exc}") from exc
        unknown += row[2] is None
        rows.append(row)
        if len(rows) == BATCH_SIZE:
            batches.append(record_batch(rows))
            rows = []
    if rows:
        batches.append(record_batch(rows))
    return batches, {"file": name, "input_lines": count, "unknown_requests": unknown}


def load_background(data_raw: Path, service: str) -> tuple[pa.Table, dict]:
    """Вернуть все записи в исходном порядке и число прочитанных строк."""
    batches = []
    files = []

    def append_file(stream: BinaryIO, name: str, limit: int | None = None) -> None:
        part, stats = read_lines(islice(stream, limit), name)
        if not stats["input_lines"] or (limit and stats["input_lines"] < limit):
            raise ValueError(f"{name}: недостаточно строк ({stats['input_lines']})")
        batches.extend(part)
        files.append(stats)

    if service == "zanbil":
        archive = data_raw / "zanbil" / "ext-zanbil.zip"
        with ZipFile(archive) as source, source.open("access.log") as stream:
            append_file(stream, f"{archive.name}/access.log", ZANBIL_LINES)
    elif service in {"ait_cloud", "ait_mail"}:
        host = service.removeprefix("ait_") + ".smith.santos.com"
        basename = f"gather__webserver__logs__apache2__{host}-access.log"
        for suffix in [".3", ".2", ".1", ""]:
            path = data_raw / "ait_santos" / (basename + suffix)
            with path.open("rb") as stream:
                append_file(stream, path.name)
    else:
        raise ValueError(f"неизвестный сервис {service!r}")

    table = pa.Table.from_batches(batches, schema=ACCESS_SCHEMA)
    return table, {
        "files": files,
        "input_lines": sum(file["input_lines"] for file in files),
        "rows": table.num_rows,
        "unknown_requests": sum(file["unknown_requests"] for file in files),
    }

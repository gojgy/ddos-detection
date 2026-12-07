"""Сбор обычного HTTP-трафика на локальном стенде."""

import asyncio
import json
import random
from collections import Counter
from email.parser import BytesHeaderParser
from http import HTTPStatus
from itertools import count
from pathlib import Path
from tempfile import mkdtemp
from time import perf_counter_ns, time
from urllib.parse import parse_qs

import pyarrow as pa
import pyarrow.parquet as pq
from .prepare_access import ACCESS_SCHEMA
from .prepare_data import mark
from ..experiments.contamination import access, enrich, templates
from ..models import SEED

ROOT = Path(__file__).resolve().parents[2]
LOCAL = "127.0.0.1"
NAT_IP = "192.0.2.1"
NAT_USERS = 18
EXTERNAL_USERS = 48
PERIODS = {"train": (315, 22, 4), "val": (70, 22, 4), "test": (100, 22, 11)}
CATALOG = {"books": ["atlas", "guide"], "tools": ["hammer", "drill"],
           "home": ["chair", "lamp"], "food": ["rice", "tea"]}
PATHS = ("/api/v1/catalog", "/api/v1/search", "/api/v1/orders", "/api/v1/auth/login")
AGENTS = ("CatalogMobile/2.1", "Mozilla/5.0 (Desktop)", "CatalogMobile/2.2")


def json_bytes(data):
    return json.dumps(data, separators=(",", ":"), ensure_ascii=False).encode()


def packet(first_line, headers, body):
    fields = {**headers, "Content-Length": str(len(body)), "Connection": "close"}
    head = "\r\n".join([first_line, *(f"{k}: {v}" for k, v in fields.items()), "", ""])
    return head.encode("ascii") + body


async def read_http(reader):
    head = await reader.readuntil(b"\r\n\r\n")
    line, headers = head.split(b"\r\n", 1)
    headers = BytesHeaderParser().parsebytes(headers)
    length = int(headers.get("Content-Length", "0"))
    if not 0 <= length <= 8192 or "Transfer-Encoding" in headers:
        raise ValueError("Неподдерживаемое тело HTTP")
    return line.decode("ascii"), headers, await reader.readexactly(length)


async def exchange(port, request):
    async with asyncio.timeout(5):
        reader, writer = await asyncio.open_connection(LOCAL, port)
        try:
            writer.write(request)
            await writer.drain()
            return await read_http(reader)
        finally:
            writer.close()
            await writer.wait_closed()


def response(status, data):
    return packet(f"HTTP/1.1 {status} {HTTPStatus(status).phrase}",
                  {"Content-Type": "application/json"}, json_bytes(data))


class Backend:
    def __init__(self):
        self.order_ids = count(1)

    def serve(self, method, target, body):
        path, _, query = target.partition("?")
        params = parse_qs(query)
        if method == "GET" and path == PATHS[0]:
            return response(200, {"items": CATALOG.get(params.get("category", ["home"])[0], [])})
        if method == "GET" and path == PATHS[1]:
            term = params.get("q", [""])[0]
            items = [item for group in CATALOG.values() for item in group if term in item]
            return response(200, {"items": items[:int(params.get("limit", ["10"])[0])]})
        if method == "POST" and path == PATHS[2]:
            items = json.loads(body)["items"]
            return response(201, {"order": next(self.order_ids), "units": sum(i["qty"] for i in items)})
        if method == "POST" and path == PATHS[3]:
            ok = json.loads(body)["code"] == "demo"
            return response(200 if ok else 401, {"authenticated": ok})
        return response(404, {"error": "unknown route"})

    async def handle(self, reader, writer):
        try:
            first, _, body = await read_http(reader)
            method, target, _ = first.split()
            writer.write(self.serve(method, target, body))
            await writer.drain()
        finally:
            writer.close()
            await writer.wait_closed()


def source_ip(user):
    return NAT_IP if user < NAT_USERS else f"198.51.100.{1 + user - NAT_USERS}"


class Proxy:
    def __init__(self, backend_port):
        self.backend_port = backend_port
        self.rows = []
        self.max_response_s = 0.0
        self.users = Counter()

    async def handle(self, reader, writer):
        try:
            first, headers, body = await read_http(reader)
            method, target, version = first.split()
            path, _, query = target.partition("?")
            user = int(headers["X-Stand-User"])
            if user not in range(NAT_USERS + EXTERNAL_USERS):
                raise ValueError("Неизвестный клиент стенда")
            ip = source_ip(user)
            self.users[user] += 1
            ts = time()
            received = perf_counter_ns()
            row = dict(ts=ts, src_ip=ip, method=method, path=path, query=query,
                       http_version=version, user_agent=headers["User-Agent"],
                       referer=headers["Referer"], request_body_len=len(body), status_code=None)
            forwarded = {k: headers[k] for k in ("User-Agent", "Referer", "Content-Type") if k in headers}
            forwarded["Host"] = f"{LOCAL}:{self.backend_port}"
            status_line, reply_headers, reply_body = await exchange(
                self.backend_port, packet(first, forwarded, body))
            status = int(status_line.split()[1])
            self.max_response_s = max(self.max_response_s, (perf_counter_ns() - received) / 1e9)
            row.update(status_code=status, response_bytes=len(reply_body))
            self.rows.append(row)
            writer.write(packet(status_line, {"Content-Type": reply_headers["Content-Type"]}, reply_body))
            await writer.drain()
        finally:
            writer.close()
            await writer.wait_closed()


def normal_request(rng, user, port):
    page = rng.choices(range(4), weights=(43, 35, 17, 5))[0]
    target = PATHS[page]
    category = rng.choice(list(CATALOG))
    method, body = "GET", b""
    if page == 0:
        target += f"?category={category}&page={rng.randrange(1, 9)}"
    elif page == 1:
        target += f"?q={rng.choice(CATALOG[category])}&limit={rng.choice((5, 10, 20))}"
    elif page == 2:
        method = "POST"
        items = [{"sku": rng.randrange(1, 301), "qty": rng.randrange(1, 5)}
                 for _ in range(rng.randint(1, 5))]
        body = json_bytes({"items": items, "delivery": rng.choice(("pickup", "standard"))})
    else:
        method = "POST"
        body = json_bytes({"account": f"user-{user}", "code": "demo" if rng.random() < .9 else "expired"})
    headers = {"Host": f"{LOCAL}:{port}", "X-Stand-User": str(user), "User-Agent": AGENTS[user % 3]}
    if user % 3 == 1:
        headers["Referer"] = "http://stand.local/catalog"
    if body:
        headers["Content-Type"] = "application/json"
    return packet(f"{method} {target} HTTP/1.1", headers, body)


async def collect(part, port, proxy, output):
    duration, external_rate, nat_rate = PERIODS[part]
    rate = external_rate + nat_rate
    rng = random.Random(SEED + list(PERIODS).index(part))
    proxy.rows.clear()
    proxy.users.clear()
    proxy.max_response_s = 0.0
    start = asyncio.get_running_loop().time()
    offset = 0.
    while offset < duration:
        await asyncio.sleep(max(0., start + offset - asyncio.get_running_loop().time()))
        office = rng.random() < nat_rate / rate
        user = rng.randrange(NAT_USERS) if office else NAT_USERS + rng.randrange(EXTERNAL_USERS)
        first, _, body = await exchange(port, normal_request(rng, user, port))
        if int(first.split()[1]) not in (200, 201, 401):
            raise ValueError(first)
        json.loads(body)
        offset += rng.uniform(0.5, 1.5) / rate
    if proxy.max_response_s >= 1.0:
        raise ValueError("Ответ получен позже задержки статуса, принятой в features.py")
    table = pa.Table.from_pylist(proxy.rows, schema=ACCESS_SCHEMA)
    if part == "test":
        table = mark(table, "normal")
    pq.write_table(table, output, compression="zstd")
    duration_seen = proxy.rows[-1]["ts"] - proxy.rows[0]["ts"]
    nat_counts = {str(user): proxy.users[user] for user in range(NAT_USERS)}
    return {"rows": len(table), "duration_s": duration_seen, "paths": dict(Counter(table["path"].to_pylist())),
            "nat_user_counts": nat_counts, "nat_rows": sum(nat_counts.values()),
            "nat_rps": sum(nat_counts.values()) / duration_seen, "max_response_s": proxy.max_response_s}


async def run():
    data = ROOT / "data_processed"
    data.mkdir(exist_ok=True)
    output = Path(mkdtemp(prefix="stand_api_", dir=data))
    backend = await asyncio.start_server(Backend().handle, LOCAL, 0)
    async with backend:
        proxy = Proxy(backend.sockets[0].getsockname()[1])
        server = await asyncio.start_server(proxy.handle, LOCAL, 0)
        async with server:
            port = server.sockets[0].getsockname()[1]
            for part in PERIODS:
                name = "normal_test" if part == "test" else part
                stats = await collect(part, port, proxy, output / f"stand_api_{name}.parquet")
                print(part, stats["rows"], flush=True)
    pools = templates(access(output / "stand_api_train.parquet"), "stand_api")
    test, _ = enrich("stand_api", pools, access(output / "stand_api_normal_test.parquet"), "test")
    pq.write_table(test, output / "stand_api_test.parquet", compression="zstd")
    print(output)


if __name__ == "__main__":
    asyncio.run(run())

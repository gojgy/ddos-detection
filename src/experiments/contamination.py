"""Добавление записей в обучающий и калибровочный журналы."""
import numpy as np
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq

from ..models import SEED
from ..preparation.prepare_access import ACCESS_SCHEMA
from ..preparation.prepare_data import chronological, mark, replace

STAND_PATHS = ('/api/v1/catalog', '/api/v1/search', '/api/v1/orders', '/api/v1/auth/login')
STAND_TYPES = ('post_flood', 'cache_busting', 'multi_path_botnet')
ZANBIL_TYPES = ('repeated_get', 'cache_busting', 'low_rate_botnet')


def access(path):
    return pq.read_table(path, columns=ACCESS_SCHEMA.names).cast(ACCESS_SCHEMA)


def bounds(table):
    return table['ts'][0].as_py(), table['ts'][-1].as_py()


def templates(train, service):
    start, stop = bounds(train)
    early = train.filter(pc.less(train['ts'], start + .25 * (stop - start)))
    paths = STAND_PATHS if service == 'stand_api' else ('/filter',)
    pools = {}
    for path in paths:
        method = 'POST' if path in STAND_PATHS[2:] else 'GET'
        rows = early.filter(pc.and_(pc.equal(early['method'], method), pc.equal(early['path'], path)))
        if not len(rows):
            raise ValueError(f'Нет примеров {method} {path} в начальной части train')
        pools[path] = rows
    return pools


def synthetic_records(service, pools, kind_index, times, rng, partition):
    """Строки для анализа журнала. Поля запроса и ответа берутся из шаблона одного пути."""
    n = len(times)
    stand = service == 'stand_api'
    if stand:
        paths = (STAND_PATHS[2], STAND_PATHS[1], None)
    else:
        paths = ('/filter',) * 3
    prefix = f'198.18.{partition * 3 + kind_index}.'
    if kind_index == 2:
        span = max(1.0, times[-1] - times[0])
        clients = min(250, max(8, int(np.ceil(4 * n / span))))
    else:
        clients = 1 if kind_index == 0 else 4
    index = np.arange(n)
    client = index % clients
    addresses = np.array([prefix + str(i + 1) for i in range(clients)])
    if stand and kind_index == 2:
        path_ids = (client + index // clients) % len(STAND_PATHS)
        blocks = []
        for path_id, path in enumerate(STAND_PATHS):
            pool = pools[path]
            blocks.append(pool.take(rng.integers(len(pool), size=np.sum(path_ids == path_id))))
        rows = pa.concat_tables(blocks).take(np.argsort(np.argsort(path_ids, kind='stable')))
    else:
        pool = pools[paths[kind_index]]
        rows = pool.take(rng.integers(len(pool), size=n))
    agents = rows['user_agent'].take(rng.integers(n, size=clients)).take(client)
    rows = replace(rows, ts=times, src_ip=addresses[client].tolist(), user_agent=agents)
    if kind_index == 0 and stand:
        rows = replace(rows, request_body_len=rng.integers(2048, 8193, size=n))
    elif kind_index == 0:
        rows = replace(rows, query=pa.repeat(rows['query'][0], n))
    elif kind_index == 1:
        nonce = rng.integers(0, 2**48, size=n)
        queries = [f'{q}&v={v:x}' if q else f'v={v:x}'
                   for q, v in zip(rows['query'].to_pylist(), nonce, strict=True)]
        rows = replace(rows, query=queries)
    return rows


def scenario_tables(service, pools, part, first, last, counts):
    partition = ('train', 'val', 'test').index(part)
    interval = last - first
    types = STAND_TYPES if service == 'stand_api' else ZANBIL_TYPES
    for k, (kind, n) in enumerate(zip(types, counts, strict=True)):
        if not n:
            continue
        rng = np.random.default_rng([SEED, int(service == 'stand_api'), partition, k])
        if part == 'test':
            start, end = first + .30 * interval, first + .90 * interval
        else:
            start = first + (.30 + .23 * k) * interval
            end = start + min(.18 * interval, max(1.0, n / (35, 18, 8)[k]))
        times = start + (np.arange(n) + rng.random(n)) / n * (end - start)
        yield kind, synthetic_records(service, pools, k, times, rng, partition)


def enrich(service, pools, original, part, percent=None):
    first, last = bounds(original)
    if part == 'test':
        span = .60 * (last - first)
        counts = [max(4, round(span * rate)) for rate in (20, 12, 4)]
    else:
        total = round(len(original) * percent / (100 - percent))
        counts = [total // 3 + (k < total % 3) for k in range(3)]
    parts = [mark(original, 'normal') if part == 'test' else original]
    stats = {}
    occupied = pc.unique(original['src_ip'])
    for kind, added in scenario_tables(service, pools, part, first, last, counts):
        if pc.any(pc.is_in(added['src_ip'], value_set=occupied)).as_py():
            raise ValueError('Совпали IP фоновых и добавленных записей')
        stats[kind] = len(added)
        parts.append(mark(added, kind) if part == 'test' else added)
    table = chronological(pa.concat_tables(parts))
    expected_types = STAND_TYPES if service == 'stand_api' else ZANBIL_TYPES
    if tuple(stats) != expected_types or sum(stats.values()) != len(table) - len(original):
        raise ValueError(f'Число записей сценариев не совпало с заданием: {stats}')
    if percent is not None and abs(sum(counts) - len(table) * percent / 100) > 0.5:
        raise ValueError('Доля добавленных записей отличается от задания больше чем на полстроки')
    return table, {'normal': len(original), 'added': sum(counts), 'by_type': stats,
                   'fraction': sum(counts) / len(table), 'rows': len(table)}

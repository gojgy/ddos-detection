"""Признаки запроса по завершённым секундам журнала и профилю train."""

from collections import Counter, defaultdict, deque
from math import floor, isfinite, log, log2

import numpy as np
import pyarrow.parquet as pq


WINDOWS = (5, 10, 60, 300)
COLUMNS = ("ts", "src_ip", "method", "path", "query", "user_agent", "referer",
           "request_body_len", "status_code")
CLIENT_NAMES = (
    *(f"ip_rps_ratio_{w}s" for w in WINDOWS),
    *(f"{name}_{w}s" for w in (60, 300)
      for name in ("ip_unique_paths", "ip_unique_queries", "ip_query_repeat_fraction")),
    "path_length", "path_depth", "query_length", "query_parameters", "query_entropy",
    "query_digit_fraction", "has_referer", "is_get", "is_post", "is_other_method", "request_body_len",
    "path_log_frequency", "user_agent_log_frequency", "ip_4xx_fraction_60s", "ip_5xx_fraction_60s",
)
PATHBURST_NAMES = (*CLIENT_NAMES, "path_burst_60s")
FEATURE_NAMES = (
    *PATHBURST_NAMES, *(f"ip_share_ratio_{w}s" for w in WINDOWS),
    "service_rps_ratio_10s", "active_ips_10s", "service_rps_ratio_60s", "active_ips_60s",
    "service_4xx_fraction_60s", "service_5xx_fraction_60s",
)


def _decrement(counts, key):
    counts[key] -= 1
    if counts[key] == 0:
        del counts[key]


class _Window:
    def __init__(self, seconds, detailed=True):
        self.seconds = seconds
        self.events = deque()
        self.ip_counts = Counter()
        self.diversity = detailed and seconds in (60, 300)
        self.count_paths = detailed and seconds == 60
        self.paths = defaultdict(Counter)
        self.queries = defaultdict(Counter)
        self.query_counts = Counter()
        self.service_paths = Counter()

    def add(self, event):
        ts, ip, path, query = event
        self.events.append(event)
        self.ip_counts[ip] += 1
        if self.diversity:
            self.paths[ip][path] += 1
            if query:
                self.queries[ip][query] += 1
                self.query_counts[ip] += 1
        if self.count_paths:
            self.service_paths[path] += 1

    def expire(self, ts):
        cutoff = ts - self.seconds
        while self.events and self.events[0][0] < cutoff:
            _, ip, path, query = self.events.popleft()
            _decrement(self.ip_counts, ip)
            if self.diversity:
                _decrement(self.paths[ip], path)
                if not self.paths[ip]:
                    del self.paths[ip]
                if query:
                    _decrement(self.queries[ip], query)
                    _decrement(self.query_counts, ip)
                    if not self.queries[ip]:
                        del self.queries[ip]
            if self.count_paths:
                _decrement(self.service_paths, path)

    def diversity_features(self, ip):
        distinct = len(self.queries.get(ip, ()))
        total = self.query_counts[ip]
        return (len(self.paths.get(ip, ())), distinct, (total - distinct) / total if total else 0)


class _Responses:
    """Известные статусы в интервале [ts − 60, ts − 1] по времени запроса."""

    def __init__(self):
        self.pending = deque()
        self.history = deque()
        self.per_ip = {}
        self.overall = [0, 0, 0]  # Всего, 4xx, 5xx.

    def advance(self, ts):
        cutoff = ts - 60
        while self.history and self.history[0][0] < cutoff:
            _, ip, e4, e5 = self.history.popleft()
            counts = self.per_ip[ip]
            counts[0] -= 1
            counts[1] -= e4
            counts[2] -= e5
            if not counts[0]:
                del self.per_ip[ip]
            self.overall[0] -= 1
            self.overall[1] -= e4
            self.overall[2] -= e5

        while self.pending and self.pending[0][0] <= ts - 1:
            event = self.pending.popleft()
            t, ip, e4, e5 = event
            if t < cutoff:
                continue
            self.history.append(event)
            counts = self.per_ip.setdefault(ip, [0, 0, 0])
            counts[0] += 1
            counts[1] += e4
            counts[2] += e5
            self.overall[0] += 1
            self.overall[1] += e4
            self.overall[2] += e5

    def defer(self, ts, ip, status):
        if status is not None:
            self.pending.append((ts, ip, 400 <= status < 500, 500 <= status < 600))


def _median_count(histogram, n):
    ranks = ((n - 1) // 2, n // 2)
    values = []
    seen = 0
    for value, count in sorted(histogram.items()):
        values.extend(value for rank in ranks if seen <= rank < seen + count)
        seen += count
        if len(values) == 2:
            break
    return sum(values) / 2


class _TrainStatistics:
    """Сводки по запросам без хранения адресов вне скользящих окон."""

    def __init__(self):
        self.n = 0
        self.first = self.last = None
        self.paths = Counter()
        self.agents = Counter()
        self.ip_counts = [0] * 4
        self.ip_shares = [0.0] * 4
        self.service_counts = [Counter(), Counter()]

    def observe(self, ts, path, agent, counts, shares, totals):
        if self.n == 0:
            self.first = ts
        self.last = ts
        self.n += 1
        self.paths[path] += 1
        self.agents[agent] += 1
        for k in range(4):
            self.ip_counts[k] += counts[k]
            self.ip_shares[k] += shares[k]
        self.service_counts[0][totals[1]] += 1
        self.service_counts[1][totals[2]] += 1


class _Profile:
    def __init__(self, stats):
        self.ip_mean = tuple(v / stats.n or 1.0 for v in stats.ip_counts)
        self.share_mean = tuple(v / stats.n or 1.0 for v in stats.ip_shares)
        self.service_median = tuple(max(1, _median_count(hist, stats.n))
                                    for hist in stats.service_counts)
        path_mass = stats.n + len(stats.paths) + 1
        agent_mass = stats.n + len(stats.agents) + 1
        self.path_unknown = -log(path_mass)
        self.agent_unknown = -log(agent_mass)
        self.path_log = {k: log((v + 1) / path_mass) for k, v in stats.paths.items()}
        self.agent_log = {k: log((v + 1) / agent_mass) for k, v in stats.agents.items()}
        duration = max(1.0, stats.last - stats.first + 1)
        self.path_expected = {k: 60 * v / duration for k, v in stats.paths.items()}


def _query_structure(query):
    if not query:
        return (0, 0, 0, 0)
    n = len(query)
    entropy = -sum((v / n) * log2(v / n) for v in Counter(query).values())
    return n, sum(bool(p) for p in query.split("&")), entropy, sum(c.isdigit() for c in query) / n


def raw_rows(path):
    parquet = pq.ParquetFile(path)
    for batch in parquet.iter_batches(columns=list(COLUMNS), batch_size=4096):
        yield from zip(*(c.to_pylist() for c in batch.columns), strict=True)


class FeatureStream:
    """Один экземпляр на сервис. train → transform(val) → transform(test)."""

    def __init__(self, *, profile=None):
        self.profile = profile
        self.windows = [_Window(w) for w in WINDOWS]
        self.responses = _Responses()
        self.pending = []
        self.last_ts = self.last_second = -float("inf")
        self.profile_rows = 0

    def begin_request(self, row, *, force_tick=False):
        """Сдвигает окна. Запрос текущей секунды остаётся в очереди до смены секунды."""
        ts, ip, _, path, query, _, _, _, status = row
        if not isfinite(ts) or ts < self.last_ts:
            raise ValueError("Нарушена хронология журнала")
        self.last_ts = ts
        second = floor(ts)
        if second != self.last_second or force_tick:
            if second != self.last_second:
                for window in self.windows:
                    if second - self.last_second <= window.seconds:
                        for event in self.pending:
                            window.add(event)
                self.pending.clear()
                self.last_second = second
            for window in self.windows:
                window.expire(second)
            self.responses.advance(second)
        self.pending.append((second, ip, path or "", query or ""))
        self.responses.defer(ts, ip, status)

    def client_vector(self, row, path_burst=False):
        _, ip, method, path, query, agent, referer, body_len, _ = row
        p = self.profile
        path, query, agent = path or "", query or "", agent or ""
        w60, w300 = self.windows[2:]
        count, e4, e5 = self.responses.per_ip.get(ip, (0, 0, 0))
        result = (
            *(w.ip_counts[ip] / norm for w, norm in zip(self.windows, p.ip_mean)),
            *w60.diversity_features(ip), *w300.diversity_features(ip),
            len(path), sum(bool(s) for s in path.split("/")), *_query_structure(query),
            bool(referer), method == "GET", method == "POST", method not in ("GET", "POST"),
            body_len or 0, p.path_log.get(path, p.path_unknown), p.agent_log.get(agent, p.agent_unknown),
            e4 / max(1, count), e5 / max(1, count),
        )
        if path_burst:
            burst = w60.service_paths[path] / max(1.0, p.path_expected.get(path, 0.0))
            return (*result, burst)
        return result

    def vector(self, row):
        ip = row[1]
        totals = [len(w.events) for w in self.windows]
        shares = [w.ip_counts[ip] / n if n else 0.0 for w, n in zip(self.windows, totals)]
        w10, w60 = self.windows[1:3]
        count, e4, e5 = self.responses.overall
        return (
            *self.client_vector(row, path_burst=True),
            *(v / norm for v, norm in zip(shares, self.profile.share_mean)),
            totals[1] / self.profile.service_median[0], len(w10.ip_counts),
            totals[2] / self.profile.service_median[1], len(w60.ip_counts),
            e4 / max(1, count), e5 / max(1, count),
        )

    def train(self, path):
        """В первом проходе оценивает профиль train, во втором вычисляет все строки X_train."""
        if self.profile is not None or self.last_ts != -float("inf"):
            raise ValueError("Для обучения нужен новый FeatureStream")
        parquet = pq.ParquetFile(path)
        if not parquet.metadata.num_rows:
            raise ValueError("В train нет запросов")
        history = FeatureStream()
        history.windows = [_Window(w, detailed=False) for w in WINDOWS]
        stats = _TrainStatistics()
        for row in raw_rows(path):
            ts, ip, _, path_value, _, agent, _, _, _ = row
            history.begin_request(row)
            counts = [w.ip_counts[ip] for w in history.windows]
            totals = [len(w.events) for w in history.windows]
            shares = [c / total if total else 0.0 for c, total in zip(counts, totals)]
            stats.observe(ts, path_value or "", agent or "", counts, shares, totals)
        self.profile = _Profile(stats)
        self.profile_rows = stats.n
        return self.transform(path)[0]

    def transform(self, path):
        """Вычисляет признаки по замороженному профилю, сохраняя историю между выборками."""
        if self.profile is None:
            raise ValueError("Сначала вызовите train")
        parquet = pq.ParquetFile(path)
        matrix = np.empty((parquet.metadata.num_rows, len(FEATURE_NAMES)), dtype=np.float32)
        for i, row in enumerate(raw_rows(path)):
            self.begin_request(row)
            matrix[i] = self.vector(row)
        return matrix, None

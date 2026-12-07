"""Построение строк контролируемых сценариев для тестовых таблиц."""

import string

import numpy as np
import pyarrow as pa
import pyarrow.compute as pc


CACHE_SECONDS = 60
RAMP_SECONDS = 4
BOTNET_SECONDS = 300
BACKGROUND_FRACTION = 0.28
CACHE_CLIENTS = 8
CACHE_PARAMETERS = ("_", "t", "v", "cb", "nocache", "r")
DYNAMIC_PATHS = {
    "zanbil": ["/filter", "/site/searchAutoComplete"],
    "ait_mail": ["/mnemo/memo.php", "/nag/task.php"],
    "ait_cloud": ["/index.php/apps/files/ajax/getstoragestats.php",
                  "/ocs/v2.php/apps/files_sharing/api/v1/shares"],
}
BROWSER = r"(?i)(firefox/|chrome/|safari/|edg/|msie |trident/|opera/)"
AUTOMATED = r"(?i)(bot|crawler|spider|ahrefs|phantomjs|selenium|slurp)"


def dynamic_pool(train, service):
    headers = train["user_agent"]
    browser = pc.and_(pc.match_substring_regex(headers, BROWSER),
                      pc.invert(pc.match_substring_regex(headers, AUTOMATED)))
    mask = pc.and_(pc.equal(train["method"], "GET"), pc.not_equal(train["query"], ""))
    mask = pc.and_(mask, pc.is_in(train["path"], value_set=pa.array(DYNAMIC_PATHS[service])))
    template_browser = pc.and_(browser, pc.invert(pc.match_substring_regex(headers, r"(?i)headless")))
    candidates = train.filter(pc.and_(mask, template_browser))
    paths = sorted(pc.value_counts(candidates["path"]).to_pylist(),
                   key=lambda row: (-row["counts"], row["values"]))
    for path in paths:
        pool = candidates.filter(pc.equal(candidates["path"], path["values"]))
        if pc.count_distinct(pool["query"]).as_py() >= 2:
            return pool, pc.value_counts(pc.filter(headers, browser))
    raise ValueError(f"{service}: нет динамического пути с различными параметрами в train")


def with_column(table, name, values):
    field = table.schema.field(name)
    return table.set_column(table.schema.get_field_index(name), field, pa.array(values, type=field.type))


def assign_headers(rows, browser_counts, referers, rng):
    """Назначить заголовки один раз на IP по частотам браузеров во всём train."""
    addresses = pc.unique(rows["src_ip"])
    n = len(addresses)
    cumulative = np.cumsum(browser_counts.field("counts").to_numpy())
    positions = (np.arange(n) + rng.random()) * (cumulative[-1] / n)
    indices = np.searchsorted(cumulative, positions, side="right")
    rng.shuffle(indices)
    agents = browser_counts.field("values").take(indices)
    client_referers = referers.take(rng.integers(len(referers), size=n))
    client_indices = pc.index_in(rows["src_ip"], value_set=addresses)
    rows = with_column(rows, "user_agent", agents.take(client_indices))
    return with_column(rows, "referer", client_referers.take(client_indices))


def cache_rows(pool, start, addresses, rng):
    seconds = np.arange(CACHE_SECONDS)
    weights = np.minimum(np.minimum(seconds + 1, CACHE_SECONDS - seconds) / (RAMP_SECONDS + 1), 1.0)
    counts = rng.poisson(60 * weights)
    counts[:RAMP_SECONDS] = np.sort(counts[:RAMP_SECONDS])
    counts[-RAMP_SECONDS:] = np.sort(counts[-RAMP_SECONDS:])[::-1]
    times = start + np.repeat(seconds, counts)
    rows = pool.take(rng.integers(len(pool), size=len(times)))
    rows = with_column(rows, "ts", times)
    rows = with_column(rows, "src_ip", rng.choice(addresses, size=len(times)))
    alphabet = np.array(list(string.ascii_lowercase + string.digits))
    queries = []
    for query in rows["query"].to_pylist():
        existing = {part.partition("=")[0] for part in query.split("&")}
        names = [name for name in CACHE_PARAMETERS if name not in existing]
        name = rng.choice(names)
        if rng.random() < 0.5:
            digits = int(rng.integers(3, 12))
            value = str(rng.integers(10 ** (digits - 1), 10 ** digits))
        else:
            value = "".join(rng.choice(alphabet, size=rng.integers(3, 9)))
        queries.append(f"{query}&{name}={value}")
    return with_column(rows, "query", queries)


def dense_window(test, earliest):
    """Плотнейшие последовательные 300 с после двух других сценариев."""
    ts = test["ts"].to_numpy()
    starts = np.arange(max(int(ts[0]), earliest), int(ts[-1]) + 2 - BOTNET_SECONDS)
    if not len(starts):
        raise ValueError("Недостаточная длительность тестового окна для low_rate_botnet")
    counts = np.searchsorted(ts, starts + BOTNET_SECONDS) - np.searchsorted(ts, starts)
    index = np.argmax(counts)
    return int(starts[index]), int(counts[index])


def client_seconds(count, rng):
    """Разместить заданное число записей в окне с логнормальными интервалами."""
    extra_seconds = BOTNET_SECONDS - count
    if extra_seconds < 0:
        raise ValueError("Число запросов одного IP превышает число секунд в окне")
    for _ in range(256):
        weights = rng.lognormal(mean=0.0, sigma=1.6, size=count + 1)
        gaps = weights * (extra_seconds / weights.sum())
        offsets = np.arange(count) + np.floor(np.cumsum(gaps[:-1])).astype(int)
        intervals = np.diff(offsets)
        cv = float(intervals.std() / intervals.mean())
        if cv >= 1.0:
            return offsets, cv
    raise ValueError("Не удалось получить CV >= 1 после округления до секунд")


def botnet_rows(pool, start, background_count, addresses, rng):
    n_clients = len(addresses)
    count = round(BACKGROUND_FRACTION * background_count)
    if count < n_clients * 4 or count > n_clients * BOTNET_SECONDS:
        raise ValueError("Число фоновых запросов не подходит для выбранной доли low_rate_botnet")
    per_client = 4 + rng.multinomial(count - 4 * n_clients, np.full(n_clients, 1 / n_clients))
    queries = pool["query"].to_pylist()
    times, ips, row_indices, cvs = [], [], [], []
    for address, n in zip(addresses, per_client, strict=True):
        offsets, cv = client_seconds(n, rng)
        times.extend(start + offsets)
        ips.extend([address] * n)
        cvs.append(cv)
        last_query = None
        for _ in offsets:
            index = int(rng.integers(len(pool)))
            while queries[index] == last_query:
                index = int(rng.integers(len(pool)))
            last_query = queries[index]
            row_indices.append(index)
    rows = with_column(pool.take(row_indices), "ts", times)
    return with_column(rows, "src_ip", ips), cvs


def build_scenarios(train, test_background, service, cache_start, low_rate_earliest, addresses, rng):
    """Вернуть две таблицы без меток и параметры интервалов для проверки Parquet."""
    pool, browser_counts = dynamic_pool(train, service)
    addresses = np.asarray(addresses)
    client_count = 60 if service == "zanbil" else 12
    if len(addresses) < CACHE_CLIENTS + client_count:
        raise ValueError(f"{service}: недостаточно адресов для контролируемых сценариев")
    cache = cache_rows(pool, cache_start, addresses[:CACHE_CLIENTS], rng)
    bot_start, background_count = dense_window(test_background, max(low_rate_earliest, cache_start + CACHE_SECONDS))
    bot_addresses = addresses[CACHE_CLIENTS:CACHE_CLIENTS + client_count]
    botnet, cvs = botnet_rows(pool, bot_start, background_count, bot_addresses, rng)
    cache = assign_headers(cache, browser_counts, pool["referer"], rng)
    botnet = assign_headers(botnet, browser_counts, pool["referer"], rng)
    path = pool["path"][0].as_py()
    metadata = {
        "cache_path": path, "botnet_path": path,
        "controlled_templates_train_rows": len(pool),
        "controlled_templates_distinct_query": pc.count_distinct(pool["query"]).as_py(),
        "controlled_templates_distinct_user_agents": pc.count_distinct(pool["user_agent"]).as_py(),
        "train_distinct_browser_user_agents": len(browser_counts),
        "cache_seconds": CACHE_SECONDS, "cache_ramp_seconds": RAMP_SECONDS,
        "cache_plateau_expected_rps": 60,
        "botnet_start": bot_start, "botnet_seconds": BOTNET_SECONDS, "botnet_clients": client_count,
        "botnet_background_rows": background_count,
        "botnet_background_rps": background_count / BOTNET_SECONDS,
        "botnet_rps": len(botnet) / BOTNET_SECONDS,
        "botnet_background_ratio": len(botnet) / background_count,
        "botnet_cv_min_per_ip": min(cvs),
        "botnet_cv_median_per_ip": float(np.median(cvs)),
        "botnet_cv_max_per_ip": max(cvs),
        "botnet_max_requests_per_ip_per_second": 1,
        "comparison_threshold_requests_per_ip_per_second": 2,
    }
    return cache, botnet, metadata

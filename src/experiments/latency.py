"""Время оценки отдельного запроса по готовому вектору признаков."""

import argparse
from itertools import islice
from time import perf_counter_ns

import numpy as np
import pyarrow.parquet as pq
from threadpoolctl import threadpool_limits

from ..features import FEATURE_NAMES, PATHBURST_NAMES, FeatureStream, raw_rows
from ..models import SEED, fit_models
from .run import ROOT, SERVICES, directory, write_csv


def intervals(count, whole_test):
    rng = np.random.default_rng(SEED)
    bounds = np.linspace(0, count, 17, dtype=int)
    for lower, upper in zip(bounds[:-1], bounds[1:], strict=True):
        size = upper - lower if whole_test else min(64, upper - lower)
        start = lower if whole_test else int(rng.integers(lower, upper - size + 1))
        yield start, size


def measure(service):
    data = directory(service)
    history = FeatureStream()
    columns = [FEATURE_NAMES.index(name) for name in PATHBURST_NAMES]
    train = np.ascontiguousarray(history.train(data / f"{service}_train.parquet")[:, columns])
    val = np.ascontiguousarray(history.transform(data / f"{service}_val.parquet")[0][:, columns])
    models = dict(fit_models(train, PATHBURST_NAMES, history.profile.ip_mean))
    for model in models.values():
        model.score(val)
    whole_test = service == "stand_api"
    suffix = "normal_test" if whole_test else "test"
    path = data / f"{service}_{suffix}.parquet"
    rows = raw_rows(path)
    offset = 0
    elapsed = {name: [] for name in models}
    for start, size in intervals(pq.read_metadata(path).num_rows, whole_test):
        for row in islice(rows, start - offset):
            history.begin_request(row)
        vectors = []
        for row in islice(rows, size):
            history.begin_request(row, force_tick=True)
            vector = history.client_vector(row, path_burst=True)
            vectors.append(np.asarray(vector, dtype=np.float32).reshape(1, -1))
        for name, model in models.items():
            for vector in vectors:
                tick = perf_counter_ns()
                model.score(vector)[0]
                elapsed[name].append(perf_counter_ns() - tick)
        offset = start + size
    for name, values in elapsed.items():
        p50, p95 = np.percentile(values, [50, 95]) / 1e6
        yield {"service": service, "model": name, "n": len(values), "p50_ms": p50, "p95_ms": p95}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--service", choices=SERVICES, default="stand_api")
    service = parser.parse_args().service
    with threadpool_limits(limits=1):
        output = ROOT / "results/runs" / f"{service}_latency.csv"
        write_csv(output, measure(service))
        print(output)

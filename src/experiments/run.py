"""Обучение и оценка по журналу одного сервиса."""

import argparse
import csv
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pyarrow.parquet as pq
from threadpoolctl import threadpool_limits

from ..evaluation import calibrate, evaluate
from ..features import CLIENT_NAMES, FEATURE_NAMES, PATHBURST_NAMES, FeatureStream
from ..models import fit_models
from .contamination import access, enrich, templates


ROOT = Path(__file__).resolve().parents[2]
SERVICES = ("stand_api", "zanbil", "ait_mail", "ait_cloud")
FEATURE_SETS = {25: CLIENT_NAMES, 26: PATHBURST_NAMES, 36: FEATURE_NAMES}


def directory(service):
    return ROOT / ("data/stand_api" if service == "stand_api" else "data_processed")


def thresholds_and_metrics(service, paths, feature_count):
    names = FEATURE_SETS[feature_count]
    columns = [FEATURE_NAMES.index(name) for name in names]
    stream = FeatureStream()
    train = np.ascontiguousarray(stream.train(paths["train"])[:, columns])
    val = np.ascontiguousarray(stream.transform(paths["val"])[0][:, columns])
    test = np.ascontiguousarray(stream.transform(paths["test"])[0][:, columns])
    labels = pq.read_table(paths["test"], columns=["is_attack", "attack_type", "ts", "src_ip"])
    truth, types, timestamps, ips = (col.to_numpy() for col in labels.columns)
    for model_name, model in fit_models(train, names, stream.profile.ip_mean):
        thresholds = calibrate(model.score(val))
        scores = model.score(test)
        metrics = evaluate(scores, truth, types, timestamps, thresholds)
        for level, values in metrics.items():
            row = {"service": service, "model": model_name, "level": level}
            row.update({key: value for key, value in values.items() if not isinstance(value, dict)})
            for kind, count in values["n_by_attack_type"].items():
                if count:
                    row[f"n_{kind}"] = count
                    row[f"recall_{kind}"] = values["recall_by_attack_type"][kind]
            if service == "stand_api":
                for group, mask in (("shared", ips == "192.0.2.1"), ("separate", ips != "192.0.2.1")):
                    background = (truth == 0) & mask
                    row[f"normal_{group}"] = int(background.sum())
                    row[f"FP_{group}"] = int(np.count_nonzero(scores[background] > values["threshold"]))
            yield row


def write_csv(path, rows):
    rows = list(rows)
    columns = list(dict.fromkeys(key for row in rows for key in row))
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as output:
        writer = csv.DictWriter(output, fieldnames=columns)
        writer.writeheader()
        writer.writerows(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--service", choices=SERVICES, default="stand_api")
    parser.add_argument("--features", type=int, choices=FEATURE_SETS, default=26)
    parser.add_argument("--contamination", type=int, choices=(0, 1, 5), default=0)
    args = parser.parse_args()
    if args.contamination and (args.service not in ("stand_api", "zanbil") or args.features != 26):
        parser.error("Опыт с загрязнением проводился на stand_api и zanbil с 26 признаками.")
    paths = {part: directory(args.service) / f"{args.service}_{part}.parquet"
             for part in ("train", "val", "test")}
    with TemporaryDirectory() as tmp, threadpool_limits(limits=1):
        if args.contamination:
            pools = templates(access(paths["train"]), args.service)
            for part in ("train", "val"):
                rows, _ = enrich(args.service, pools, access(paths[part]), part, args.contamination)
                paths[part] = Path(tmp) / f"{part}.parquet"
                pq.write_table(rows, paths[part])
        output = ROOT / "results/runs" / f"{args.service}_{args.features}_{args.contamination}.csv"
        write_csv(output, thresholds_and_metrics(args.service, paths, args.features))
    print(output)


if __name__ == "__main__":
    main()

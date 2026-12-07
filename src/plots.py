"""Рисунки по итоговым таблицам."""

import csv
from pathlib import Path
from tempfile import TemporaryDirectory

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D
from matplotlib.ticker import FuncFormatter, MaxNLocator

RESULTS = Path(__file__).resolve().parents[1] / "results"
MODELS = ("RPS_threshold", "HBOS", "ECOD", "PCA", "IsolationForest", "Autoencoder")
COLORS = ("#4b5563", "#0072b2", "#008664", "#c75d15", "#81589b", "#aa3656")
MARKERS = ("o", "s", "^", "D", "P", "X")
ATTACKS = {
    "hoic": "HOIC", "post_flood": "Поток POST",
    "cache_busting": "Обход кэша",
    "low_rate_botnet": "Низкочастотный\nботнет",
    "multi_path_botnet": "Ботнет,\nчетыре пути",
}


def number(value):
    return f"{value:g}".replace(".", ",")


def save(fig, directory, name):
    path = directory / name
    fig.savefig(path, dpi=300, facecolor="white", metadata={
        "Description": "Данные исследования", "Software": "src/plots.py",
    })
    plt.close(fig)


def recall_by_attack(directory, clean):
    fig, ax = plt.subplots(figsize=(6.55, 6.05))
    fig.subplots_adjust(left=.015, right=.985, bottom=.015, top=.99)
    ax.set_xlim(0, 1)
    ax.set_ylim(25.15, -.4)
    ax.axis("off")

    colors = ("#c8d0d5", "#da9b3b", "#274e68")
    actions = ("Пропуск", "Проверка", "Блокировка")
    numeric_columns = (.714, .822, .939)
    bar_left, bar_width = .345, .31
    ax.text(.008, .35, "Сценарий", fontsize=9, weight="bold")
    ax.text(.188, .35, "Метод", fontsize=9, weight="bold")
    ax.text(bar_left, .35, "Доля запросов, %", fontsize=9, weight="bold")
    for x, label, color in zip(numeric_columns, actions, colors, strict=True):
        ax.text(x, .35, label, ha="center", fontsize=8.2, weight="bold")
        ax.plot([x - .034, x + .034], [.58, .58], color=color, lw=3,
                solid_capstyle="butt")

    for index, service in enumerate(("zanbil", "ait_mail", "stand_api")):
        top = 1.18 + index * 8.15
        ax.axhspan(top - .32, top + .38, color="#edf1f3", lw=0)
        ax.text(.008, top + .04, service, fontsize=10, weight="bold", va="center")
        attacks = (("post_flood", "cache_busting", "multi_path_botnet")
                   if service == "stand_api" else ("hoic", "cache_busting", "low_rate_botnet"))
        for group, attack in enumerate(attacks):
            y = top + 1.18 + group * 2.45
            ax.text(.008, y + .41, ATTACKS[attack], fontsize=8.8, va="center")
            for offset, (model, label) in enumerate((("RPS_threshold", "Правило по IP"),
                                                      ("Autoencoder", "Autoencoder"))):
                row = y + offset * .84
                ax.text(.188, row, label, va="center", fontsize=8.5)
                metrics = clean[service][model]["metrics"]
                soft, hard = metrics["soft"], metrics["hard"]
                total = soft["n_by_attack_type"][attack]
                if not total or hard["n_by_attack_type"][attack] != total:
                    raise ValueError(f"Несопоставимые выборки: {service}, {model}, {attack}")
                flagged = round(total * soft["recall_by_attack_type"][attack])
                blocked = round(total * hard["recall_by_attack_type"][attack])
                if not 0 <= blocked <= flagged <= total:
                    raise ValueError(f"Несогласованные пороги: {service}, {model}, {attack}")
                left = bar_left
                counts = (total - flagged, flagged - blocked, blocked)
                for count, x, color in zip(counts, numeric_columns, colors, strict=True):
                    width = bar_width * count / total
                    ax.barh(row, width, left=left, height=.54, color=color, lw=0)
                    left += width
                    value = f"{100 * count / total:.2f}".rstrip("0").rstrip(".")
                    ax.text(x, row, value.replace(".", ","), ha="center", va="center",
                            fontsize=8.4)
    save(fig, directory, "fig1_proxy_actions.png")


def collateral(directory, clean, global_features):
    fig, ax = plt.subplots(figsize=(6.55, 5.45))
    fig.subplots_adjust(left=.02, right=.985, bottom=.012, top=.99)
    ax.set_xlim(0, 1)
    ax.set_ylim(23.4, -.65)
    ax.axis("off")
    first_column, column_width = .236, .19
    modes = ("soft", "hard")

    ax.text(.005, 0, "Ложные срабатывания в секунды атак, %", fontsize=11, weight="bold", va="center")
    for group, threshold in enumerate(("Мягкий порог · 1 %", "Жёсткий порог · 0,1 %")):
        left = first_column + group * 2 * column_width
        ax.text(left + column_width, 1.05, threshold, fontsize=9.6,
                weight="bold", ha="center", va="center")
        ax.plot([left + .008, left + 2 * column_width - .008],
                [1.54] * 2, color="#81909c", lw=.65)
        for col, label in enumerate(("С учётом\nобщей нагрузки", "Без учёта\nобщей нагрузки")):
            ax.text(left + (col + .5) * column_width, 2.15, label,
                    va="center", ha="center", fontsize=8.5)

    def row(y, model, fractions):
        ax.text(.009, y, model, fontsize=9, va="center")
        for col, value in enumerate(fractions):
            if not np.isfinite(value) or not 0 <= value <= 1:
                raise ValueError(f"Недопустимая доля ложных срабатываний: {value}")
            left = first_column + col * column_width
            ax.add_patch(plt.Rectangle((left, y - .42), column_width, .84,
                                       facecolor=plt.cm.Blues(.06 + .86 * value),
                                       edgecolor="white", linewidth=.7))
            label = number(round(100 * value, 2))
            if 0 < 100 * value < .01:
                label = "<0,01"
            ax.text(left + column_width / 2, y, label, fontsize=9, ha="center",
                    va="center", color="white" if value >= .60 else "#172a39")

    for index, service in enumerate(("ait_mail", "ait_cloud", "zanbil")):
        top = 3.35 + index * 6.95
        control = global_features[service]["models"]
        base = clean[service]
        n = base[MODELS[0]]["metrics"]["hard"]["normal_attack_seconds"]
        ax.text(.005, top, f"{service}  ·  {n:,} обычных запросов".replace(",", " "),
                fontsize=9.5, weight="bold", va="center")
        for i, model in enumerate(MODELS):
            values = []
            for mode in modes:
                for run in (control, base):
                    metrics = run[model]["metrics"][mode]
                    if metrics["normal_attack_seconds"] != n:
                        raise ValueError(f"{service}: различаются выборки сравнения")
                    values.append(metrics["FPR_attack_seconds"])
            row(top + 1 + .85 * i, model, values)

    save(fig, directory, "fig2_archive_false_alerts.png")


def model_legend(fig, line, top=.91):
    handles = [
        Line2D([], [], marker=marker, color=color, linestyle="-" if line else "none",
               label=model, markersize=6.5)
        for model, color, marker in zip(MODELS, COLORS, MARKERS, strict=True)
    ]
    fig.legend(handles=handles, loc="upper center", bbox_to_anchor=(.5, top),
               ncol=3, frameon=False, handlelength=1.5, columnspacing=2)


def grid(ax):
    ax.grid(which="major", color="#dce2e6", lw=.65)
    ax.set_axisbelow(True)
    ax.yaxis.set_major_formatter(FuncFormatter(lambda x, _: number(x)))


def latency(directory, clean, timings):
    services = ("zanbil", "ait_mail", "ait_cloud", "stand_api")
    fig, axes = plt.subplots(2, 2, figsize=(9.1, 6.9), sharex=True)
    fig.subplots_adjust(left=.11, right=.98, bottom=.13, top=.755, hspace=.4, wspace=.27)
    fig.suptitle("Качество обнаружения и время работы модели", y=.975)
    model_legend(fig, False)
    for ax, service in zip(axes.flat, services, strict=True):
        grid(ax)
        counts = clean[service][MODELS[0]]["metrics"]["soft"]
        attacks = counts["TP"] + counts["FN"]
        prevalence = 100 * attacks / (attacks + counts["FP"] + counts["TN"])
        ax.set_title(f"{service}  ·  доля атак {number(round(prevalence, 1))} %", loc="left")
        ax.set_xscale("log")
        ax.yaxis.set_major_locator(MaxNLocator(nbins=5))
        for m, color, marker in zip(MODELS, COLORS, MARKERS, strict=True):
            model = clean[service][m]
            x = timings[service, m]
            y = model["metrics"]["soft"]["PR-AUC"]
            if x <= 0 or not np.isfinite(x) or not 0 <= y <= 1:
                raise ValueError(f"Недопустимая задержка или PR-AUC: {service}, {m}")
            ax.scatter(x, y, marker=marker, c=color, s=68, edgecolors="white", lw=.65,
                       zorder=3)
        ax.margins(x=.08, y=.12)
        ax.xaxis.set_major_formatter(FuncFormatter(lambda x, _: number(x)))
    fig.supylabel("PR-AUC", x=.008)
    fig.supxlabel("Время оценки по готовым признакам, p95, мс (логарифмическая шкала)", y=.035)
    save(fig, directory, "fig3_model_score_time.png")


def contamination(directory, runs):
    fig, axes = plt.subplots(1, 2, figsize=(9.1, 3.9), sharex=True, sharey=True)
    fig.subplots_adjust(left=.085, right=.985, top=.72, bottom=.19, wspace=.12)
    model_legend(fig, True, top=.99)
    levels = (0, 1, 5)
    for ax, service in zip(axes, ("zanbil", "stand_api"), strict=True):
        grid(ax)
        ax.set_title(service, loc="left")
        ax.set_xticks(levels)
        ax.set_ylim(-3, 104)
        ax.set_yticks(range(0, 101, 20))
        for model, color, marker in zip(MODELS, COLORS, MARKERS, strict=True):
            recall = [100 * runs[service, level, model]
                      for level in levels]
            ax.plot(levels, recall, color=color, marker=marker, ms=6, lw=1.5, alpha=.9)
    axes[0].set_ylabel("Полнота при мягком пороге, %")
    fig.supxlabel("Доля атакующих записей в обучении и калибровке, %", y=.025)
    save(fig, directory, "fig4_contamination_metrics.png")



def records(filename):
    with (RESULTS / filename).open(encoding="utf-8", newline="") as stream:
        yield from csv.DictReader(stream)


def main():
    clean = {}
    control = {}
    runs = {}
    for row in records("metrics.csv"):
        service, model, level = row["service"], row["model"], row["level"]
        metrics = clean.setdefault(service, {}).setdefault(model, {"metrics": {}})["metrics"]
        metrics[level] = {key: float(row[key]) for key in
                          ("TP", "FN", "TN", "FP", "PR-AUC", "FPR_attack_seconds")}
        metrics[level].update(normal_attack_seconds=int(row["normal_attack_seconds"]),
                              n_by_attack_type={}, recall_by_attack_type={})
        if level == "soft":
            runs[service, 0, model] = float(row["Recall"])
    for row in records("attacks.csv"):
        values = clean[row["service"]][row["model"]]["metrics"][row["level"]]
        values["n_by_attack_type"][row["attack_type"]] = int(row["n"])
        values["recall_by_attack_type"][row["attack_type"]] = float(row["recall"])
    for row in records("feature_sets.csv"):
        if row["features"] == "36":
            models = control.setdefault(row["service"], {"models": {}})["models"]
            metrics = models.setdefault(row["model"], {"metrics": {}})["metrics"]
            metrics[row["level"]] = {"normal_attack_seconds": int(row["normal_attack_seconds"]),
                                     "FPR_attack_seconds": float(row["FPR_attack_seconds"])}
    for row in records("contamination.csv"):
        runs[row["service"], int(row["percent"]), row["model"]] = float(row["recall"])
    timings = {(r["service"], r["model"]): float(r["p95_ms"]) for r in records("latency.csv")}
    matplotlib.rcParams.update({
        "font.family": "DejaVu Sans", "font.size": 10, "axes.labelsize": 10,
        "axes.titlesize": 11, "axes.titleweight": "bold", "axes.titlepad": 6,
        "axes.spines.right": False, "axes.spines.top": False, "axes.edgecolor": "#697982",
        "xtick.labelsize": 9, "ytick.labelsize": 9, "legend.fontsize": 9,
        "figure.titlesize": 15, "figure.titleweight": "bold",
    })
    output = RESULTS / "plots"
    output.mkdir(exist_ok=True)
    with TemporaryDirectory(dir=output) as tmp:
        directory = Path(tmp)
        recall_by_attack(directory, clean)
        collateral(directory, clean, control)
        latency(directory, clean, timings)
        contamination(directory, runs)
        for path in directory.glob("*.png"):
            path.replace(output / path.name)


if __name__ == "__main__":
    main()

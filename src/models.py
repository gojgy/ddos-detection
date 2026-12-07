"""Методы оценки запроса. Большая оценка соответствует более редкому запросу."""

from bisect import bisect_right

import numpy as np
from sklearn.decomposition import PCA
from sklearn.ensemble import IsolationForest
from sklearn.neural_network import MLPRegressor
from sklearn.preprocessing import StandardScaler

from .features import WINDOWS

SEED = 20261206
CLIP_Z = 10.0


class RPSThreshold:
    """Общий порог для двух частот, выраженных в единицах их 99-й процентили."""

    def __init__(self, train, names, ip_mean):
        windows = (10, 60)
        self.columns = [names.index(f"ip_rps_ratio_{w}s") for w in windows]
        one_request = [1 / ip_mean[WINDOWS.index(w)] for w in windows]
        self.reference = np.maximum(
            np.quantile(train[:, self.columns], 0.99, axis=0), one_request
        )
        self.settings = {"reference_rps_ratio_10s_60s": self.reference.tolist()}

    def score(self, X):
        return np.maximum(
            X[:, self.columns[0]] / self.reference[0],
            X[:, self.columns[1]] / self.reference[1],
        )


class HBOS:
    """Сумма отрицательных логарифмов частот в интервалах равной ширины."""

    def __init__(self, train, bins=32):
        self.tables = []
        self.scalar_tables = []
        self.settings = {"bins": bins, "pseudocount": 1}
        for values in train.T:
            low, high = float(values.min()), float(values.max())
            if low == high:
                cuts = np.array([low, np.nextafter(high, np.inf)])
                counts = np.array([len(values)])
            else:
                edges = np.linspace(low, high, bins + 1)
                counts, _ = np.histogram(values, bins=edges)
                cuts = edges.copy()
                cuts[-1] = np.nextafter(high, np.inf)
            masses = np.pad(counts, 1).astype(np.float64) + 1
            penalties = -np.log(masses / masses.sum())
            self.tables.append((cuts, penalties))
            self.scalar_tables.append((cuts.tolist(), penalties.tolist()))

    def score_one(self, vector):
        score = 0.0
        for value, (cuts, penalties) in zip(vector, self.scalar_tables, strict=True):
            score += penalties[bisect_right(cuts, value)]
        return score

    def score(self, X):
        scores = np.zeros(len(X))
        for column, (cuts, penalties) in enumerate(self.tables):
            scores += penalties[np.searchsorted(cuts, X[:, column], side="right")]
        return scores


class ECOD:
    """Алгоритм 1 Li et al. (2022), обе функции распределения фиксированы по train."""

    def __init__(self, train):
        self.tables = []
        self.n = len(train)
        self.settings = {"minimum_tail_probability": 1 / (self.n + 1)}
        for column in train.T:
            values, counts = np.unique(column, return_counts=True)
            centered = values.astype(np.float64) - np.average(values, weights=counts)
            right_skew = np.dot(counts, centered ** 3) >= 0
            cumulative = np.r_[0, counts.cumsum()]
            self.tables.append((values, cumulative, right_skew))

    def score(self, X):
        left_sum = np.zeros(len(X))
        right_sum = np.zeros(len(X))
        auto_sum = np.zeros(len(X))
        floor = self.settings["minimum_tail_probability"]
        for col, (values, cumulative, right_skew) in enumerate(self.tables):
            x = X[:, col]
            n_left = cumulative[np.searchsorted(values, x, side="right")]
            n_right = self.n - cumulative[np.searchsorted(values, x, side="left")]
            left = -np.log(np.maximum(n_left / self.n, floor))
            right = -np.log(np.maximum(n_right / self.n, floor))
            left_sum += left
            right_sum += right
            auto_sum += right if right_skew else left
        return np.maximum(np.maximum(left_sum, right_sum), auto_sum)


class Reconstruction:
    """Средняя квадратичная ошибка в единицах стандартных отклонений train."""

    def __init__(self, scaler, estimator, settings):
        self.scaler = scaler
        self.estimator = estimator
        self.settings = {**settings, "clip_z": CLIP_Z}
        if isinstance(estimator, PCA):
            basis = estimator.components_.astype(np.float64)
            self.residual_projection = np.eye(basis.shape[1]) - basis.T @ basis

    def score(self, X):
        scaled = _scale(self.scaler, X)
        if isinstance(self.estimator, PCA):
            error = np.einsum("ij,jk->ik", scaled - self.estimator.mean_, self.residual_projection)
        else:
            restored = scaled
            for i, (weight, bias) in enumerate(zip(self.estimator.coefs_, self.estimator.intercepts_)):
                restored = np.einsum("ij,jk->ik", restored, weight) + bias
                if i < len(self.estimator.coefs_) - 1:
                    np.maximum(restored, 0, out=restored)
            error = scaled - restored
        return np.mean(np.square(error, dtype=np.float64), axis=1)


class Forest:
    def __init__(self, train):
        self.estimator = IsolationForest(
            n_estimators=100, max_samples=min(256, len(train)), random_state=SEED,
            n_jobs=1, contamination="auto",
        ).fit(train)
        self.settings = {"trees": 100, "max_samples": self.estimator.max_samples_, "seed": SEED}

    def score(self, X):
        return -self.estimator.score_samples(X)


def _scale(scaler, X):
    scaled = scaler.transform(X)
    return np.clip(scaled, -CLIP_Z, CLIP_Z, out=scaled)


def fit_models(X_train, feature_names, ip_mean):
    """Обучает модели по матрице train в исходном порядке строк, без меток."""
    train = np.asarray(X_train, dtype=np.float32)
    names = list(feature_names)
    if train.ndim != 2 or train.shape[1] != len(names) or not np.isfinite(train).all():
        raise ValueError("Некорректная матрица признаков train")

    yield "RPS_threshold", RPSThreshold(train, names, ip_mean)
    yield "HBOS", HBOS(train)
    yield "ECOD", ECOD(train)
    scaler = StandardScaler().fit(train)
    scaled = _scale(scaler, train)
    pca = PCA(n_components=0.95, svd_solver="covariance_eigh").fit(scaled)
    yield "PCA", Reconstruction(scaler, pca, {
        "variance_target": 0.95, "components": int(pca.n_components_),
    })
    yield "IsolationForest", Forest(train)

    epochs = 10
    ae = MLPRegressor(
        hidden_layer_sizes=(16, 6, 16), activation="relu", solver="adam",
        random_state=SEED, shuffle=False, batch_size=min(512, len(train)),
        early_stopping=False,
    )
    for _ in range(epochs):
        ae.partial_fit(scaled, scaled)
    yield "Autoencoder", Reconstruction(scaler, ae, {
        "hidden_layers": list(ae.hidden_layer_sizes), "epochs": epochs, "seed": SEED,
        "batch_size": ae.batch_size, "shuffle": False, "loss_train": float(ae.loss_),
    })

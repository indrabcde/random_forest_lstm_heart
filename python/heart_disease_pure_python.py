"""
Program Python Murni (Zero External Dependencies) untuk Prediksi Risiko Penyakit Jantung
Metode: Random Forest Classifier & Long Short-Term Memory (LSTM) Neural Network
Dataset: public/assets/aistudio/heart_dataset_bersih_16ade2e4.csv

Dapat dijalankan langsung dengan Python 3.11+ tanpa library eksternal:
    python3 python/heart_disease_pure_python.py --train
    python3 python/heart_disease_pure_python.py --predict '{"Age":54,"Sex":"M","ChestPainType":"ASY","RestingBP":145,"Cholesterol":268,"FastingBS":1,"RestingECG":"ST","MaxHR":118,"ExerciseAngina":"Y","Oldpeak":2.0,"ST_Slope":"Flat"}'
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import random
import time
from pathlib import Path
from typing import Any

BASE_DIR = Path(__file__).resolve().parent.parent
DATASET_PATH = BASE_DIR / "public" / "assets" / "aistudio" / "heart_dataset_bersih_16ade2e4.csv"
ARTIFACTS_PATH = Path(__file__).resolve().parent / "model_artifacts.json"

NUMERIC_COLS = ["Age", "RestingBP", "Cholesterol", "FastingBS", "MaxHR", "Oldpeak"]
CAT_SCHEMA: list[tuple[str, list[str]]] = [
    ("Sex", ["F", "M"]),
    ("ChestPainType", ["ASY", "ATA", "NAP", "TA"]),
    ("RestingECG", ["LVH", "Normal", "ST"]),
    ("ExerciseAngina", ["N", "Y"]),
    ("ST_Slope", ["Down", "Flat", "Up"]),
]

# Urutan fitur untuk 4 langkah sekuens klinis LSTM (4 timesteps x 5 fitur = 20 fitur)
FEATURE_NAMES = [
    # Step 1: Demografi & Tekanan Darah Dasar
    "Age", "RestingBP", "Sex_M", "Sex_F", "ChestPainType_ASY",
    # Step 2: Tipe Nyeri Dada & Profil Metabolik
    "ChestPainType_ATA", "ChestPainType_NAP", "ChestPainType_TA", "Cholesterol", "FastingBS",
    # Step 3: EKG Istirahat & Kapasitas Detak Jantung
    "RestingECG_LVH", "RestingECG_Normal", "RestingECG_ST", "MaxHR", "ExerciseAngina_Y",
    # Step 4: Respons Latihan & Depresi Segmen ST
    "ExerciseAngina_N", "Oldpeak", "ST_Slope_Down", "ST_Slope_Flat", "ST_Slope_Up",
]

LSTM_TIMESTEPS = 4
LSTM_INPUT_DIM = 5


def load_dataset(csv_path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with open(csv_path, "r", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            rows.append({
                "Age": float(row["Age"]),
                "Sex": row["Sex"].strip(),
                "ChestPainType": row["ChestPainType"].strip(),
                "RestingBP": float(row["RestingBP"]),
                "Cholesterol": float(row["Cholesterol"]),
                "FastingBS": float(row["FastingBS"]),
                "RestingECG": row["RestingECG"].strip(),
                "MaxHR": float(row["MaxHR"]),
                "ExerciseAngina": row["ExerciseAngina"].strip(),
                "Oldpeak": float(row["Oldpeak"]),
                "ST_Slope": row["ST_Slope"].strip(),
                "HeartDisease": int(row["HeartDisease"]),
            })
    return rows


def stratified_split(
    rows: list[dict[str, Any]], test_size: float = 0.2, seed: int = 42
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    rng = random.Random(seed)
    pos = [r for r in rows if r["HeartDisease"] == 1]
    neg = [r for r in rows if r["HeartDisease"] == 0]
    rng.shuffle(pos)
    rng.shuffle(neg)
    n_pos_test = max(1, int(round(len(pos) * test_size)))
    n_neg_test = max(1, int(round(len(neg) * test_size)))
    test_rows = pos[:n_pos_test] + neg[:n_neg_test]
    train_rows = pos[n_pos_test:] + neg[n_neg_test:]
    rng.shuffle(train_rows)
    rng.shuffle(test_rows)
    return train_rows, test_rows


def fit_scaler(rows: list[dict[str, Any]]) -> dict[str, dict[str, float]]:
    stats: dict[str, dict[str, float]] = {}
    n = len(rows)
    for col in NUMERIC_COLS:
        vals = [r[col] for r in rows]
        mean = sum(vals) / n
        var = sum((v - mean) ** 2 for v in vals) / max(1, n)
        std = math.sqrt(var) if var > 1e-12 else 1.0
        stats[col] = {"mean": mean, "std": std}
    return stats


def encode_row(row: dict[str, Any], scaler: dict[str, dict[str, float]]) -> list[float]:
    def z(col: str) -> float:
        return (float(row[col]) - scaler[col]["mean"]) / scaler[col]["std"]

    return [
        # Step 1
        z("Age"),
        z("RestingBP"),
        1.0 if row["Sex"] == "M" else 0.0,
        1.0 if row["Sex"] == "F" else 0.0,
        1.0 if row["ChestPainType"] == "ASY" else 0.0,
        # Step 2
        1.0 if row["ChestPainType"] == "ATA" else 0.0,
        1.0 if row["ChestPainType"] == "NAP" else 0.0,
        1.0 if row["ChestPainType"] == "TA" else 0.0,
        z("Cholesterol"),
        z("FastingBS"),
        # Step 3
        1.0 if row["RestingECG"] == "LVH" else 0.0,
        1.0 if row["RestingECG"] == "Normal" else 0.0,
        1.0 if row["RestingECG"] == "ST" else 0.0,
        z("MaxHR"),
        1.0 if row["ExerciseAngina"] == "Y" else 0.0,
        # Step 4
        1.0 if row["ExerciseAngina"] == "N" else 0.0,
        z("Oldpeak"),
        1.0 if row["ST_Slope"] == "Down" else 0.0,
        1.0 if row["ST_Slope"] == "Flat" else 0.0,
        1.0 if row["ST_Slope"] == "Up" else 0.0,
    ]


# ==============================================================================
# METRIK EVALUASI KLASIFIKASI BINER
# ==============================================================================
def compute_metrics(y_true: list[int], y_prob: list[float], threshold: float = 0.5) -> dict[str, Any]:
    tp = fp = tn = fn = 0
    for yt, yp in zip(y_true, y_prob):
        pred = 1 if yp >= threshold else 0
        if yt == 1 and pred == 1:
            tp += 1
        elif yt == 0 and pred == 1:
            fp += 1
        elif yt == 0 and pred == 0:
            tn += 1
        else:
            fn += 1

    total = max(1, tp + tn + fp + fn)
    accuracy = (tp + tn) / total
    precision = tp / max(1, tp + fp)
    recall = tp / max(1, tp + fn)
    f1 = (2 * precision * recall / (precision + recall)) if (precision + recall) > 0 else 0.0

    # ROC curve & AUC (trapezoidal)
    paired = sorted(zip(y_prob, y_true), key=lambda x: x[0], reverse=True)
    total_pos = max(1, sum(y_true))
    total_neg = max(1, len(y_true) - sum(y_true))
    roc_points = [{"fpr": 0.0, "tpr": 0.0}]
    curr_tp = 0
    curr_fp = 0
    prev_prob = None
    for prob, label in paired:
        if prev_prob is not None and prob != prev_prob:
            roc_points.append({"fpr": round(curr_fp / total_neg, 4), "tpr": round(curr_tp / total_pos, 4)})
        if label == 1:
            curr_tp += 1
        else:
            curr_fp += 1
        prev_prob = prob
    roc_points.append({"fpr": 1.0, "tpr": 1.0})

    auc = 0.0
    for i in range(1, len(roc_points)):
        dx = roc_points[i]["fpr"] - roc_points[i - 1]["fpr"]
        avg_y = (roc_points[i]["tpr"] + roc_points[i - 1]["tpr"]) / 2.0
        auc += dx * avg_y

    # Downsample ROC points to ~25 smooth points for UI charts
    if len(roc_points) > 26:
        step = (len(roc_points) - 1) / 24.0
        sampled = [roc_points[int(round(i * step))] for i in range(25)]
        sampled[0] = {"fpr": 0.0, "tpr": 0.0}
        sampled[-1] = {"fpr": 1.0, "tpr": 1.0}
        roc_curve = sampled
    else:
        roc_curve = roc_points

    return {
        "accuracy": round(accuracy, 4),
        "precision": round(precision, 4),
        "recall": round(recall, 4),
        "f1_score": round(f1, 4),
        "roc_auc": round(auc, 4),
        "confusion_matrix": [[tn, fp], [fn, tp]],
        "roc_curve": roc_curve,
    }


# ==============================================================================
# MODEL 1: RANDOM FOREST CLASSIFIER (PURE PYTHON CART + BAGGING)
# ==============================================================================
class RandomForestPure:
    def __init__(self, n_estimators: int = 60, max_depth: int = 8, min_samples_split: int = 4, seed: int = 42):
        self.n_estimators = n_estimators
        self.max_depth = max_depth
        self.min_samples_split = min_samples_split
        self.seed = seed
        self.trees: list[dict[str, Any]] = []
        self.feature_importances: list[float] = [0.0] * len(FEATURE_NAMES)

    @staticmethod
    def _gini(pos_count: int, total: int) -> float:
        if total == 0:
            return 0.0
        p1 = pos_count / total
        p0 = 1.0 - p1
        return 1.0 - (p1 * p1 + p0 * p0)

    def _best_split(
        self, X: list[list[float]], y: list[int], indices: list[int], feat_subset: list[int]
    ) -> tuple[int | None, float | None, float]:
        n = len(indices)
        pos_total = sum(y[i] for i in indices)
        if pos_total == 0 or pos_total == n:
            return None, None, 0.0

        parent_gini = self._gini(pos_total, n)
        best_gain = 0.0
        best_feat = None
        best_thresh = None

        for feat in feat_subset:
            pairs = sorted((X[i][feat], y[i]) for i in indices)
            left_n = 0
            left_pos = 0
            for k in range(n - 1):
                val, label = pairs[k]
                left_n += 1
                left_pos += label
                next_val = pairs[k + 1][0]
                if val == next_val:
                    continue
                right_n = n - left_n
                right_pos = pos_total - left_pos
                weighted_gini = (
                    (left_n / n) * self._gini(left_pos, left_n)
                    + (right_n / n) * self._gini(right_pos, right_n)
                )
                gain = parent_gini - weighted_gini
                if gain > best_gain:
                    best_gain = gain
                    best_feat = feat
                    best_thresh = (val + next_val) / 2.0

        return best_feat, best_thresh, best_gain * n

    def _build_tree(
        self,
        X: list[list[float]],
        y: list[int],
        indices: list[int],
        depth: int,
        rng: random.Random,
        n_features: int,
        mtry: int,
        importances: list[float],
    ) -> dict[str, Any]:
        n = len(indices)
        pos = sum(y[i] for i in indices)
        prob = pos / max(1, n)

        if depth >= self.max_depth or n < self.min_samples_split or pos == 0 or pos == n:
            return {"leaf": True, "prob": round(prob, 4), "samples": n}

        feat_subset = rng.sample(range(n_features), mtry)
        feat, thresh, weighted_gain = self._best_split(X, y, indices, feat_subset)
        if feat is None or thresh is None or weighted_gain <= 1e-7:
            return {"leaf": True, "prob": round(prob, 4), "samples": n}

        left_idx = [i for i in indices if X[i][feat] <= thresh]
        right_idx = [i for i in indices if X[i][feat] > thresh]
        if not left_idx or not right_idx:
            return {"leaf": True, "prob": round(prob, 4), "samples": n}

        importances[feat] += weighted_gain

        return {
            "leaf": False,
            "feat": feat,
            "thresh": round(thresh, 6),
            "left": self._build_tree(X, y, left_idx, depth + 1, rng, n_features, mtry, importances),
            "right": self._build_tree(X, y, right_idx, depth + 1, rng, n_features, mtry, importances),
        }

    def fit(self, X: list[list[float]], y: list[int]) -> None:
        rng = random.Random(self.seed)
        n_samples = len(X)
        n_features = len(X[0])
        mtry = max(1, int(math.sqrt(n_features)))
        self.trees = []
        raw_importances = [0.0] * n_features

        for _ in range(self.n_estimators):
            boot_idx = [rng.randrange(n_samples) for _ in range(n_samples)]
            tree = self._build_tree(X, y, boot_idx, 0, rng, n_features, mtry, raw_importances)
            self.trees.append(tree)

        total_imp = sum(raw_importances)
        if total_imp > 0:
            self.feature_importances = [round(v / total_imp, 4) for v in raw_importances]
        else:
            self.feature_importances = [round(1.0 / n_features, 4)] * n_features

    @staticmethod
    def _predict_tree(node: dict[str, Any], x: list[float]) -> float:
        while not node["leaf"]:
            if x[node["feat"]] <= node["thresh"]:
                node = node["left"]
            else:
                node = node["right"]
        return float(node["prob"])

    def predict_proba(self, X: list[list[float]]) -> list[float]:
        probs: list[float] = []
        n_trees = max(1, len(self.trees))
        for x in X:
            s = sum(self._predict_tree(t, x) for t in self.trees)
            probs.append(s / n_trees)
        return probs


# ==============================================================================
# MODEL 2: LSTM NEURAL NETWORK (PURE PYTHON + BPTT + ADAM OPTIMIZER)
# ==============================================================================
def _sigmoid(x: float) -> float:
    if x >= 0:
        z = math.exp(-min(x, 30.0))
        return 1.0 / (1.0 + z)
    z = math.exp(max(x, -30.0))
    return z / (1.0 + z)


def _tanh(x: float) -> float:
    return math.tanh(max(-20.0, min(20.0, x)))


class LSTMPure:
    def __init__(self, input_dim: int = LSTM_INPUT_DIM, hidden_dim: int = 16, seed: int = 42):
        self.input_dim = input_dim
        self.hidden_dim = hidden_dim
        self.concat_dim = input_dim + hidden_dim
        self.seed = seed

        rng = random.Random(seed)
        scale = math.sqrt(2.0 / (self.concat_dim + hidden_dim))

        def rand_mat(rows: int, cols: int) -> list[list[float]]:
            return [[rng.gauss(0.0, scale) for _ in range(cols)] for _ in range(rows)]

        # Gates: f (forget), i (input), c (candidate), o (output)
        self.Wf = rand_mat(hidden_dim, self.concat_dim)
        self.bf = [1.0] * hidden_dim  # bias forget gate = 1.0 untuk menjaga aliran gradien
        self.Wi = rand_mat(hidden_dim, self.concat_dim)
        self.bi = [0.0] * hidden_dim
        self.Wc = rand_mat(hidden_dim, self.concat_dim)
        self.bc = [0.0] * hidden_dim
        self.Wo = rand_mat(hidden_dim, self.concat_dim)
        self.bo = [0.0] * hidden_dim

        # Output dense layer
        out_scale = math.sqrt(1.0 / hidden_dim)
        self.Wy = [rng.gauss(0.0, out_scale) for _ in range(hidden_dim)]
        self.by = 0.0

    @staticmethod
    def _to_sequence(x: list[float]) -> list[list[float]]:
        return [x[t * LSTM_INPUT_DIM:(t + 1) * LSTM_INPUT_DIM] for t in range(LSTM_TIMESTEPS)]

    def forward_single(self, x: list[float]) -> tuple[float, list[dict[str, list[float]]]]:
        seq = self._to_sequence(x)
        H = self.hidden_dim
        h = [0.0] * H
        c = [0.0] * H
        caches: list[dict[str, list[float]]] = []

        for xt in seq:
            z = h + xt
            f = [0.0] * H
            i = [0.0] * H
            c_bar = [0.0] * H
            o = [0.0] * H
            c_next = [0.0] * H
            tanh_c = [0.0] * H
            h_next = [0.0] * H

            for r in range(H):
                sf = self.bf[r]
                si = self.bi[r]
                sc = self.bc[r]
                so = self.bo[r]
                wf_r = self.Wf[r]
                wi_r = self.Wi[r]
                wc_r = self.Wc[r]
                wo_r = self.Wo[r]
                for k, zv in enumerate(z):
                    sf += wf_r[k] * zv
                    si += wi_r[k] * zv
                    sc += wc_r[k] * zv
                    so += wo_r[k] * zv
                f[r] = _sigmoid(sf)
                i[r] = _sigmoid(si)
                c_bar[r] = _tanh(sc)
                o[r] = _sigmoid(so)
                c_next[r] = f[r] * c[r] + i[r] * c_bar[r]
                tanh_c[r] = _tanh(c_next[r])
                h_next[r] = o[r] * tanh_c[r]

            caches.append({
                "z": z, "f": f, "i": i, "c_bar": c_bar, "o": o,
                "c_prev": c, "c": c_next, "tanh_c": tanh_c, "h": h_next,
            })
            h = h_next
            c = c_next

        logit = self.by + sum(self.Wy[r] * h[r] for r in range(H))
        prob = _sigmoid(logit)
        return prob, caches

    def predict_proba(self, X: list[list[float]]) -> list[float]:
        return [self.forward_single(x)[0] for x in X]

    def fit(
        self,
        X_train: list[list[float]],
        y_train: list[int],
        X_val: list[list[float]],
        y_val: list[int],
        epochs: int = 40,
        lr: float = 0.015,
        batch_size: int = 32,
        l2_reg: float = 1e-4,
    ) -> list[dict[str, float]]:
        H = self.hidden_dim
        C = self.concat_dim
        rng = random.Random(self.seed)

        # Adam moments
        def zero_mat() -> list[list[float]]:
            return [[0.0] * C for _ in range(H)]

        m_params = {
            "Wf": zero_mat(), "Wi": zero_mat(), "Wc": zero_mat(), "Wo": zero_mat(),
            "bf": [0.0] * H, "bi": [0.0] * H, "bc": [0.0] * H, "bo": [0.0] * H,
            "Wy": [0.0] * H, "by": [0.0],
        }
        v_params = {
            "Wf": zero_mat(), "Wi": zero_mat(), "Wc": zero_mat(), "Wo": zero_mat(),
            "bf": [0.0] * H, "bi": [0.0] * H, "bc": [0.0] * H, "bo": [0.0] * H,
            "Wy": [0.0] * H, "by": [0.0],
        }
        beta1, beta2, eps = 0.9, 0.999, 1e-8
        step_t = 0
        history: list[dict[str, float]] = []

        indices = list(range(len(X_train)))
        for epoch in range(1, epochs + 1):
            rng.shuffle(indices)
            for start in range(0, len(indices), batch_size):
                batch_idx = indices[start:start + batch_size]
                bs = len(batch_idx)

                gWf, gWi, gWc, gWo = zero_mat(), zero_mat(), zero_mat(), zero_mat()
                gbf, gbi, gbc, gbo = [0.0] * H, [0.0] * H, [0.0] * H, [0.0] * H
                gWy = [0.0] * H
                gby = 0.0

                for idx in batch_idx:
                    prob, caches = self.forward_single(X_train[idx])
                    yt = float(y_train[idx])
                    dlogit = prob - yt  # d(BCE)/d(logit)

                    h_last = caches[-1]["h"]
                    gby += dlogit
                    dh_next = [0.0] * H
                    for r in range(H):
                        gWy[r] += dlogit * h_last[r]
                        dh_next[r] = dlogit * self.Wy[r]
                    dc_next = [0.0] * H

                    for t in range(LSTM_TIMESTEPS - 1, -1, -1):
                        cache = caches[t]
                        z = cache["z"]
                        f = cache["f"]
                        i = cache["i"]
                        c_bar = cache["c_bar"]
                        o = cache["o"]
                        c_prev = cache["c_prev"]
                        tanh_c = cache["tanh_c"]

                        dh_prev = [0.0] * H
                        dc_prev = [0.0] * H

                        for r in range(H):
                            dh = dh_next[r]
                            do_raw = dh * tanh_c[r] * o[r] * (1.0 - o[r])
                            dc = dh * o[r] * (1.0 - tanh_c[r] * tanh_c[r]) + dc_next[r]
                            df_raw = dc * c_prev[r] * f[r] * (1.0 - f[r])
                            di_raw = dc * c_bar[r] * i[r] * (1.0 - i[r])
                            dc_raw = dc * i[r] * (1.0 - c_bar[r] * c_bar[r])
                            dc_prev[r] = dc * f[r]

                            gbf[r] += df_raw
                            gbi[r] += di_raw
                            gbc[r] += dc_raw
                            gbo[r] += do_raw

                            wf_r, wi_r, wc_r, wo_r = self.Wf[r], self.Wi[r], self.Wc[r], self.Wo[r]
                            gwf_r, gwi_r, gwc_r, gwo_r = gWf[r], gWi[r], gWc[r], gWo[r]
                            for k in range(C):
                                zk = z[k]
                                gwf_r[k] += df_raw * zk
                                gwi_r[k] += di_raw * zk
                                gwc_r[k] += dc_raw * zk
                                gwo_r[k] += do_raw * zk
                                if k < H:
                                    dh_prev[k] += (
                                        df_raw * wf_r[k]
                                        + di_raw * wi_r[k]
                                        + dc_raw * wc_r[k]
                                        + do_raw * wo_r[k]
                                    )

                        dh_next = dh_prev
                        dc_next = dc_prev

                # Adam step dengan gradient clipping
                step_t += 1
                bc1 = 1.0 - (beta1 ** step_t)
                bc2 = 1.0 - (beta2 ** step_t)
                inv_bs = 1.0 / bs

                def update_vec(param: list[float], grad: list[float], key: str, reg: bool = False) -> None:
                    mp, vp = m_params[key], v_params[key]
                    for r in range(len(param)):
                        g = grad[r] * inv_bs + (l2_reg * param[r] if reg else 0.0)
                        g = max(-3.0, min(3.0, g))
                        mp[r] = beta1 * mp[r] + (1.0 - beta1) * g
                        vp[r] = beta2 * vp[r] + (1.0 - beta2) * (g * g)
                        m_hat = mp[r] / bc1
                        v_hat = vp[r] / bc2
                        param[r] -= lr * m_hat / (math.sqrt(v_hat) + eps)

                def update_mat(param: list[list[float]], grad: list[list[float]], key: str) -> None:
                    mp, vp = m_params[key], v_params[key]
                    for r in range(H):
                        pr, gr, mr, vr = param[r], grad[r], mp[r], vp[r]
                        for k in range(C):
                            g = gr[k] * inv_bs + l2_reg * pr[k]
                            g = max(-3.0, min(3.0, g))
                            mr[k] = beta1 * mr[k] + (1.0 - beta1) * g
                            vr[k] = beta2 * vr[k] + (1.0 - beta2) * (g * g)
                            pr[k] -= lr * (mr[k] / bc1) / (math.sqrt(vr[k] / bc2) + eps)

                update_mat(self.Wf, gWf, "Wf")
                update_mat(self.Wi, gWi, "Wi")
                update_mat(self.Wc, gWc, "Wc")
                update_mat(self.Wo, gWo, "Wo")
                update_vec(self.bf, gbf, "bf")
                update_vec(self.bi, gbi, "bi")
                update_vec(self.bc, gbc, "bc")
                update_vec(self.bo, gbo, "bo")
                update_vec(self.Wy, gWy, "Wy", reg=True)
                by_list = [self.by]
                update_vec(by_list, [gby], "by")
                self.by = by_list[0]

            # Evaluasi per epoch
            tr_probs = self.predict_proba(X_train)
            va_probs = self.predict_proba(X_val)
            tr_loss = -sum(
                y * math.log(max(1e-7, p)) + (1 - y) * math.log(max(1e-7, 1.0 - p))
                for y, p in zip(y_train, tr_probs)
            ) / len(y_train)
            va_loss = -sum(
                y * math.log(max(1e-7, p)) + (1 - y) * math.log(max(1e-7, 1.0 - p))
                for y, p in zip(y_val, va_probs)
            ) / len(y_val)
            tr_acc = sum(1 for y, p in zip(y_train, tr_probs) if (1 if p >= 0.5 else 0) == y) / len(y_train)
            va_acc = sum(1 for y, p in zip(y_val, va_probs) if (1 if p >= 0.5 else 0) == y) / len(y_val)
            history.append({
                "epoch": epoch,
                "train_loss": round(tr_loss, 4),
                "val_loss": round(va_loss, 4),
                "train_acc": round(tr_acc, 4),
                "val_acc": round(va_acc, 4),
            })

        return history

    def to_dict(self) -> dict[str, Any]:
        return {
            "input_dim": self.input_dim,
            "hidden_dim": self.hidden_dim,
            "Wf": self.Wf, "bf": self.bf,
            "Wi": self.Wi, "bi": self.bi,
            "Wc": self.Wc, "bc": self.bc,
            "Wo": self.Wo, "bo": self.bo,
            "Wy": self.Wy, "by": self.by,
        }

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> "LSTMPure":
        m = cls(input_dim=d["input_dim"], hidden_dim=d["hidden_dim"])
        m.Wf, m.bf = d["Wf"], d["bf"]
        m.Wi, m.bi = d["Wi"], d["bi"]
        m.Wc, m.bc = d["Wc"], d["bc"]
        m.Wo, m.bo = d["Wo"], d["bo"]
        m.Wy, m.by = d["Wy"], d["by"]
        return m


# ==============================================================================
# PIPELINE TRAINING & PREDIKSI CLI
# ==============================================================================
def run_training(
    n_estimators: int = 60,
    max_depth: int = 8,
    epochs: int = 40,
    lr: float = 0.015,
    test_size: float = 0.2,
) -> dict[str, Any]:
    t0 = time.time()
    rows = load_dataset(DATASET_PATH)
    train_rows, test_rows = stratified_split(rows, test_size=test_size, seed=42)
    scaler = fit_scaler(train_rows)

    X_train = [encode_row(r, scaler) for r in train_rows]
    y_train = [r["HeartDisease"] for r in train_rows]
    X_test = [encode_row(r, scaler) for r in test_rows]
    y_test = [r["HeartDisease"] for r in test_rows]

    # 1. Train Random Forest
    t_rf = time.time()
    rf = RandomForestPure(n_estimators=n_estimators, max_depth=max_depth, min_samples_split=4, seed=42)
    rf.fit(X_train, y_train)
    rf_probs = rf.predict_proba(X_test)
    rf_metrics = compute_metrics(y_test, rf_probs)
    rf_time = round(time.time() - t_rf, 3)

    # 2. Train LSTM
    t_lstm = time.time()
    lstm = LSTMPure(input_dim=LSTM_INPUT_DIM, hidden_dim=16, seed=42)
    history = lstm.fit(X_train, y_train, X_test, y_test, epochs=epochs, lr=lr, batch_size=32)
    lstm_probs = lstm.predict_proba(X_test)
    lstm_metrics = compute_metrics(y_test, lstm_probs)
    lstm_time = round(time.time() - t_lstm, 3)

    # 3. Ensemble Evaluation
    ens_probs = [(a + b) / 2.0 for a, b in zip(rf_probs, lstm_probs)]
    ens_metrics = compute_metrics(y_test, ens_probs)

    feature_importance = sorted(
        [{"feature": name, "importance": imp} for name, imp in zip(FEATURE_NAMES, rf.feature_importances)],
        key=lambda x: x["importance"],
        reverse=True,
    )

    # Dataset statistics
    pos_rows = [r for r in rows if r["HeartDisease"] == 1]
    neg_rows = [r for r in rows if r["HeartDisease"] == 0]
    dataset_summary = {
        "total_rows": len(rows),
        "train_rows": len(train_rows),
        "test_rows": len(test_rows),
        "positive_count": len(pos_rows),
        "negative_count": len(neg_rows),
        "features_raw": len(NUMERIC_COLS) + len(CAT_SCHEMA),
        "features_encoded": len(FEATURE_NAMES),
        "numeric_stats": {
            col: {
                "min": min(r[col] for r in rows),
                "max": max(r[col] for r in rows),
                "mean_all": round(sum(r[col] for r in rows) / len(rows), 2),
                "mean_pos": round(sum(r[col] for r in pos_rows) / len(pos_rows), 2),
                "mean_neg": round(sum(r[col] for r in neg_rows) / len(neg_rows), 2),
            }
            for col in NUMERIC_COLS
        },
        "sample_rows": rows[:15],
    }

    artifacts = {
        "metadata": {
            "dataset": "heart_dataset_bersih_16ade2e4.csv",
            "n_estimators": n_estimators,
            "max_depth": max_depth,
            "lstm_epochs": epochs,
            "lstm_lr": lr,
            "test_size": test_size,
            "rf_train_seconds": rf_time,
            "lstm_train_seconds": lstm_time,
            "total_seconds": round(time.time() - t0, 3),
        },
        "dataset_summary": dataset_summary,
        "scaler": scaler,
        "feature_names": FEATURE_NAMES,
        "metrics": {
            "random_forest": rf_metrics,
            "lstm": lstm_metrics,
            "ensemble": ens_metrics,
        },
        "feature_importance": feature_importance,
        "lstm_history": history,
        "models": {
            "random_forest_trees": rf.trees,
            "lstm_weights": lstm.to_dict(),
        },
    }

    with open(ARTIFACTS_PATH, "w", encoding="utf-8") as f:
        json.dump(artifacts, f)

    return artifacts


def predict_from_artifacts(patient: dict[str, Any]) -> dict[str, Any]:
    with open(ARTIFACTS_PATH, "r", encoding="utf-8") as f:
        artifacts = json.load(f)

    scaler = artifacts["scaler"]
    x_vec = encode_row(patient, scaler)

    # Random Forest prediction + tree vote count
    trees = artifacts["models"]["random_forest_trees"]
    tree_probs = [RandomForestPure._predict_tree(t, x_vec) for t in trees]
    rf_prob = sum(tree_probs) / len(trees)
    rf_pos_votes = sum(1 for p in tree_probs if p >= 0.5)

    # LSTM prediction + gate dynamics per timestep
    lstm = LSTMPure.from_dict(artifacts["models"]["lstm_weights"])
    lstm_prob, caches = lstm.forward_single(x_vec)

    step_names = [
        "1. Demografi & Tekanan",
        "2. Nyeri & Metabolik",
        "3. EKG & Detak Maks",
        "4. Latihan & Segmen ST",
    ]
    lstm_steps = []
    for t, cache in enumerate(caches):
        mean_forget = sum(cache["f"]) / len(cache["f"])
        mean_input = sum(cache["i"]) / len(cache["i"])
        mean_output = sum(cache["o"]) / len(cache["o"])
        hidden_norm = math.sqrt(sum(v * v for v in cache["h"]))
        lstm_steps.append({
            "step": step_names[t],
            "forget_gate": round(mean_forget, 4),
            "input_gate": round(mean_input, 4),
            "output_gate": round(mean_output, 4),
            "hidden_norm": round(hidden_norm, 4),
        })

    ensemble_prob = (rf_prob + lstm_prob) / 2.0
    if ensemble_prob >= 0.65:
        risk_category = "Risiko Tinggi"
    elif ensemble_prob >= 0.40:
        risk_category = "Risiko Sedang"
    else:
        risk_category = "Risiko Rendah"

    return {
        "random_forest": {
            "probability": round(rf_prob, 4),
            "prediction": 1 if rf_prob >= 0.5 else 0,
            "positive_trees": rf_pos_votes,
            "total_trees": len(trees),
        },
        "lstm": {
            "probability": round(lstm_prob, 4),
            "prediction": 1 if lstm_prob >= 0.5 else 0,
            "sequence_gates": lstm_steps,
        },
        "ensemble": {
            "probability": round(ensemble_prob, 4),
            "prediction": 1 if ensemble_prob >= 0.5 else 0,
            "risk_category": risk_category,
        },
    }


def main():
    parser = argparse.ArgumentParser(description="Prediksi Penyakit Jantung (Random Forest & LSTM)")
    parser.add_argument("--train", action="store_true", help="Latih ulang model RF & LSTM dari dataset CSV")
    parser.add_argument("--predict", type=str, help="JSON string data pasien untuk prediksi")
    parser.add_argument("--n-estimators", type=int, default=60)
    parser.add_argument("--max-depth", type=int, default=8)
    parser.add_argument("--epochs", type=int, default=40)
    parser.add_argument("--lr", type=float, default=0.015)
    parser.add_argument("--test-size", type=float, default=0.2)
    args = parser.parse_args()

    if args.train or not ARTIFACTS_PATH.exists():
        artifacts = run_training(
            n_estimators=args.n_estimators,
            max_depth=args.max_depth,
            epochs=args.epochs,
            lr=args.lr,
            test_size=args.test_size,
        )
        print(json.dumps({
            "status": "trained",
            "metadata": artifacts["metadata"],
            "metrics": artifacts["metrics"],
            "top_5_features": artifacts["feature_importance"][:5],
        }, indent=2))

    if args.predict:
        patient_data = json.loads(args.predict)
        result = predict_from_artifacts(patient_data)
        print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()

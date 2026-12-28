"""Purged Walk-Forward Calibrated 3-Model AI Meta-Predictor.

Combines the battle-tested ensemble design of gjhVV/stockList (RobustLR + ExtraTrees + Calibrated RBF-SVC)
with the strict zero-leakage Walk-Forward Brier/AUC guardrails of gjhVV/ai-duo.

Zero-leakage rules:
- Expanding window retraining every `retrain_step` trading days.
- Strict embargo gap (`embargo = horizon`) between training cutoff and prediction window so no
  forward label ever overlaps the test period.
- Activation uses only matured predictions from preceding folds. Live scores use the same schedule.
"""

from __future__ import annotations

import inspect
from dataclasses import dataclass
from typing import Any, Callable, Dict, List, Tuple

import numpy as np
import pandas as pd
from sklearn.ensemble import ExtraTreesClassifier
from sklearn.impute import SimpleImputer
from sklearn.kernel_approximation import Nystroem
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import brier_score_loss, roc_auc_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import RobustScaler, StandardScaler

from usuk_quant.config import EVOLUTION_POLICY
from usuk_quant.indicators.quant_signals import ML_FEATURE_COLS

ENS_WEIGHTS = (0.40, 0.30, 0.30)  # RobustLR, ExtraTrees, RBF-Nystroem Kernel LR


@dataclass
class PredictionReport:
    probs: np.ndarray                 # Strictly OOS probability series aligned to feat.index
    oos_auc: float
    oos_brier: float
    oos_samples: int
    model_status: str                 # "ACTIVE" | "SHADOW"
    latest_prob_pct: float
    active_mask: np.ndarray
    gate: dict

    @property
    def strategy_probs(self) -> np.ndarray:
        """NaN explicitly disables ML-only branches, including the reversal filter."""
        return np.where(self.active_mask, self.probs, np.nan)


@dataclass
class WalkForwardMLReport(PredictionReport):
    status_reason: str
    feature_importances: List[Dict[str, Any]]
    latest_top_drivers: List[Dict[str, Any]]

    def to_summary_dict(self) -> dict:
        return {
            "oos_auc": round(self.oos_auc, 4),
            "oos_brier": round(self.oos_brier, 4),
            "oos_samples": int(self.oos_samples),
            "model_status": self.model_status,
            "status_reason": self.status_reason,
            "activation_gate": self.gate,
            "latest_prob_pct": round(self.latest_prob_pct, 1),
            "feature_importances": self.feature_importances[:10],
            "latest_top_drivers": self.latest_top_drivers[:4],
        }


def _make_logistic(alpha_val: float = 5.0) -> LogisticRegression:
    """Compatible with both scikit-learn 1.10+ (alpha/C) and older versions."""
    params = inspect.signature(LogisticRegression.__init__).parameters
    if "alpha" in params:
        return LogisticRegression(alpha=alpha_val, max_iter=600, random_state=42)
    return LogisticRegression(C=1.0 / alpha_val, max_iter=600, random_state=42)


def _build_ensemble() -> Tuple[Pipeline, Pipeline, Pipeline]:
    m_lr = Pipeline(
        [
            ("imp", SimpleImputer(strategy="median")),
            ("sc", RobustScaler()),
            ("clf", _make_logistic(alpha_val=5.0)),
        ]
    )
    m_et = Pipeline(
        [
            ("imp", SimpleImputer(strategy="median")),
            (
                "clf",
                ExtraTreesClassifier(
                    n_estimators=100,
                    max_depth=5,
                    min_samples_leaf=12,
                    random_state=42,
                    n_jobs=1,
                ),
            ),
        ]
    )
    m_rbf = Pipeline(
        [
            ("imp", SimpleImputer(strategy="median")),
            ("sc", StandardScaler()),
            ("nystroem", Nystroem(kernel="rbf", gamma=0.05, n_components=75, random_state=42)),
            ("clf", _make_logistic(alpha_val=4.0)),
        ]
    )
    return m_lr, m_et, m_rbf


def _compute_forward_labels(feat: pd.DataFrame, horizon: int = 20, leverage: float = 3.0) -> np.ndarray:
    """Forward Safe-Compounding Regime label for leveraged ETFs (mathematically predictable via vol clustering):
    y[t] = 1 (Safe Compounding) if over the next `horizon` trading days:
      1) Underlying realized annualized volatility stays below the leverage danger ceiling, AND
      2) Underlying does not suffer a severe drawdown crash (min return > -6.5%) OR ends positive with moderate vol.
    y[t] = 0 (Vol-Drag / Crash Danger) otherwise.
    Last `horizon` rows are np.nan (unmatured).
    """
    u_closes = feat["u_close"].to_numpy(dtype=float)
    n = len(u_closes)
    y = np.full(n, np.nan, dtype=float)
    # Tighter volatility ceiling for higher leverage (5x ETP decays 2.8x faster than 3x!)
    vol_ceiling = 22.0 if leverage >= 4.5 else (26.0 if leverage >= 3.5 else 29.0)
    dd_floor = -0.055 if leverage >= 4.5 else -0.068

    for i in range(0, n - horizon):
        u0 = u_closes[i]
        if u0 <= 0:
            continue
        seg = u_closes[i:i + horizon + 1]
        log_r = np.diff(np.log(np.maximum(1e-9, seg)))
        fwd_vol_ann = float(np.std(log_r, ddof=0) * np.sqrt(252.0) * 100.0)
        fwd_ret = (seg[-1] / u0) - 1.0
        fwd_min = (float(np.min(seg[1:])) / u0) - 1.0

        safe_vol = fwd_vol_ann <= vol_ceiling
        no_crash = fwd_min > dd_floor
        strong_up = fwd_ret >= 0.025 and fwd_min > (dd_floor * 1.35)
        y[i] = 1.0 if ((safe_vol and no_crash) or strong_up) else 0.0
    return y


def _fit_and_predict_ensemble(
    X_train: np.ndarray, y_train: np.ndarray, X_test: np.ndarray
) -> Tuple[np.ndarray, Tuple[Pipeline, Pipeline, Pipeline]]:
    m_lr, m_et, m_rbf = _build_ensemble()
    m_lr.fit(X_train, y_train)
    m_et.fit(X_train, y_train)
    m_rbf.fit(X_train, y_train)

    p_lr = m_lr.predict_proba(X_test)[:, 1]
    p_et = m_et.predict_proba(X_test)[:, 1]
    p_rbf = m_rbf.predict_proba(X_test)[:, 1]
    p_ens = ENS_WEIGHTS[0] * p_lr + ENS_WEIGHTS[1] * p_et + ENS_WEIGHTS[2] * p_rbf
    return np.clip(p_ens, 0.02, 0.98), (m_lr, m_et, m_rbf)


def _quality(y: np.ndarray, raw: np.ndarray) -> tuple[int, float, float]:
    valid = np.isfinite(y) & np.isfinite(raw)
    count = int(valid.sum())
    if count < 40 or np.unique(y[valid]).size < 2:
        return count, 0.50, 0.25
    return count, float(roc_auc_score(y[valid], raw[valid])), float(brier_score_loss(y[valid], raw[valid]))


def _walk_forward(
    X: np.ndarray, y: np.ndarray, fit: Callable, horizon: int, embargo: int,
    min_train_rows: int, retrain_step: int, max_train_window: int, min_labels: int,
) -> tuple[dict, tuple]:
    """Gate each block before scoring it. Shadow forecasts still accrue validation evidence."""
    if min(horizon, min_train_rows, retrain_step, max_train_window) <= 0 or embargo < 0 or not len(y):
        raise ValueError("Invalid walk-forward window or empty input")
    warmup, gap = 210, max(horizon, embargo)
    raw = np.full(len(y), np.nan)
    active = np.zeros(len(y), dtype=bool)
    models = ()
    gate = {"samples": 0, "auc": 0.5, "brier": 0.25}
    for start in range(warmup + min_train_rows + gap, len(y), retrain_step):
        end = start - gap
        train = slice(max(warmup, end - max_train_window), end)
        valid = np.isfinite(y[train])
        labels = y[train][valid].astype(int)
        models = ()
        count, auc, brier = _quality(y[:end], raw[:end])
        gate = {"samples": count, "auc": round(auc, 4), "brier": round(brier, 4)}
        if len(labels) < min_labels or np.unique(labels).size < 2:
            continue
        block = slice(start, start + retrain_step)
        raw[block], models = fit(X[train][valid], labels, X[block])
        active[block] = count >= 60 and auc >= 0.515 and brier <= EVOLUTION_POLICY["ml_max_brier_score"]

    # Full-period metrics are diagnostics only. They cannot switch earlier signals on or off.
    samples, auc, brier = _quality(y, raw)
    probs = np.where(active, raw, 0.5)
    return dict(probs=probs, active_mask=active, gate=gate, oos_samples=samples, oos_auc=auc,
                oos_brier=brier, model_status="ACTIVE" if active[-1] else "SHADOW",
                latest_prob_pct=float(probs[-1] * 100.0)), models


def run_purged_walk_forward_ml(
    feat: pd.DataFrame,
    leverage: float = 3.0,
    horizon: int = EVOLUTION_POLICY["ml_horizon_days"],
    embargo: int = EVOLUTION_POLICY["ml_embargo_days"],
    min_train_rows: int = EVOLUTION_POLICY["ml_min_train_rows"],
    retrain_step: int = 126,
    max_train_window: int = 1500,
) -> WalkForwardMLReport:
    """Train & predict strictly out-of-sample probabilities via Purged Walk-Forward."""
    feature_names = [c for c, _ in ML_FEATURE_COLS]
    feature_labels = {c: lbl for c, lbl in ML_FEATURE_COLS}

    X = feat[feature_names].replace([np.inf, -np.inf], np.nan).to_numpy(dtype=float)
    y = _compute_forward_labels(feat, horizon=horizon, leverage=leverage)

    report, models = _walk_forward(
        X, y, _fit_and_predict_ensemble, horizon, embargo, min_train_rows, retrain_step, max_train_window, 120,
    )
    gate = report["gate"]
    reason = (f"최근 재학습 시점 {report['model_status']} "
              f"(확정 표본 {gate['samples']}건, AUC {gate['auc']:.3f}, Brier {gate['brier']:.3f})")
    importances: List[Dict[str, Any]] = []
    latest_drivers: List[Dict[str, Any]] = []
    if models:
        m_lr, m_et, _ = models
        # Blended interpretable importance: signed LR coef + ExtraTrees impurity magnitude
        lr_coef = np.asarray(m_lr.named_steps["clf"].coef_[0], dtype=float)
        et_imp = np.asarray(m_et.named_steps["clf"].feature_importances_, dtype=float)
        lr_norm = lr_coef / max(1e-9, float(np.max(np.abs(lr_coef))))
        et_norm = et_imp / max(1e-9, float(np.max(et_imp)))

        # Compute latest standardized feature z-contributions for today's top drivers
        imp_step = m_lr.named_steps["imp"]
        sc_step = m_lr.named_steps["sc"]
        x_last_scaled = sc_step.transform(imp_step.transform(X[-1:]))[0]

        for j, fname in enumerate(imp_step.get_feature_names_out(feature_names)):
            blended_mag = 0.55 * abs(float(lr_norm[j])) + 0.45 * float(et_norm[j])
            sign = 1.0 if lr_coef[j] >= 0 else -1.0
            signed_w = round(sign * blended_mag, 4)
            importances.append(
                {
                    "feature": fname,
                    "label": feature_labels[fname],
                    "weight": signed_w,
                    "abs_weight": round(blended_mag, 4),
                    "direction": "positive" if signed_w >= 0 else "negative",
                }
            )
            contrib = float(lr_coef[j] * np.clip(x_last_scaled[j], -3.0, 3.0))
            latest_drivers.append(
                {
                    "feature": fname,
                    "label": feature_labels[fname],
                    "value": round(float(feat[fname].iloc[-1]), 2),
                    "contribution": round(contrib, 3),
                    "direction": "bullish" if contrib >= 0 else "bearish",
                }
            )

        importances.sort(key=lambda d: d["abs_weight"], reverse=True)
        latest_drivers.sort(key=lambda d: abs(d["contribution"]), reverse=True)

    return WalkForwardMLReport(
        **report, status_reason=reason, feature_importances=importances, latest_top_drivers=latest_drivers,
    )


@dataclass
class MetaLabelReport(PredictionReport):
    def to_summary_dict(self) -> dict:
        return {
            "meta_oos_auc": round(self.oos_auc, 4),
            "meta_oos_brier": round(self.oos_brier, 4),
            "meta_oos_samples": int(self.oos_samples),
            "meta_status": self.model_status,
            "meta_activation_gate": self.gate,
            "latest_meta_prob_pct": round(self.latest_prob_pct, 1),
        }


def run_purged_walk_forward_meta_ml(
    feat: pd.DataFrame,
    leverage: float = 3.0,
    horizon: int = 10,
    embargo: int = 10,
    min_train_rows: int = 240,
    retrain_step: int = 126,
    max_train_window: int = 1500,
) -> MetaLabelReport:
    """Purged Walk-Forward Meta-Labeler (López de Prado) for dynamic bet-sizing on active signals.

    Label y_meta[t] = 1 on primary candidate bars (bull trend or oversold dip) if over the next
    `horizon` trading days the trade achieves a positive return without breaching a stop-out floor.
    Strictly purged with `embargo = horizon` so no label window ever leaks into test bars.
    """
    n = len(feat)
    feature_names = [c for c, _ in ML_FEATURE_COLS if c in feat.columns]
    X = feat[feature_names].replace([np.inf, -np.inf], np.nan).to_numpy(dtype=float)

    u_close = feat["u_close"].to_numpy(dtype=float)
    d200 = feat["u_dist_sma200_pct"].to_numpy(dtype=float)
    r2 = feat["u_rsi2"].to_numpy(dtype=float)
    active_candidate = (d200 >= -2.5) | (r2 <= 18.0)

    vol_ceil = 21.0 if leverage >= 4.5 else (25.0 if leverage >= 3.5 else 28.0)
    dd_stop = -0.038 if leverage >= 4.5 else (-0.045 if leverage >= 3.5 else -0.052)
    y = np.full(n, np.nan, dtype=float)
    for i in range(0, n - horizon):
        if not active_candidate[i] or u_close[i] <= 0.0:
            continue
        seg = u_close[i:i + horizon + 1]
        lr = np.diff(np.log(np.maximum(1e-9, seg)))
        v10 = float(np.std(lr, ddof=0) * np.sqrt(252.0) * 100.0)
        fwd_min = (float(np.min(seg[1:])) / u_close[i]) - 1.0
        y[i] = 1.0 if (fwd_min > dd_stop and v10 <= vol_ceil) else 0.0

    def _fit_meta(X_tr: np.ndarray, y_tr: np.ndarray, X_te: np.ndarray) -> tuple[np.ndarray, tuple]:
        m1 = Pipeline([("imp", SimpleImputer(strategy="median")), ("sc", RobustScaler()), ("clf", _make_logistic(alpha_val=6.0))])
        m2 = Pipeline([("imp", SimpleImputer(strategy="median")), ("clf", ExtraTreesClassifier(n_estimators=60, max_depth=4, min_samples_leaf=14, random_state=42, n_jobs=1))])
        m1.fit(X_tr, y_tr)
        m2.fit(X_tr, y_tr)
        return np.clip(0.55 * m1.predict_proba(X_te)[:, 1] + 0.45 * m2.predict_proba(X_te)[:, 1], 0.05, 0.95), ()

    report, _ = _walk_forward(
        X, y, _fit_meta, horizon, embargo, min_train_rows, retrain_step, max_train_window, 100,
    )
    return MetaLabelReport(**report)

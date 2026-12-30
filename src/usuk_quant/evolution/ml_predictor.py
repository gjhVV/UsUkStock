"""Purged Walk-Forward Calibrated 3-Model AI Meta-Predictor.

Combines the battle-tested ensemble design of gjhVV/stockList (RobustLR + ExtraTrees + Calibrated RBF-SVC)
with the strict zero-leakage Walk-Forward Brier/AUC guardrails of gjhVV/ai-duo.

Zero-leakage rules:
- Expanding window retraining every `retrain_step` trading days.
- Strict embargo gap (`embargo = horizon`) between training cutoff and prediction window so no
  forward label ever overlaps the test period.
- Latest live model trained on all matured labeled rows (up to `N - horizon`) to score today's market.
"""

from __future__ import annotations

import inspect
from dataclasses import dataclass
from typing import Any, Dict, List, Tuple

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
class WalkForwardMLReport:
    probs: np.ndarray                 # Strictly OOS probability series aligned to feat.index
    oos_auc: float
    oos_brier: float
    oos_samples: int
    model_status: str                 # "ACTIVE" | "SHADOW"
    status_reason: str
    latest_prob_pct: float
    feature_importances: List[Dict[str, Any]]
    latest_top_drivers: List[Dict[str, Any]]
    oos_base_rate: float = 0.5
    oos_brier_skill: float = 0.0

    def to_summary_dict(self) -> dict:
        return {
            "oos_auc": round(self.oos_auc, 4),
            "oos_brier": round(self.oos_brier, 4),
            "oos_base_rate": round(self.oos_base_rate, 4),
            "oos_brier_skill": round(self.oos_brier_skill, 4),
            "oos_samples": int(self.oos_samples),
            "model_status": self.model_status,
            "status_reason": self.status_reason,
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


def _compute_brier_skill(y_true: np.ndarray, oos_brier: float) -> Tuple[float, float]:
    """Return (base_rate, brier_skill_score) against a constant base-rate baseline."""
    base_rate = float(np.mean(y_true))
    naive_brier = base_rate * (1.0 - base_rate)
    if naive_brier <= 1e-12:
        return base_rate, 0.0
    return base_rate, float(1.0 - (oos_brier / naive_brier))


def _live_train_mask(y: np.ndarray, warmup: int, embargo_gap: int, max_train_window: int) -> np.ndarray:
    """Select matured rows strictly within the rolling `max_train_window` and embargo used in walk-forward."""
    n = len(y)
    train_end = max(warmup, n - max(0, embargo_gap))
    train_start = max(warmup, train_end - max_train_window)
    mask = np.zeros(n, dtype=bool)
    if train_start < train_end:
        mask[train_start:train_end] = np.isfinite(y[train_start:train_end])
    return mask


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
    n = len(feat)
    feature_names = [c for c, _ in ML_FEATURE_COLS]
    feature_labels = {c: lbl for c, lbl in ML_FEATURE_COLS}

    X = feat[feature_names].replace([np.inf, -np.inf], np.nan).to_numpy(dtype=float)
    y = _compute_forward_labels(feat, horizon=horizon, leverage=leverage)

    oos_probs = np.full(n, 0.5, dtype=float)
    oos_mask = np.zeros(n, dtype=bool)

    # Warmup first 200 bars (SMA200 stabilized)
    warmup = min(210, max(60, n // 6))
    first_pred_start = warmup + min_train_rows + embargo

    if first_pred_start < n:
        for test_start in range(first_pred_start, n, retrain_step):
            test_end = min(n, test_start + retrain_step)
            train_end = test_start - embargo
            train_start = max(warmup, train_end - max_train_window)
            X_tr = X[train_start:train_end]
            y_tr = y[train_start:train_end]
            valid_tr = np.isfinite(y_tr)
            X_tr = X_tr[valid_tr]
            y_tr = y_tr[valid_tr].astype(int)

            if len(y_tr) < 120 or len(np.unique(y_tr)) < 2:
                continue

            X_te = X[test_start:test_end]
            preds, _ = _fit_and_predict_ensemble(X_tr, y_tr, X_te)
            oos_probs[test_start:test_end] = preds
            oos_mask[test_start:test_end] = True

    # Score OOS quality strictly on matured OOS rows
    eval_mask = oos_mask & np.isfinite(y)
    oos_samples = int(np.sum(eval_mask))
    if oos_samples >= 40 and len(np.unique(y[eval_mask])) >= 2:
        y_true = y[eval_mask].astype(int)
        p_eval = oos_probs[eval_mask]
        oos_auc = float(roc_auc_score(y_true, p_eval))
        oos_brier = float(brier_score_loss(y_true, p_eval))
        oos_base_rate, oos_brier_skill = _compute_brier_skill(y_true, oos_brier)
    else:
        oos_auc = 0.50
        oos_brier = 0.25
        oos_base_rate = 0.50
        oos_brier_skill = 0.0

    # Guardrail verdict (inspired by ai-duo/docs/ML_EVOLUTION.md)
    max_brier = float(EVOLUTION_POLICY["ml_max_brier_score"])
    if oos_samples < 60:
        status = "SHADOW"
        reason = f"OOS 검증 표본 부족({oos_samples}건 < 60건) — SHADOW 모드 유지"
    elif oos_brier > max_brier or oos_auc < 0.515:
        status = "SHADOW"
        reason = f"가드레일 미충족 (OOS AUC={oos_auc:.3f}, Brier={oos_brier:.3f} > {max_brier:.2f}) — SHADOW 방어"
        # Neutralize probabilities when in SHADOW so unproven ML never degrades execution
        oos_probs = np.full(n, 0.5, dtype=float)
    else:
        status = "ACTIVE"
        bss_note = " · 기본비율 대비 캘리브레이션 주의" if oos_brier_skill <= 0.0 else ""
        reason = (
            f"Purged Walk-Forward 통과 (OOS AUC={oos_auc:.3f}, Brier={oos_brier:.3f}, "
            f"BSS={oos_brier_skill:+.3f}, N={oos_samples}){bss_note}"
        )

    # Fit final live model using the same rolling max_train_window and embargo as walk-forward
    importances: List[Dict[str, Any]] = []
    latest_drivers: List[Dict[str, Any]] = []
    matured_valid = _live_train_mask(
        y,
        warmup=warmup,
        embargo_gap=max(horizon, embargo),
        max_train_window=max_train_window,
    )
    if int(np.sum(matured_valid)) >= 120 and len(np.unique(y[matured_valid])) >= 2:
        X_all = X[matured_valid]
        y_all = y[matured_valid].astype(int)
        latest_pred, live_models = _fit_and_predict_ensemble(X_all, y_all, X[-1:])
        m_lr, m_et, _ = live_models
        if status == "ACTIVE":
            oos_probs[-1] = float(latest_pred[0])

        # Blended interpretable importance: signed LR coef + ExtraTrees impurity magnitude
        lr_coef = np.asarray(m_lr.named_steps["clf"].coef_[0], dtype=float)
        et_imp = np.asarray(m_et.named_steps["clf"].feature_importances_, dtype=float)
        lr_norm = lr_coef / max(1e-9, float(np.max(np.abs(lr_coef))))
        et_norm = et_imp / max(1e-9, float(np.max(et_imp)))

        # Compute latest standardized feature z-contributions for today's top drivers
        imp_step = m_lr.named_steps["imp"]
        sc_step = m_lr.named_steps["sc"]
        x_last_scaled = sc_step.transform(imp_step.transform(X[-1:]))[0]

        for j, fname in enumerate(feature_names):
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
        probs=oos_probs,
        oos_auc=oos_auc,
        oos_brier=oos_brier,
        oos_samples=oos_samples,
        model_status=status,
        status_reason=reason,
        latest_prob_pct=float(oos_probs[-1] * 100.0),
        feature_importances=importances,
        latest_top_drivers=latest_drivers,
        oos_base_rate=oos_base_rate,
        oos_brier_skill=oos_brier_skill,
    )


@dataclass
class MetaLabelReport:
    probs: np.ndarray                 # Strictly OOS Meta-Label bet-sizing probability [0..1]
    oos_auc: float
    oos_brier: float
    oos_samples: int
    model_status: str                 # "ACTIVE" | "SHADOW"
    latest_prob_pct: float
    oos_base_rate: float = 0.5
    oos_brier_skill: float = 0.0

    def to_summary_dict(self) -> dict:
        return {
            "meta_oos_auc": round(self.oos_auc, 4),
            "meta_oos_brier": round(self.oos_brier, 4),
            "meta_oos_base_rate": round(self.oos_base_rate, 4),
            "meta_oos_brier_skill": round(self.oos_brier_skill, 4),
            "meta_oos_samples": int(self.oos_samples),
            "meta_status": self.model_status,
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
    `horizon` trading days the underlying stays above the stop-out floor and below the volatility ceiling.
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

    oos_probs = np.full(n, 0.5, dtype=float)
    oos_mask = np.zeros(n, dtype=bool)
    warmup = min(210, max(60, n // 6))
    first_pred_start = warmup + min_train_rows + embargo

    def _fit_meta(X_tr: np.ndarray, y_tr: np.ndarray, X_te: np.ndarray) -> np.ndarray:
        m1 = Pipeline([("imp", SimpleImputer(strategy="median")), ("sc", RobustScaler()), ("clf", _make_logistic(alpha_val=6.0))])
        m2 = Pipeline([("imp", SimpleImputer(strategy="median")), ("clf", ExtraTreesClassifier(n_estimators=60, max_depth=4, min_samples_leaf=14, random_state=42, n_jobs=1))])
        m1.fit(X_tr, y_tr)
        m2.fit(X_tr, y_tr)
        return np.clip(0.55 * m1.predict_proba(X_te)[:, 1] + 0.45 * m2.predict_proba(X_te)[:, 1], 0.05, 0.95)

    if first_pred_start < n:
        for test_start in range(first_pred_start, n, retrain_step):
            test_end = min(n, test_start + retrain_step)
            train_end = test_start - embargo
            train_start = max(warmup, train_end - max_train_window)
            X_tr = X[train_start:train_end]
            y_tr = y[train_start:train_end]
            valid_tr = np.isfinite(y_tr)
            X_tr = X_tr[valid_tr]
            y_tr = y_tr[valid_tr].astype(int)
            if len(y_tr) < 100 or len(np.unique(y_tr)) < 2:
                continue
            oos_probs[test_start:test_end] = _fit_meta(X_tr, y_tr, X[test_start:test_end])
            oos_mask[test_start:test_end] = True

    eval_mask = oos_mask & np.isfinite(y)
    oos_samples = int(np.sum(eval_mask))
    if oos_samples >= 40 and len(np.unique(y[eval_mask])) >= 2:
        y_eval = y[eval_mask].astype(int)
        oos_auc = float(roc_auc_score(y_eval, oos_probs[eval_mask]))
        oos_brier = float(brier_score_loss(y_eval, oos_probs[eval_mask]))
        oos_base_rate, oos_brier_skill = _compute_brier_skill(y_eval, oos_brier)
    else:
        oos_auc = 0.50
        oos_brier = 0.25
        oos_base_rate = 0.50
        oos_brier_skill = 0.0

    max_brier = float(EVOLUTION_POLICY["ml_max_brier_score"])
    if oos_samples >= 60 and oos_brier <= max_brier and oos_auc >= 0.515:
        status = "ACTIVE"
        matured = _live_train_mask(
            y,
            warmup=warmup,
            embargo_gap=max(horizon, embargo),
            max_train_window=max_train_window,
        )
        if int(np.sum(matured)) >= 100 and len(np.unique(y[matured])) >= 2:
            oos_probs[-1] = float(_fit_meta(X[matured], y[matured].astype(int), X[-1:])[0])
    else:
        status = "SHADOW"
        oos_probs = np.full(n, 0.5, dtype=float)

    return MetaLabelReport(
        probs=oos_probs,
        oos_auc=oos_auc,
        oos_brier=oos_brier,
        oos_samples=oos_samples,
        model_status=status,
        latest_prob_pct=float(oos_probs[-1] * 100.0),
        oos_base_rate=oos_base_rate,
        oos_brier_skill=oos_brier_skill,
    )

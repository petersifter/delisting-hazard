from __future__ import annotations

import numpy as np
import pandas as pd
from lifelines import CoxTimeVaryingFitter
from lifelines.utils import concordance_index

from delisting.features import FEATURES

WINSOR = (0.01, 0.99)


def fit_bounds(train: pd.DataFrame, cols: list[str] = FEATURES) -> pd.DataFrame:
    return train[cols].quantile(list(WINSOR))


def apply_bounds(df: pd.DataFrame, bounds: pd.DataFrame) -> pd.DataFrame:
    """Clip to the training 1st and 99th percentiles and rescale that range to [0, 1]."""
    out = df.copy()
    lo, hi = bounds.iloc[0], bounds.iloc[1]
    out[bounds.columns] = out[bounds.columns].clip(lo, hi, axis=1)
    out[bounds.columns] = (out[bounds.columns] - lo) / (hi - lo).replace(0, np.nan)
    return out


def fit_cox(
    train: pd.DataFrame, penalizer: float = 0.01, features: list[str] | None = None
) -> CoxTimeVaryingFitter:
    features = features or FEATURES
    model = CoxTimeVaryingFitter(penalizer=penalizer)
    model.fit(
        train[["permno", "start", "stop", "event", *features]],
        id_col="permno",
        event_col="event",
        start_col="start",
        stop_col="stop",
        show_progress=False,
    )
    return model


def hazard_ratios(model: CoxTimeVaryingFitter) -> pd.DataFrame:
    s = model.summary
    return pd.DataFrame(
        {
            "hazard_ratio": np.exp(s["coef"]),
            "ci_low": np.exp(s["coef lower 95%"]),
            "ci_high": np.exp(s["coef upper 95%"]),
            "p": s["p"],
        }
    ).sort_values("hazard_ratio", ascending=False)


def per_sd_ratios(model: CoxTimeVaryingFitter, train: pd.DataFrame) -> pd.Series:
    cols = list(model.params_.index)
    return np.exp(model.params_ * train[cols].std())


def risk_scores(model: CoxTimeVaryingFitter, panel: pd.DataFrame) -> pd.DataFrame:
    scored = panel.copy()
    cols = list(model.params_.index)
    scored["risk"] = np.asarray(panel[cols]) @ np.asarray(model.params_)
    return scored.groupby("permno").last().reset_index()


def evaluate(model: CoxTimeVaryingFitter, test: pd.DataFrame) -> float:
    last = risk_scores(model, test)
    return float(concordance_index(last["stop"], -last["risk"], last["event"]))

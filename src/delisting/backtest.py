from __future__ import annotations

import numpy as np
import pandas as pd

from delisting.features import FEATURES
from delisting.model import apply_bounds, fit_bounds, fit_cox

COST_BPS = 50

REFIT_YEARS = 3
BURN_IN_YEARS = 20

MIN_PRICE = 5
MIN_CAP = 100_000  # mthcap is in thousands of dollars

MISSING_FAILURE_RETURN = -0.30  # Shumway (1997)


def walk_forward_scores(panel: pd.DataFrame, refit_years: int = REFIT_YEARS) -> pd.DataFrame:
    years = sorted(panel["date"].dt.year.unique())
    first = years[0] + BURN_IN_YEARS
    scored = []

    for year in range(first, years[-1] + 1, refit_years):
        train = panel[panel["date"].dt.year < year]
        ahead = panel[panel["date"].dt.year.between(year, year + refit_years - 1)]
        if ahead.empty or train["event"].sum() < 100:
            continue

        bounds = fit_bounds(train)
        model = fit_cox(apply_bounds(train, bounds))

        block = apply_bounds(ahead, bounds)
        block["risk"] = np.asarray(block[FEATURES]) @ np.asarray(model.params_)
        scored.append(block[["permno", "date", "risk", "event"]])
        print(f"  {year}-{year + refit_years - 1}: trained on {len(train):,} rows")

    return pd.concat(scored, ignore_index=True)


def holdings(scored: pd.DataFrame, monthly: pd.DataFrame) -> pd.DataFrame:
    m = monthly.sort_values(["permno", "date"])
    g = m.groupby("permno")
    m = m.assign(prc_lag=g["mthprc"].shift(1), cap_lag=g["mthcap"].shift(1))
    cols = ["permno", "date", "ret", "mthprc", "mthcap", "prc_lag", "cap_lag"]
    # scores use data through t-1, so they pair with month t's return
    df = scored[["permno", "date", "risk"]].merge(m[cols], on=["permno", "date"], how="inner")
    return df.dropna(subset=["ret", "risk"]).reset_index(drop=True)


def add_delisting_months(df: pd.DataFrame, delists: pd.DataFrame) -> pd.DataFrame:
    """Hold a stock one more month when its monthly data stops the month before it delists."""
    events = delists.drop_duplicates(subset=["permno"], keep="last")
    last = df.loc[df.groupby("permno")["date"].idxmax()]
    last = last.merge(events[["permno", "delist_date", "delret", "outcome"]], on="permno")
    last["month"] = last["date"].dt.to_period("M") + 1
    month_end = df.groupby(df["date"].dt.to_period("M"))["date"].max()
    in_sample = last["month"].isin(month_end.index)
    last = last[last["delist_date"].dt.to_period("M").eq(last["month"]) & in_sample]

    failed = last["outcome"].eq("failure")
    fallback = pd.Series(np.where(failed, MISSING_FAILURE_RETURN, 0.0), index=last.index)
    extra = pd.DataFrame(
        {
            "permno": last["permno"],
            "date": last["month"].map(month_end),
            "risk": last["risk"],
            "ret": last["delret"].fillna(fallback),
            "prc_lag": last["mthprc"],
            "cap_lag": last["mthcap"],
        }
    )
    missing = int((failed & last["delret"].isna()).sum())
    print(f"added {len(extra):,} delisting months, {missing:,} failures without a delisting return")
    return pd.concat([df, extra], ignore_index=True)


def assign_deciles(df: pd.DataFrame, n: int = 10) -> pd.DataFrame:
    out = df.copy()
    out["decile"] = out.groupby("date")["risk"].transform(
        lambda s: pd.qcut(s.rank(method="first"), n, labels=False, duplicates="drop") + 1
    )
    return out


def tradeable(df: pd.DataFrame) -> pd.DataFrame:
    keep = df[(df["prc_lag"] >= MIN_PRICE) & (df["cap_lag"] >= MIN_CAP)]
    return assign_deciles(keep)


def decile_returns(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    ew = df.pivot_table(index="date", columns="decile", values="ret", aggfunc="mean")
    w = df.dropna(subset=["cap_lag"])
    w = w.assign(wr=w["ret"] * w["cap_lag"])
    sums = w.pivot_table(index="date", columns="decile", values=["wr", "cap_lag"], aggfunc="sum")
    return ew, sums["wr"] / sums["cap_lag"]


def turnover(df: pd.DataFrame, decile: int) -> float:
    """Average share of the decile's value in stocks it didn't hold the month before."""
    d = df[df["decile"] == decile].dropna(subset=["cap_lag"])
    d = d.assign(w=d["cap_lag"] / d.groupby("date")["cap_lag"].transform("sum"))
    shares, held = [], None
    for _, month in d.groupby("date"):
        if held is not None:
            shares.append(month.loc[~month["permno"].isin(held), "w"].sum())
        held = set(month["permno"])
    return float(np.mean(shares))


def monthly_cost(turnover_share: float) -> float:
    # replacing a stock is one sale and one purchase
    return 2 * turnover_share * COST_BPS / 10_000


def performance(returns: pd.Series, cost_per_month: float = 0.0) -> dict[str, float]:
    net = returns - cost_per_month
    equity = (1 + net).cumprod()
    drawdown = equity / equity.cummax() - 1
    ann_return = (1 + net).prod() ** (12 / len(net)) - 1
    ann_vol = net.std() * np.sqrt(12)
    max_dd = drawdown.min()
    return {
        "ann_return_%": 100 * ann_return,
        "ann_vol_%": 100 * ann_vol,
        "sharpe": ann_return / ann_vol if ann_vol else np.nan,
        "max_drawdown_%": 100 * max_dd,
        "calmar": ann_return / abs(max_dd) if max_dd else np.nan,
        "hit_rate_%": 100 * (net > 0).mean(),
        "skew": net.skew(),
        "months": len(net),
    }

from __future__ import annotations

import numpy as np
import pandas as pd

from delisting import backtest, diagnostics, plots
from delisting.factors import alpha, load_factors
from delisting.features import FEATURES, counting_process, time_split
from delisting.load import load_delists, load_monthly
from delisting.model import (
    apply_bounds,
    evaluate,
    fit_bounds,
    fit_cox,
    hazard_ratios,
    per_sd_ratios,
)

pd.set_option("display.width", 200)


def section(title: str) -> None:
    print(f"\n== {title}")


def sharpe(returns: pd.Series) -> float:
    return float(returns.mean() / returns.std() * np.sqrt(12))


def main() -> None:
    section("Sample")
    monthly = load_monthly()
    delists = load_delists()
    print(f"after duplicates: {len(monthly):,} rows, {monthly['permno'].nunique():,} securities")
    print(
        f"delisting file: {len(delists):,} events, last on {delists['delist_date'].max():%Y-%m-%d}"
    )
    last_outcome = delists.drop_duplicates(subset=["permno"], keep="last")[["permno", "outcome"]]
    securities = monthly[["permno"]].drop_duplicates().merge(last_outcome, on="permno", how="left")
    print(securities["outcome"].fillna("no delisting record").value_counts().to_string())
    no_record = securities["outcome"].isna()
    print(f"no delisting record: {100 * no_record.mean():.1f}% of securities")

    failure = counting_process(monthly, delists, "failure")
    merger = counting_process(monthly, delists, "merger")
    print(
        f"panel: {len(failure):,} rows, {failure['permno'].nunique():,} securities, "
        f"{failure['event'].sum():,} failures"
    )
    dropped_securities = monthly["permno"].nunique() - failure["permno"].nunique()
    dropped_failures = securities["outcome"].eq("failure").sum() - failure["event"].sum()
    print(
        f"six-month history: {len(failure) - len(monthly):,} rows, drops "
        f"{dropped_securities:,} securities and {dropped_failures:,} failures"
    )

    section("Train and test")
    train, test = time_split(failure)
    merger_train, merger_test = time_split(merger)
    for name, part in [("train", train), ("test", test)]:
        print(f"{name}: {len(part):,} rows, {part['event'].sum():,} failures")

    bounds = fit_bounds(train)
    train_s, test_s = apply_bounds(train, bounds), apply_bounds(test, bounds)
    fail_model = fit_cox(train_s)
    merger_model = fit_cox(apply_bounds(merger_train, bounds))

    section("Hazard ratios")
    fail_hr, merger_hr = hazard_ratios(fail_model), hazard_ratios(merger_model)
    table = pd.DataFrame(
        {
            "failure HR": fail_hr["hazard_ratio"],
            "merger HR": merger_hr["hazard_ratio"],
            "failure HR per sd": per_sd_ratios(fail_model, train_s),
            "p (failure)": fail_hr["p"],
            "range in sd": 1 / train_s[FEATURES].std(),
        }
    )
    print(table.round(3).to_string())

    section("Discrimination")
    print(f"failure concordance: {evaluate(fail_model, test_s):.4f}")
    print(f"merger concordance: {evaluate(merger_model, apply_bounds(merger_test, bounds)):.4f}")
    deciles = diagnostics.risk_decile_table(diagnostics.score_panel(fail_model, test_s))
    print(deciles.round(3).to_string())
    share = 100 * deciles.loc[10, "failures"] / deciles["failures"].sum()
    print(f"decile 10 holds {share:.1f}% of test failures")

    section("Ablation")
    for drop in ("log_price", "vol_12m"):
        cols = [f for f in FEATURES if f != drop]
        print(f"without {drop}: {evaluate(fit_cox(train_s, features=cols), test_s):.4f}")

    section("Time variation")
    eras = diagnostics.subperiod_stability(failure, bounds)
    print(eras.round(3).to_string())

    section("Walk-forward")
    scored = backtest.walk_forward_scores(failure)
    print(f"{len(scored):,} scored firm-months")

    section("Returns by decile")
    held = backtest.holdings(scored, monthly)
    print(f"{len(held):,} scored firm-months with a return")
    held = backtest.add_delisting_months(held, delists)
    full = backtest.assign_deciles(held)
    ew, vw = backtest.decile_returns(full)
    median = full.groupby("decile")["ret"].median()
    means = pd.DataFrame(
        {"value-weighted": vw.mean(), "equal-weighted": ew.mean(), "median": median}
    )
    print((100 * means).round(3).to_string())
    print(diagnostics.decile_profile(full).round(2).to_string())

    section("Performance")
    turn1, turn10 = backtest.turnover(full, 1), backtest.turnover(full, 10)
    cost1, cost10 = backtest.monthly_cost(turn1), backtest.monthly_cost(turn10)
    print(
        f"turnover by value: decile 1 {100 * turn1:.1f}%, decile 10 {100 * turn10:.1f}%; "
        f"costs {100 * cost1:.3f}% + {100 * cost10:.3f}% = {100 * (cost1 + cost10):.3f}% a month"
    )
    spread = vw[1] - vw[10]
    perf = {
        "decile 1 long": backtest.performance(vw[1], cost1),
        "decile 10 long": backtest.performance(vw[10], cost10),
        "long D1 / short D10": backtest.performance(spread, cost1 + cost10),
    }
    print(pd.DataFrame(perf).T.round(2).to_string())
    worst = spread.idxmin()
    without = backtest.performance(spread.drop(worst), cost1 + cost10)["ann_return_%"]
    print(
        f"spread mean {100 * spread.mean():.3f}% a month; worst month {worst:%Y-%m}: "
        f"decile 10 {100 * vw.loc[worst, 10]:+.1f}%, spread {100 * spread[worst]:+.1f}%; "
        f"without it {without:.2f}% a year after costs"
    )
    net = spread - cost1 - cost10
    print(f"arithmetic Sharpe: {sharpe(spread):.2f} before costs, {sharpe(net):.2f} after")

    section("Factor regression")
    ff = load_factors()
    regressions = {
        "D1 long": alpha(vw[1], ff, excess=True),
        "D10 long": alpha(vw[10], ff, excess=True),
        "D1 - D10": alpha(spread, ff),
    }
    print(pd.DataFrame(regressions).T.round(3).to_string())

    section("Tradeable universe")
    trade = backtest.tradeable(held)
    print(f"kept {len(trade):,} of {len(held):,} firm-months ({100 * len(trade) / len(held):.1f}%)")
    _, trade_vw = backtest.decile_returns(trade)
    print((100 * trade_vw.mean()).round(3).to_string())
    trade_cost = backtest.monthly_cost(backtest.turnover(trade, 1)) + backtest.monthly_cost(
        backtest.turnover(trade, 10)
    )
    trade_perf = backtest.performance(trade_vw[1] - trade_vw[10], trade_cost)
    print(f"cost {100 * trade_cost:.3f}% a month")
    print(pd.Series(trade_perf).round(2).to_string())

    section("Figures")
    plots.hazard_ratio_figure(fail_hr["hazard_ratio"], merger_hr["hazard_ratio"])
    plots.decile_figure(100 * ew.mean(), 100 * vw.mean(), 100 * median)
    plots.equity_figure(vw)
    plots.stability_figure(eras)


if __name__ == "__main__":
    main()

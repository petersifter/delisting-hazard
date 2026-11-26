from __future__ import annotations

import pandas as pd
import pytest

from delisting.backtest import (
    add_delisting_months,
    holdings,
    monthly_cost,
    tradeable,
    turnover,
)


def _monthly():
    dates = pd.to_datetime(["2020-01-31", "2020-02-28", "2020-03-31"])
    return pd.DataFrame(
        {
            "permno": [1, 1, 1, 2, 2],
            "date": [*dates, *dates[:2]],
            "ret": [0.01, 0.02, 0.03, -0.10, -0.20],
            "mthprc": [10.0, 11.0, 12.0, 2.0, 1.5],
            "mthcap": [1e6, 2e6, 3e6, 5e3, 4e3],
        }
    )


def _scored(monthly):
    return monthly[["permno", "date"]].assign(risk=[0.1, 0.1, 0.1, 0.9, 0.9])


def _delists(delret):
    return pd.DataFrame(
        {
            "permno": [2],
            "delist_date": pd.to_datetime(["2020-03-15"]),
            "delret": [delret],
            "outcome": ["failure"],
        }
    )


def test_holdings_lag_cap_and_price():
    out = holdings(_scored(_monthly()), _monthly())
    row = out[(out["permno"] == 1) & (out["date"] == "2020-02-28")].iloc[0]
    assert row["cap_lag"] == 1e6
    assert row["prc_lag"] == 10.0


def test_delisting_month_added():
    held = holdings(_scored(_monthly()), _monthly())
    out = add_delisting_months(held, _delists(-0.5))
    extra = out[(out["permno"] == 2) & (out["date"] == "2020-03-31")]
    assert extra["ret"].tolist() == [-0.5]
    assert extra["cap_lag"].tolist() == [4e3]


def test_missing_failure_return():
    held = holdings(_scored(_monthly()), _monthly())
    out = add_delisting_months(held, _delists(float("nan")))
    extra = out[(out["permno"] == 2) & (out["date"] == "2020-03-31")]
    assert extra["ret"].tolist() == [-0.30]


def test_same_month_delisting_kept():
    held = holdings(_scored(_monthly()), _monthly())
    delists = _delists(-0.5).assign(delist_date=pd.to_datetime(["2020-02-20"]))
    assert len(add_delisting_months(held, delists)) == len(held)


def test_tradeable_filter():
    held = holdings(_scored(_monthly()), _monthly())
    assert set(tradeable(held)["permno"]) == {1}


def test_turnover_by_value():
    df = pd.DataFrame(
        {
            "permno": [1, 2, 1, 3],
            "date": pd.to_datetime(["2020-01-31", "2020-01-31", "2020-02-28", "2020-02-28"]),
            "cap_lag": [90.0, 10.0, 90.0, 10.0],
            "decile": [10, 10, 10, 10],
        }
    )
    assert turnover(df, 10) == pytest.approx(0.1)


def test_cost_counts_both_sides():
    assert monthly_cost(0.1) == pytest.approx(0.001)

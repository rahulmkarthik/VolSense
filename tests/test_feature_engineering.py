"""Tests for universe decoupling, per-ticker feature isolation, and deterministic column order."""

from __future__ import annotations

import ast
import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from volsense_core.data import feature_engineering as fe
from volsense_core.data import universe
from volsense_inference import sector_mapping

PER_TICKER_FEATURES = [
    "vol_3d",
    "vol_10d",
    "vol_20d",
    "vol_60d",
    "vol_ratio",
    "vol_chg",
    "vol_vol",
    "ewma_vol_10d",
    "return_sharpe_20d",
    "vol_skew_20d",
    "vol_kurt_20d",
    "vol_entropy",
    "skew_5d",
    "skew_scaled_return",
    "abs_return",
    "ret_sq",
    "rsi_14",
    "macd_diff",
    "day_of_week",
    "month_sin",
    "month_cos",
]

CROSS_SECTIONAL_FEATURES = [
    "market_stress",
    "market_stress_1d_lag",
    "vol_stress",
]


def test_volsense_core_has_no_inference_imports() -> None:
    """No module anywhere under volsense_core/ may import volsense_inference."""
    core_root = Path(fe.__file__).resolve().parents[1]
    for py_file in sorted(core_root.rglob("*.py")):
        tree = ast.parse(py_file.read_text(encoding="utf-8"), filename=str(py_file))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    assert not alias.name.startswith("volsense_inference"), (
                        f"Inverted import {alias.name!r} found in {py_file}"
                    )
            elif isinstance(node, ast.ImportFrom) and node.module:
                assert not node.module.startswith("volsense_inference"), (
                    f"Inverted import from {node.module!r} found in {py_file}"
                )


def test_universe_and_sector_mapping_reexport_and_volnetx_alias(tmp_path: Path) -> None:
    """Canonical universe supports volnetx alias and sector_mapping re-exports identically."""
    assert universe.get_sector_map("volnetx") is universe.SECTOR_MAP_507
    assert universe.get_sector_map("VOLNETX") is universe.SECTOR_MAP_507
    assert universe.get_sector_map("v507") is universe.SECTOR_MAP_507
    assert universe.get_sector_map("v109") is universe.SECTOR_MAP_109
    assert universe.get_ticker_type_map("volnetx") == universe.get_ticker_type_map("v507")
    assert universe.get_color("Technology") == "#1f77b4"
    assert universe.get_color("NonExistentSector") == "#cccccc"

    with pytest.raises(ValueError, match="Unknown model version"):
        universe.get_sector_map("v999")

    # Backward-compatible re-exports from volsense_inference.sector_mapping
    assert sector_mapping.SECTOR_MAP_109 is universe.SECTOR_MAP_109
    assert sector_mapping.SECTOR_MAP_507 is universe.SECTOR_MAP_507
    assert sector_mapping.SECTOR_COLORS is universe.SECTOR_COLORS
    assert sector_mapping.get_sector_map("volnetx") is universe.SECTOR_MAP_507
    assert sector_mapping.get_ticker_type_map("volnetx") == universe.get_ticker_type_map("v507")
    assert sector_mapping.get_color("Financials") == universe.get_color("Financials")

    out_json = tmp_path / "sector_map.json"
    universe.export_to_json(out_json)
    loaded = json.loads(out_json.read_text(encoding="utf-8"))
    assert set(loaded.keys()) == {"v109", "v507"}
    assert loaded["v507"]["AAPL"] == "Technology"


def test_mutating_ticker_a_does_not_leak_into_ticker_b(
    synthetic_returns_df: pd.DataFrame,
) -> None:
    """Mutating AAPL returns/volatility must not alter any per-ticker feature of MSFT or NVDA."""
    baseline = fe.build_features(synthetic_returns_df, include_macro=False)

    mutated_input = synthetic_returns_df.copy()
    aapl_mask = mutated_input["ticker"] == "AAPL"
    mutated_input.loc[aapl_mask, "return"] = mutated_input.loc[aapl_mask, "return"] * 25.0 + 0.45
    mutated_input.loc[aapl_mask, "realized_vol"] = 8.5
    mutated_input.loc[aapl_mask, "realized_vol_log"] = np.log(8.5 + fe.EPS)

    mutated = fe.build_features(mutated_input, include_macro=False)

    for target_ticker in ("MSFT", "NVDA"):
        base_t = baseline.loc[
            baseline["ticker"] == target_ticker, ["date", "ticker", *PER_TICKER_FEATURES]
        ].reset_index(drop=True)
        mut_t = mutated.loc[
            mutated["ticker"] == target_ticker, ["date", "ticker", *PER_TICKER_FEATURES]
        ].reset_index(drop=True)
        pd.testing.assert_frame_equal(base_t, mut_t, check_exact=True)

    # Confirm cross-sectional stress features DO reflect AAPL's shock
    base_msft_stress = baseline.loc[baseline["ticker"] == "MSFT", CROSS_SECTIONAL_FEATURES]
    mut_msft_stress = mutated.loc[baseline["ticker"] == "MSFT", CROSS_SECTIONAL_FEATURES]
    assert not np.allclose(
        base_msft_stress["market_stress"].to_numpy(),
        mut_msft_stress["market_stress"].to_numpy(),
    )


def test_multi_ticker_matches_single_ticker_for_all_per_ticker_features(
    synthetic_returns_df: pd.DataFrame,
) -> None:
    """Per-ticker features computed in a stacked multi-ticker frame match single-ticker runs."""
    interleaved = synthetic_returns_df.sort_values(["date", "ticker"]).reset_index(drop=True)
    multi = fe.build_features(interleaved, include_macro=False)

    single_nvda_in = synthetic_returns_df.loc[synthetic_returns_df["ticker"] == "NVDA"].copy()
    single_nvda = fe.build_features(single_nvda_in, include_macro=False)

    multi_nvda = multi.loc[
        multi["ticker"] == "NVDA", ["date", "ticker", *PER_TICKER_FEATURES]
    ].reset_index(drop=True)
    single_nvda_cmp = single_nvda[["date", "ticker", *PER_TICKER_FEATURES]].reset_index(drop=True)

    pd.testing.assert_frame_equal(multi_nvda, single_nvda_cmp, check_exact=True)


def test_attach_macro_ffill_is_strictly_per_ticker_and_no_lookahead(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """attach_macro_features must never ffill ticker A's trailing macro into ticker B's NaNs."""
    dates_a = pd.bdate_range("2024-01-08", periods=4)
    dates_b = pd.bdate_range("2024-01-02", periods=6)

    df = pd.DataFrame(
        {
            "date": list(dates_a) + list(dates_b),
            "ticker": ["AAPL"] * len(dates_a) + ["MSFT"] * len(dates_b),
            "return": 0.001,
            "realized_vol": 0.2,
        }
    )

    macro_df = pd.DataFrame(
        {"macro_VIX": [15.0, 16.0, 42.0, 43.0, 44.0]},
        index=pd.DatetimeIndex(
            ["2024-01-04", "2024-01-05", "2024-01-09", "2024-01-10", "2024-01-11"]
        ),
    )
    monkeypatch.setattr(fe, "fetch_macro_series", lambda start, end: macro_df)

    merged = fe.attach_macro_features(df)

    msft = merged.loc[merged["ticker"] == "MSFT"].sort_values("date").reset_index(drop=True)
    assert msft.loc[0, "macro_VIX"] == pytest.approx(0.0)
    assert msft.loc[1, "macro_VIX"] == pytest.approx(0.0)
    assert msft.loc[2, "macro_VIX"] == pytest.approx(15.0)
    assert msft.loc[3, "macro_VIX"] == pytest.approx(16.0)
    assert msft.loc[4, "macro_VIX"] == pytest.approx(16.0)
    assert msft.loc[5, "macro_VIX"] == pytest.approx(42.0)

    aapl = merged.loc[merged["ticker"] == "AAPL"].sort_values("date").reset_index(drop=True)
    assert aapl.loc[0, "macro_VIX"] == pytest.approx(0.0)
    assert aapl.loc[1, "macro_VIX"] == pytest.approx(42.0)

    # Re-attaching macro features must not duplicate columns into _x / _y
    remerged = fe.attach_macro_features(merged)
    assert "macro_VIX" in remerged.columns
    assert not any(c.endswith(("_x", "_y")) for c in remerged.columns)


def test_build_features_deterministic_column_order_across_hash_seeds(
    synthetic_returns_df: pd.DataFrame,
    synthetic_macro_df: pd.DataFrame,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """build_features emits deterministic column ordering regardless of PYTHONHASHSEED."""
    monkeypatch.setattr(fe, "fetch_macro_series", lambda start, end: synthetic_macro_df)

    out = fe.build_features(synthetic_returns_df, include_macro=True)
    expected_cols = [*fe.CORE_COLUMNS, *fe.DEFAULT_FEATURES]
    assert list(out.columns) == expected_cols

    # Custom include without macro_* skips fetch_macro_series even when include_macro=True
    def _fail_macro(*_args, **_kwargs):
        raise AssertionError("fetch_macro_series should not be called when no macro_* requested")

    monkeypatch.setattr(fe, "fetch_macro_series", _fail_macro)
    custom_include = ["macd_diff", "vol_20d", "rsi_14", "vol_60d"]
    out_custom = fe.build_features(
        synthetic_returns_df,
        include=custom_include,
        exclude=["rsi_14"],
        include_macro=True,
    )
    assert custom_include == ["macd_diff", "vol_20d", "rsi_14", "vol_60d"]
    assert list(out_custom.columns) == [*fe.CORE_COLUMNS, "macd_diff", "vol_20d", "vol_60d"]

    # Subprocess check under two distinct PYTHONHASHSEED values.
    code = (
        "import json, numpy as np, pandas as pd;"
        "from volsense_core.data.feature_engineering import build_features;"
        "dates = pd.bdate_range('2024-01-02', periods=40);"
        "df = pd.DataFrame({'date': dates, 'ticker': 'AAPL', "
        "'return': np.linspace(-0.01, 0.01, 40), 'realized_vol': np.linspace(0.15, 0.25, 40)});"
        "print(json.dumps(list(build_features(df, include_macro=False).columns)))"
    )
    cols_by_seed = []
    for hash_seed in ("1", "987654321"):
        env = {**os.environ, "PYTHONHASHSEED": hash_seed}
        res = subprocess.run(
            [sys.executable, "-c", code],
            capture_output=True,
            text=True,
            check=True,
            env=env,
            timeout=30,
        )
        cols_by_seed.append(json.loads(res.stdout.strip()))
    assert cols_by_seed[0] == cols_by_seed[1]


def test_compute_base_features_raw_ohlcv_isolation_and_custom_datetime_index(
    synthetic_ohlcv_df: pd.DataFrame,
) -> None:
    """compute_base_features handles lowercase OHLCV, custom index names, and warmup target NaNs."""
    base = fe.compute_base_features(synthetic_ohlcv_df)
    assert {"date", "ticker", "return", "realized_vol", "realized_vol_log"}.issubset(base.columns)
    assert base["realized_vol"].notna().sum() > 0

    # Warm-up NaN targets must NOT be silently filled with 0.0 (= 100% annualized vol in log space)
    built_from_raw = fe.build_features(synthetic_ohlcv_df, include_macro=False)
    aapl_first = built_from_raw.loc[built_from_raw["ticker"] == "AAPL"].iloc[0]
    assert pd.isna(aapl_first["realized_vol"])
    assert pd.isna(aapl_first["realized_vol_log"])

    # Custom-named DatetimeIndex works without KeyError
    indexed = synthetic_ohlcv_df.loc[synthetic_ohlcv_df["ticker"] == "AAPL"].copy()
    indexed = indexed.set_index("date")
    indexed.index.name = "timestamp"
    out_idx = fe.compute_base_features(indexed)
    assert "date" in out_idx.columns


def test_add_earnings_heat_mixed_units_decay_cutoff_and_nat(
    synthetic_returns_df: pd.DataFrame,
) -> None:
    """add_earnings_heat handles mixed datetime units, 60-day cutoff, decay, and NaT cleanly."""
    empty_out = fe.add_earnings_heat(synthetic_returns_df, pd.DataFrame(columns=["ticker", "date"]))
    assert (empty_out["event_earnings_heat"] == 0.0).all()

    # Mix datetime64[us] on left with datetime64[s] on right (pandas 3.x mixed-unit edge case)
    left = pd.DataFrame(
        {
            "date": pd.to_datetime(
                ["2024-01-01", "2024-03-01", "2024-03-10", "2024-03-11", None]
            ).as_unit("us"),
            "ticker": ["AAPL"] * 5,
            "return": 0.001,
            "realized_vol": 0.2,
        }
    )
    earnings_s = pd.DataFrame(
        {
            "ticker": ["AAPL"],
            "date": pd.to_datetime(["2024-03-10"]).as_unit("s"),
        }
    )

    heated = fe.add_earnings_heat(left, earnings_s)
    by_date = heated.set_index("date")["event_earnings_heat"]
    # 69 days before earnings (> 60) -> 0.0
    assert by_date.loc[pd.Timestamp("2024-01-01")] == pytest.approx(0.0)
    # 9 days before earnings -> 1 / (9 + 1) = 0.1
    assert by_date.loc[pd.Timestamp("2024-03-01")] == pytest.approx(0.1)
    # Exact earnings day -> 1 / (0 + 1) = 1.0
    assert by_date.loc[pd.Timestamp("2024-03-10")] == pytest.approx(1.0)
    # After earnings -> no future event -> 0.0
    assert by_date.loc[pd.Timestamp("2024-03-11")] == pytest.approx(0.0)
    # NaT row handled safely without crashing
    assert heated.loc[heated["date"].isna(), "event_earnings_heat"].iloc[0] == pytest.approx(0.0)


def test_add_earnings_heat_mixed_ticker_dtypes_and_preexisting_cols() -> None:
    """add_earnings_heat handles object vs StringDtype tickers and capitalized earnings columns."""
    left = pd.DataFrame(
        {
            "date": pd.bdate_range("2024-03-04", periods=5),
            "ticker": pd.Series(["AAPL"] * 5, dtype="object"),
            "next_earnings_date": "preexisting",
        }
    )
    earnings_cap = pd.DataFrame(
        {
            "Ticker": pd.Series(["AAPL"], dtype="string"),
            "Date": [pd.Timestamp("2024-03-06")],
        }
    )
    out = fe.add_earnings_heat(left, earnings_cap)
    assert len(out) == 5
    assert (out["next_earnings_date"] == "preexisting").all()
    assert out.loc[out["date"] == pd.Timestamp("2024-03-06"), "event_earnings_heat"].iloc[
        0
    ] == pytest.approx(1.0)


def test_attach_macro_deduplicates_dates_and_ignores_nat_index(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """attach_macro_features never multiplies rows on duplicate macro dates or NaT index entries."""
    df = pd.DataFrame(
        {
            "date": [pd.Timestamp("2024-01-02"), pd.Timestamp("2024-01-03"), pd.NaT],
            "ticker": ["AAPL", "AAPL", "AAPL"],
            "return": [0.01, -0.01, 0.0],
            "realized_vol": [0.2, 0.2, 0.2],
        }
    )
    macro_with_dups = pd.DataFrame(
        {"macro_VIX": [15.0, 18.0, 20.0, 99.0]},
        index=pd.DatetimeIndex(["2024-01-02", "2024-01-02", "2024-01-03", pd.NaT]),
    )
    monkeypatch.setattr(fe, "fetch_macro_series", lambda start, end: macro_with_dups)

    merged = fe.attach_macro_features(df)
    assert len(merged) == 3
    # Duplicate 2024-01-02 keeps last (18.0), and NaT macro entry does not join onto NaT row
    assert merged.loc[merged["date"] == pd.Timestamp("2024-01-02"), "macro_VIX"].iloc[
        0
    ] == pytest.approx(18.0)
    assert merged.loc[merged["date"].isna(), "macro_VIX"].iloc[0] == pytest.approx(20.0)


def test_to_naive_ns_handles_mixed_dst_offsets_and_build_features_all_nat_earnings(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """_to_naive_ns coerces mixed-offset DST strings; build_features skips all-NaT earnings."""
    mixed_tz = pd.Series(["2024-01-02 00:00:00-05:00", "2024-07-02 00:00:00-04:00"])
    coerced = fe._to_naive_ns(mixed_tz)
    assert coerced.dtype == np.dtype("datetime64[ns]")
    assert coerced.notna().all()

    def _fail_earnings(*_args, **_kwargs):
        raise AssertionError("fetch_earnings_dates should not be called when all dates are NaT")

    monkeypatch.setattr(fe, "fetch_earnings_dates", _fail_earnings)
    all_nat = pd.DataFrame(
        {
            "date": [pd.NaT, pd.NaT],
            "ticker": ["AAPL", "AAPL"],
            "return": [0.01, -0.01],
            "realized_vol": [0.2, 0.2],
        }
    )
    out = fe.build_features(all_nat, include_earnings=True, include_macro=False)
    assert (out["event_earnings_heat"] == 0.0).all()

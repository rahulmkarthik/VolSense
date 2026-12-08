"""Headless Pydantic-typed inference service layer for VolSense CLI, UI, and API consumers."""

from __future__ import annotations

import math
from datetime import date
from pathlib import Path

import pandas as pd

from volsense_core.data.universe import get_sector_map
from volsense_core.utils.checkpoint_utils import load_meta
from volsense_inference.analytics import Analytics
from volsense_inference.forecast_engine import Forecast
from volsense_inference.model_loader import discover_models, resolve_models_dir
from volsense_inference.persistence import (
    DailyCacheManager,
    compute_checkpoint_fingerprint,
    get_daily_cache,
)
from volsense_inference.schemas import (
    RealizedVolPoint,
    SignalRecord,
    TickerForecast,
    UniverseSnapshot,
)
from volsense_inference.signal_engine import SignalEngine


def _opt_float(value: object) -> float | None:
    """Convert scalar to finite float or ``None`` (preventing non-standard JSON NaNs)."""
    if value is None:
        return None
    try:
        num = float(value)
    except (TypeError, ValueError):
        return None
    return num if math.isfinite(num) else None


def _safe_float(value: object, default: float = 0.0) -> float:
    parsed = _opt_float(value)
    return parsed if parsed is not None else default


class VolSenseService:
    """Orchestrates model discovery, cached universe hydration, forecasting, and signal queries."""

    def __init__(
        self,
        checkpoints_dir: str | Path | None = None,
        cache_dir: str | Path | None = None,
        device: str = "auto",
        lookback_days: int = 240,
    ) -> None:
        self.checkpoints_dir = checkpoints_dir
        self.cache_dir = Path(cache_dir) if cache_dir is not None else None
        self.device = device
        self.lookback_days = int(lookback_days)

    def list_models(self) -> list[str]:
        """Return sorted list of discoverable model checkpoint versions."""
        return discover_models(self.checkpoints_dir)

    def get_universe_tickers(self, model_version: str = "volnetx") -> list[str]:
        """Return sorted universe tickers for ``model_version``.

        Prefers the checkpoint's ``meta['ticker_to_id']`` so inference never requests
        delisted or untrained tickers outside the model's embedding table, falling back
        to ``get_sector_map()`` only when metadata is absent.
        """
        try:
            models_dir = resolve_models_dir(self.checkpoints_dir)
            meta = load_meta(model_version, checkpoints_dir=str(models_dir))
            t2i = meta.get("ticker_to_id") or {}
            if t2i:
                return sorted(t2i.keys())
        except Exception:
            pass

        try:
            return sorted(get_sector_map(model_version).keys())
        except ValueError:
            return sorted(get_sector_map("v507").keys())

    def _get_cache(self, model_version: str) -> DailyCacheManager:
        ckpt_hash = compute_checkpoint_fingerprint(
            model_version=model_version,
            checkpoints_dir=self.checkpoints_dir,
        )
        return get_daily_cache(
            model_version=model_version,
            cache_dir=self.cache_dir,
            ckpt_hash=ckpt_hash,
        )

    def load_cached_snapshot(self, model_version: str = "volnetx") -> UniverseSnapshot | None:
        """Load today's cached :class:`UniverseSnapshot` for ``model_version`` if available."""
        return self._get_cache(model_version).load_snapshot()

    def get_cache_status(self, model_version: str = "volnetx") -> tuple[int, str]:
        """Return ``(cached_ticker_count, cache_date_iso)`` for ``model_version``."""
        cache = self._get_cache(model_version)
        return len(cache), cache.today

    def _build_snapshot(
        self,
        model_version: str,
        horizons: list[int],
        preds_df: pd.DataFrame,
        signals_df: pd.DataFrame,
        df_recent: pd.DataFrame | None,
        history_days: int = 180,
    ) -> UniverseSnapshot:
        """Convert inference DataFrames into a validated :class:`UniverseSnapshot`."""
        asof_iso = date.today().isoformat()
        if df_recent is not None and not df_recent.empty and "date" in df_recent.columns:
            max_dt = pd.to_datetime(df_recent["date"]).max()
            if pd.notna(max_dt):
                asof_iso = max_dt.strftime("%Y-%m-%d")

        # Build compact per-ticker realized_vol histories
        history_by_ticker: dict[str, list[RealizedVolPoint]] = {}
        if (
            df_recent is not None
            and not df_recent.empty
            and {"ticker", "date", "realized_vol"}.issubset(df_recent.columns)
        ):
            for tkr, grp in df_recent.sort_values("date").groupby("ticker"):
                tail = grp[["date", "realized_vol"]].dropna().tail(history_days)
                points = []
                for row in tail.itertuples(index=False):
                    rv = _opt_float(row.realized_vol)
                    if rv is not None:
                        dt_str = pd.Timestamp(row.date).strftime("%Y-%m-%d")
                        points.append(RealizedVolPoint(date=dt_str, realized_vol=rv))
                history_by_ticker[str(tkr)] = points

        forecasts: list[TickerForecast] = []
        if preds_df is not None and not preds_df.empty:
            for _, row in preds_df.iterrows():
                tkr = str(row["ticker"])
                pred_map: dict[int, float] = {}
                for h in horizons:
                    val = _opt_float(row.get(f"pred_vol_{h}"))
                    if val is not None:
                        pred_map[int(h)] = val
                forecasts.append(
                    TickerForecast(
                        ticker=tkr,
                        asof_date=asof_iso,
                        realized_vol=_opt_float(row.get("realized_vol")),
                        pred_vol_1=pred_map.get(1),
                        pred_vol_5=pred_map.get(5),
                        pred_vol_10=pred_map.get(10),
                        predictions=pred_map,
                        vol_diff=_opt_float(row.get("vol_diff")),
                        vol_direction=_opt_float(row.get("vol_direction")),
                        momentum_5d=_safe_float(row.get("momentum_5d"), 0.0),
                        momentum_10d=_safe_float(row.get("momentum_10d"), 0.0),
                        momentum_20d=_safe_float(row.get("momentum_20d"), 0.0),
                        recent_history=history_by_ticker.get(tkr, []),
                    )
                )

        signals: list[SignalRecord] = []
        if signals_df is not None and not signals_df.empty:
            for _, row in signals_df.iterrows():
                fvol = _opt_float(row.get("forecast_vol"))
                if fvol is None:
                    continue
                row_dt = row.get("date")
                dt_str = (
                    pd.Timestamp(row_dt).strftime("%Y-%m-%d")
                    if pd.notna(row_dt)
                    else asof_iso
                )
                regime = row.get("regime_flag")
                signals.append(
                    SignalRecord(
                        ticker=str(row["ticker"]),
                        date=dt_str,
                        horizon=int(row["horizon"]),
                        forecast_vol=fvol,
                        today_vol=_opt_float(row.get("today_vol")),
                        vol_zscore=_opt_float(row.get("vol_zscore")),
                        vol_spread=_opt_float(row.get("vol_spread")),
                        term_spread_10v5=_opt_float(row.get("term_spread_10v5")),
                        xsec_rank=_opt_float(row.get("xsec_rank")),
                        signal_strength=_opt_float(row.get("signal_strength")),
                        regime_flag=str(regime) if pd.notna(regime) else None,
                        sector=str(row.get("sector", "Unknown")),
                        sector_mean=_opt_float(row.get("sector_mean")),
                        sector_std=_opt_float(row.get("sector_std")),
                        sector_median=_opt_float(row.get("sector_median")),
                        sector_z=_opt_float(row.get("sector_z")),
                        rank_sector=_opt_float(row.get("rank_sector")),
                        rank_universe=_opt_float(row.get("rank_universe")),
                        momentum_5d=_safe_float(row.get("momentum_5d"), 0.0),
                        momentum_10d=_safe_float(row.get("momentum_10d"), 0.0),
                        momentum_20d=_safe_float(row.get("momentum_20d"), 0.0),
                        position=str(row.get("position", "NEUTRAL")),
                        action=str(row.get("action", "Wait")),
                    )
                )

        return UniverseSnapshot(
            asof_date=asof_iso,
            model_version=model_version,
            horizons=[int(h) for h in horizons],
            forecasts=forecasts,
            signals=signals,
        )

    def hydrate_universe(
        self,
        model_version: str = "volnetx",
        tickers: list[str] | None = None,
        *,
        force_refresh: bool = False,
        persist: bool = True,
        history_days: int = 180,
        show_progress: bool = False,
    ) -> UniverseSnapshot:
        """Load today's cached snapshot or run inference and persist safely.

        Never allows a strict subset run to clobber a larger cached universe snapshot,
        and always requires all requested tickers to be present for a cache hit.
        """
        is_full_universe = tickers is None
        requested = (
            self.get_universe_tickers(model_version)
            if is_full_universe
            else list(dict.fromkeys(t.upper().strip() for t in tickers))
        )
        req_set = set(requested)
        cache = self._get_cache(model_version)

        if not force_refresh:
            cached = cache.load_snapshot()
            if cached is not None and cached.forecasts:
                cached_tickers = {fc.ticker.upper() for fc in cached.forecasts}
                if req_set.issubset(cached_tickers):
                    if is_full_universe and cached_tickers == req_set:
                        return cached
                    return UniverseSnapshot(
                        asof_date=cached.asof_date,
                        model_version=cached.model_version,
                        horizons=list(cached.horizons),
                        forecasts=[fc for fc in cached.forecasts if fc.ticker.upper() in req_set],
                        signals=[sg for sg in cached.signals if sg.ticker.upper() in req_set],
                    )

        fcast = Forecast(
            model_version=model_version,
            checkpoints_dir=self.checkpoints_dir,
            device=self.device,
            lookback_days=self.lookback_days,
        )
        preds_df = fcast.run(requested, show_progress=show_progress)

        signals_df = pd.DataFrame()
        if not preds_df.empty:
            engine = SignalEngine(preds_df, model_version=model_version)
            signals_df = engine.compute_signals(enrich_with_sectors=True)

        snapshot = self._build_snapshot(
            model_version=model_version,
            horizons=fcast.horizons,
            preds_df=preds_df,
            signals_df=signals_df,
            df_recent=fcast.df_recent,
            history_days=history_days,
        )
        if persist and snapshot.forecasts:
            existing = cache.load_snapshot()
            existing_tickers = (
                {fc.ticker.upper() for fc in existing.forecasts}
                if existing is not None
                else set()
            )
            new_tickers = {fc.ticker.upper() for fc in snapshot.forecasts}
            # Only overwrite the universe snapshot if full universe, no existing cache,
            # or the new snapshot covers at least all previously cached tickers; otherwise
            # store per-ticker entries without destroying the cached full-universe snapshot.
            if is_full_universe or not existing_tickers or existing_tickers.issubset(new_tickers):
                cache.store_snapshot(snapshot)
            else:
                cache.store_batch(
                    {fc.ticker.upper(): fc.model_dump(mode="json") for fc in snapshot.forecasts}
                )
        return snapshot

    def forecast_tickers(
        self,
        tickers: list[str] | str,
        model_version: str = "volnetx",
        *,
        use_cache: bool = False,
        persist: bool = False,
        history_days: int = 180,
        show_progress: bool = False,
    ) -> UniverseSnapshot:
        """Forecast an ad-hoc subset of tickers without clobbering the universe cache."""
        ticker_list = [tickers] if isinstance(tickers, str) else list(tickers)
        return self.hydrate_universe(
            model_version=model_version,
            tickers=ticker_list,
            force_refresh=not use_cache,
            persist=persist,
            history_days=history_days,
            show_progress=show_progress,
        )

    def query_signals(
        self,
        snapshot: UniverseSnapshot,
        *,
        horizon: int | None = None,
        sector: str | None = None,
        position: str | None = None,
        ticker: str | None = None,
    ) -> pd.DataFrame:
        """Filter a :class:`UniverseSnapshot`'s signals into a tidy DataFrame."""
        df = snapshot.to_signals_df()
        if df.empty:
            return df
        if horizon is not None:
            df = df[df["horizon"] == int(horizon)]
        if sector is not None:
            df = df[df["sector"] == sector]
        if position is not None:
            df = df[df["position"] == position]
        if ticker is not None:
            df = df[df["ticker"].str.upper() == ticker.upper().strip()]
        return df.reset_index(drop=True)

    def describe_ticker(
        self,
        snapshot: UniverseSnapshot,
        ticker: str,
        horizon: int = 5,
        *,
        preds_df: pd.DataFrame | None = None,
    ) -> str:
        """Return trader-facing Analytics description for ``ticker`` from any snapshot."""
        frame = preds_df if preds_df is not None else snapshot.to_predictions_df()
        if frame.empty:
            return f"{ticker}: no data available."
        analytics = Analytics(frame)
        analytics.compute()
        return analytics.describe(ticker.upper().strip(), horizon=f"pred_vol_{horizon}")


__all__ = ["VolSenseService"]

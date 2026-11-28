"""LightGBM Quantile Regression predictor (P10 / P50 / P90 future minimum price)."""

from __future__ import annotations

import logging
from datetime import datetime
from pathlib import Path
from typing import Any

import joblib
import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.metrics import mean_pinball_loss

from flytracker.db.analytics import FlightAnalytics
from flytracker.ml.features import FEATURE_COLUMNS, build_feature_matrix
from flytracker.ml.heuristics import evaluate_cold_start
from flytracker.models.domain import PredictionResult, RouteConfig, SignalAction, utc_now

logger = logging.getLogger(__name__)

QUANTILES = (0.10, 0.50, 0.90)
MIN_TRAINING_ROWS = 40
MODEL_FILENAME = "lgbm_quantiles.joblib"


class PricePredictor:
    """Trains and runs LightGBM Quantile Regressors with automatic cold-start fallback."""

    def __init__(self, models_dir: Path | str) -> None:
        self.models_dir = Path(models_dir)
        self.model_path = self.models_dir / MODEL_FILENAME
        self._bundle: dict[str, Any] | None = None

    def load(self) -> bool:
        """Load trained LightGBM quantile bundle from disk if available."""
        if not self.model_path.exists():
            return False
        self._bundle = joblib.load(self.model_path)
        return True

    def train(self, analytics: FlightAnalytics) -> dict[str, Any]:
        """Train P10, P50, and P90 LightGBM quantile models on historical trajectories."""
        enriched = analytics.get_enriched_snapshots()
        if enriched.empty:
            raise ValueError("No price snapshots available to train on yet.")

        # Train only on snapshots that have at least one subsequent observation
        trainable = enriched[enriched["future_obs_count"] >= 1].copy()
        if len(trainable) < MIN_TRAINING_ROWS:
            raise ValueError(
                f"Need at least {MIN_TRAINING_ROWS} multi-observation snapshots to train LightGBM "
                f"(currently have {len(trainable)}). Using cold-start heuristics until more data accumulates."
            )

        X = build_feature_matrix(trainable)
        y = trainable["future_min_price"].astype(float).values

        # Chronological 80/20 split to prevent look-ahead leakage
        order = np.argsort(
            pd.to_datetime(trainable["scraped_at"], utc=True).dt.tz_convert(None).to_numpy()
        )
        X_sorted = X.iloc[order].reset_index(drop=True)
        y_sorted = y[order]
        split_idx = max(int(len(X_sorted) * 0.8), 1)
        X_train, X_val = X_sorted.iloc[:split_idx], X_sorted.iloc[split_idx:]
        y_train, y_val = y_sorted[:split_idx], y_sorted[split_idx:]

        models: dict[float, lgb.LGBMRegressor] = {}
        val_pinball: dict[str, float] = {}

        for alpha in QUANTILES:
            model = lgb.LGBMRegressor(
                objective="quantile",
                alpha=alpha,
                n_estimators=150,
                learning_rate=0.05,
                num_leaves=15,
                min_child_samples=max(5, min(20, len(X_train) // 5)),
                subsample=0.85,
                colsample_bytree=0.85,
                random_state=42,
                verbosity=-1,
            )
            model.fit(X_train, y_train)
            if len(X_val) > 0:
                preds = model.predict(X_val)
                val_pinball[f"pinball_q{int(alpha * 100)}"] = round(
                    float(mean_pinball_loss(y_val, preds, alpha=alpha)), 4
                )

            # Refit on 100% of available trajectories for production inference
            final_model = lgb.LGBMRegressor(
                objective="quantile",
                alpha=alpha,
                n_estimators=150,
                learning_rate=0.05,
                num_leaves=15,
                min_child_samples=max(5, min(20, len(X_sorted) // 5)),
                subsample=0.85,
                colsample_bytree=0.85,
                random_state=42,
                verbosity=-1,
            )
            final_model.fit(X_sorted, y_sorted)
            models[alpha] = final_model

        bundle = {
            "models": models,
            "feature_columns": FEATURE_COLUMNS,
            "trained_at": utc_now().isoformat(),
            "training_rows": len(X_sorted),
            "metrics": val_pinball,
        }
        self.models_dir.mkdir(parents=True, exist_ok=True)
        joblib.dump(bundle, self.model_path, compress=3)
        self._bundle = bundle

        return {
            "model_path": str(self.model_path),
            "training_rows": bundle["training_rows"],
            "trained_at": bundle["trained_at"],
            "metrics": val_pinball,
        }

    @staticmethod
    def _match_target_price(
        row: pd.Series,
        routes: list[RouteConfig],
    ) -> float | None:
        origin = str(row["origin_iata"]).upper()
        dest = str(row["destination_iata"]).upper()
        dep_dt = pd.to_datetime(row["departure_dt"], utc=True).date()
        for r in routes:
            if r.is_round_trip:
                continue
            if (
                r.origin_iata == origin
                and r.destination_iata == dest
                and r.date_from <= dep_dt <= r.date_to
                and r.target_max_price is not None
            ):
                return r.target_max_price
        return None

    def predict_flights(
        self,
        analytics: FlightAnalytics,
        routes: list[RouteConfig] | None = None,
        flight_ids: list[int] | None = None,
    ) -> list[PredictionResult]:
        """Score latest snapshot of each flight using LightGBM or cold-start heuristics."""
        latest = analytics.get_latest_features(flight_ids=flight_ids)
        if latest.empty:
            return []

        routes = routes or []
        has_model = self._bundle is not None or self.load()
        if not has_model:
            return [
                evaluate_cold_start(row, target_max_price=self._match_target_price(row, routes))
                for _, row in latest.iterrows()
            ]

        assert self._bundle is not None
        X = build_feature_matrix(latest)[self._bundle["feature_columns"]]
        models: dict[float, lgb.LGBMRegressor] = self._bundle["models"]

        raw_q10 = models[0.10].predict(X)
        raw_q50 = models[0.50].predict(X)
        raw_q90 = models[0.90].predict(X)

        results: list[PredictionResult] = []
        for idx, (_, row) in enumerate(latest.iterrows()):
            current_price = float(row["regular_price"])
            # Guarantee non-crossing quantile order and positive prices
            q_sorted = sorted(
                [max(1.0, float(raw_q10[idx])), max(1.0, float(raw_q50[idx])), max(1.0, float(raw_q90[idx]))]
            )
            q10, q50, q90 = round(q_sorted[0], 2), round(q_sorted[1], 2), round(q_sorted[2], 2)

            seats_val = row.get("remaining_seats")
            remaining_seats = int(seats_val) if seats_val is not None and not pd.isna(seats_val) else None
            wdc_val = row.get("wdc_price")
            wdc_price = float(wdc_val) if wdc_val is not None and not pd.isna(wdc_val) else None
            hbd = float(row["hours_before_departure"])
            dbd = hbd / 24.0
            target_price = self._match_target_price(row, routes)

            if target_price is not None and current_price <= target_price:
                action = SignalAction.BUY_NOW
                confidence = 0.92
                reason = (
                    f"Hit target price ({current_price:.0f} <= {target_price:.0f}); "
                    f"predicted future floor P10={q10:.0f}, median P50={q50:.0f}."
                )
            elif current_price <= q10 * 1.05:
                action = SignalAction.BUY_NOW
                confidence = 0.87
                reason = (
                    f"Current fare ({current_price:.0f}) is near predicted P10 floor ({q10:.0f}); "
                    f"expected median future min is {q50:.0f}."
                )
            elif remaining_seats is not None and remaining_seats <= 2 and current_price <= q50 * 1.05:
                action = SignalAction.BUY_NOW
                confidence = 0.84
                reason = (
                    f"Only {remaining_seats} seat(s) left at current bucket and price ({current_price:.0f}) "
                    f"is at/below median expected min ({q50:.0f})."
                )
            elif current_price > q50 * 1.12 and dbd > 14:
                action = SignalAction.WAIT
                confidence = 0.80
                reason = (
                    f"Current fare ({current_price:.0f}) is {((current_price / q50) - 1) * 100:.0f}% "
                    f"above predicted median future min ({q50:.0f}) with {dbd:.0f}d remaining."
                )
            else:
                action = SignalAction.WATCH
                confidence = 0.65
                reason = (
                    f"Fair price ({current_price:.0f}) within predicted range "
                    f"[P10={q10:.0f}, P50={q50:.0f}, P90={q90:.0f}]."
                )

            dep_dt = row["departure_dt"]
            if not isinstance(dep_dt, datetime):
                dep_dt = pd.to_datetime(dep_dt, utc=True).to_pydatetime()

            results.append(
                PredictionResult(
                    flight_id=int(row["flight_id"]),
                    flight_number=str(row["flight_number"]),
                    origin_iata=str(row["origin_iata"]),
                    destination_iata=str(row["destination_iata"]),
                    departure_dt=dep_dt,
                    current_price=current_price,
                    wdc_price=wdc_price,
                    currency=str(row["currency"]),
                    remaining_seats=remaining_seats,
                    hours_before_departure=hbd,
                    predicted_q10=q10,
                    predicted_q50=q50,
                    predicted_q90=q90,
                    action=action,
                    confidence=confidence,
                    reason=reason,
                    model_source="lightgbm",
                )
            )

        return results

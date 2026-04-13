"""Pydantic-typed prediction interface.

The brief calls for raw dicts to never cross module boundaries.  This module
provides the canonical boundary:

    GameSituation  — typed input (all pre-snap fields the model needs)
    PlayProbabilities — typed output (per-concept probability + top prediction)
    Predictor         — builds from a trained model and wraps inference

Usage
-----
    from src.features.labels import build_labeled_dataset
    from src.features.situational import build_features
    from src.models.layer2 import Layer2Model, load_config
    from src.models.threshold import ThresholdClassifier
    from src.predict import GameSituation, Predictor

    labeled = build_labeled_dataset()
    features = build_features(labeled)
    val = features[features["season"] == 2024]
    test = features[features["season"] == 2025]

    cfg = load_config()
    model = Layer2Model(config=cfg).fit(
        features[features["season"] == 2023], val, class_weight="balanced"
    )
    tuned = ThresholdClassifier(model).fit(val)
    predictor = Predictor(model=tuned)

    situation = GameSituation(
        down=2,
        ydstogo=7,
        yardline_100=45,
        qtr=3,
        half_seconds_remaining=900,
        game_seconds_remaining=1800,
        score_differential=3,
        posteam_timeouts_remaining=2,
        defteam_timeouts_remaining=1,
        week=10,
        shotgun=1,
        no_huddle=0,
        goal_to_go=0,
        drive_play_idx=2,
        prev_play_was_pass=1,
        drive_epa_so_far=0.4,
        personnel_grouping=11,
        defense_db_count=5,
        is_home=1,
    )
    result = predictor.predict(situation)
    print(result.top_concept, result.probabilities)

Notes
-----
- ``Predictor`` holds a **trained** model (already fit + threshold-tuned). It
  does *not* own training. Build the model externally and pass it in, or use
  ``Predictor.build`` which re-trains from scratch as a convenience.
- ``GameSituation`` mirrors the columns in ``FEATURE_COLUMNS`` exactly. Adding
  a feature to ``situational.py`` requires a corresponding field here.
- History features (``drive_play_idx``, ``prev_play_was_pass``,
  ``drive_epa_so_far``) and ``personnel_grouping`` are caller-supplied. They
  are pre-snap-legitimate but require the caller to maintain drive state.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from pydantic import BaseModel, Field, model_validator

from ..features.situational import (
    FEATURE_COLUMNS,
    build_features,
    is_large_deficit,
    is_large_lead,
    is_red_zone,
    is_two_minute,
    score_margin_pressure,
    ydstogo_bucket,
)


# ------------------------------------------------------------------ input type


class GameSituation(BaseModel):
    """All pre-snap fields needed for a single play prediction.

    All values must be present; the model has no imputation path and any
    missing field is an error at the boundary, not a silent default.
    """

    # --- pure game state (tier A) ---
    down: int = Field(ge=1, le=4)
    ydstogo: float = Field(ge=0)
    yardline_100: float = Field(ge=1, le=99)
    qtr: int = Field(ge=1, le=5)
    half_seconds_remaining: float = Field(ge=0)
    game_seconds_remaining: float = Field(ge=0)
    score_differential: float
    posteam_timeouts_remaining: int = Field(ge=0, le=3)
    defteam_timeouts_remaining: int = Field(ge=0, le=3)
    week: int = Field(ge=1, le=22)

    # --- PBP pre-snap formation (tier B) ---
    shotgun: int = Field(ge=0, le=1)
    no_huddle: int = Field(ge=0, le=1)
    goal_to_go: int = Field(ge=0, le=1)

    # --- prior-play history (caller must maintain drive state) ---
    drive_play_idx: int = Field(ge=0)
    prev_play_was_pass: int = Field(ge=0, le=1)
    drive_epa_so_far: float

    # --- personnel grouping (from participation table, −1 if unavailable) ---
    personnel_grouping: int = Field(ge=-1)

    # --- defensive personnel (DB count: 4=base, 5=nickel, 6=dime, −1 if unavailable) ---
    defense_db_count: int = Field(ge=-1)

    # --- home/away flag ---
    is_home: int = Field(ge=0, le=1)

    @model_validator(mode="after")
    def _check_clock_consistency(self) -> "GameSituation":
        if self.half_seconds_remaining > self.game_seconds_remaining + 1:
            raise ValueError(
                "half_seconds_remaining cannot exceed game_seconds_remaining"
            )
        return self


# ----------------------------------------------------------------- output type


class PlayProbabilities(BaseModel):
    """Model output: per-concept probability vector and the top prediction."""

    top_concept: str
    probabilities: dict[str, float]

    @property
    def run(self) -> float:
        return self.probabilities["run"]

    @property
    def screen(self) -> float:
        return self.probabilities["screen"]

    @property
    def play_action(self) -> float:
        return self.probabilities["play_action"]

    @property
    def rpo(self) -> float:
        return self.probabilities["rpo"]

    @property
    def deep_shot(self) -> float:
        return self.probabilities["deep_shot"]

    @property
    def quick_game(self) -> float:
        return self.probabilities["quick_game"]


# ------------------------------------------------------------------- predictor


def _situation_to_row(situation: GameSituation) -> pd.Series:
    """Convert a ``GameSituation`` to a single-row Series matching the raw PBP
    schema expected by ``build_features``.

    ``build_features`` derives flag columns from raw PBP fields, so we pass the
    raw fields in and let it compute the rest — rather than duplicating that
    logic here. The only exception is ``is_home``, which normally requires both
    ``posteam`` and ``home_team`` columns; we accept it as a pre-computed int
    and bypass that derivation.
    """
    s = situation
    return pd.Series(
        {
            "down": s.down,
            "ydstogo": s.ydstogo,
            "yardline_100": s.yardline_100,
            "qtr": s.qtr,
            "half_seconds_remaining": s.half_seconds_remaining,
            "game_seconds_remaining": s.game_seconds_remaining,
            "score_differential": s.score_differential,
            "posteam_timeouts_remaining": s.posteam_timeouts_remaining,
            "defteam_timeouts_remaining": s.defteam_timeouts_remaining,
            "week": s.week,
            "shotgun": s.shotgun,
            "no_huddle": s.no_huddle,
            "goal_to_go": s.goal_to_go,
            # history — caller-supplied, pre-snap-legitimate
            "drive_play_idx": s.drive_play_idx,
            "prev_play_was_pass": s.prev_play_was_pass,
            "drive_epa_so_far": s.drive_epa_so_far,
            # personnel
            "personnel_grouping": s.personnel_grouping,
            "defense_db_count": s.defense_db_count,
            # derived flags — compute inline rather than calling build_features
            # which needs a full DataFrame with game_id / drive context
            "is_red_zone": int(1 <= s.yardline_100 <= 20),
            "is_two_minute": int(s.half_seconds_remaining <= 120),
            "is_home": s.is_home,
            "score_margin_pressure": float(
                s.score_differential
                * (1.0 - max(s.game_seconds_remaining, 0.0) / 3600.0)
            ),
            "is_large_deficit": int(s.score_differential <= -14),
            "is_large_lead": int(s.score_differential >= 14),
            "ydstogo_bucket": (
                0 if s.ydstogo <= 3 else
                1 if s.ydstogo <= 7 else
                2
            ),
            "field_zone": (
                2 if s.yardline_100 <= 20 else
                1 if s.yardline_100 <= 50 else
                0
            ),
            # drive × score interaction
            "drive_play_score_interaction": float(
                s.drive_play_idx * s.score_differential
            ),
            # meta columns used by evaluate() — not used for inference
            "play_concept": "unknown",
        }
    )


class Predictor:
    """Wraps a trained model and translates GameSituation → PlayProbabilities.

    Parameters
    ----------
    model
        Any trained model exposing ``.labels`` and ``.predict_proba(df)``.
        Typically a ``ThresholdClassifier`` wrapping a ``Layer2Model``.
    """

    def __init__(self, model: Any) -> None:
        self.model = model

    def predict(self, situation: GameSituation) -> PlayProbabilities:
        """Return a ``PlayProbabilities`` for a single pre-snap situation."""
        row = _situation_to_row(situation)
        df = pd.DataFrame([row])
        # Ensure correct column dtypes for XGBoost
        missing_cols = set(FEATURE_COLUMNS) - set(df.columns)
        if missing_cols:
            raise ValueError(f"Missing required feature columns: {missing_cols}")
        for col in FEATURE_COLUMNS:
            df[col] = pd.to_numeric(df[col], errors="coerce")

        proba = self.model.predict_proba(df)[0]  # shape (n_classes,)
        top_idx = int(np.argmax(proba))

        return PlayProbabilities(
            top_concept=self.model.labels[top_idx],
            probabilities={
                lbl: float(p) for lbl, p in zip(self.model.labels, proba)
            },
        )

    def save(self, path: str | Path) -> None:
        """Serialize the predictor to ``path`` (a directory).

        Writes three files:
        - ``booster.ubj``   — XGBoost booster in the compact UBJ binary format
        - ``thresholds.npy`` — numpy array of per-class thresholds (shape ``(n_classes,)``)
        - ``meta.json``     — labels list and feature columns

        The directory is created if it does not exist.  An existing directory
        at the same path is overwritten silently (individual files inside are
        replaced, but unrelated files are left alone).

        Raises ``RuntimeError`` if the wrapped model has not been fit yet
        (booster is None) or if thresholds have not been tuned.
        """
        from ..models.threshold import ThresholdClassifier

        if not isinstance(self.model, ThresholdClassifier):
            raise TypeError(
                "Predictor.save() only supports a ThresholdClassifier-wrapped model; "
                f"got {type(self.model).__name__}"
            )
        if self.model.base_model.booster is None:
            raise RuntimeError("model booster is None — call fit() first")
        if self.model.thresholds is None:
            raise RuntimeError("thresholds are None — call ThresholdClassifier.fit() first")

        out = Path(path)
        out.mkdir(parents=True, exist_ok=True)

        self.model.base_model.booster.save_model(str(out / "booster.ubj"))
        np.save(str(out / "thresholds.npy"), self.model.thresholds)
        meta = {
            "labels": list(self.model.labels),
            "feature_columns": list(self.model.base_model.feature_columns),
        }
        (out / "meta.json").write_text(json.dumps(meta, indent=2))

    @classmethod
    def load(cls, path: str | Path) -> "Predictor":
        """Reconstruct a ``Predictor`` from a directory written by ``save()``.

        Returns a ``Predictor`` wrapping a ``ThresholdClassifier(Layer2Model)``
        with the booster and thresholds restored.  The resulting object is
        ready for ``.predict()`` calls; it cannot be re-fit without re-training
        from scratch.
        """
        import xgboost as xgb

        from ..models.layer2 import Layer2Model, load_config
        from ..models.threshold import ThresholdClassifier

        p = Path(path)
        meta = json.loads((p / "meta.json").read_text())
        labels: tuple[str, ...] = tuple(meta["labels"])
        feature_columns: tuple[str, ...] = tuple(meta["feature_columns"])

        booster = xgb.Booster()
        booster.load_model(str(p / "booster.ubj"))

        cfg = load_config()
        layer2 = Layer2Model(
            config=cfg,
            labels=labels,
            feature_columns=feature_columns,
            booster=booster,
        )

        tc = ThresholdClassifier(layer2)
        tc.thresholds = np.load(str(p / "thresholds.npy"))
        return cls(model=tc)

    @classmethod
    def build(
        cls,
        val_df: pd.DataFrame,
        train_df: pd.DataFrame | None = None,
        class_weight: str = "balanced",
    ) -> "Predictor":
        """Train a balanced Layer 2 model + threshold tuner and wrap it.

        This is a convenience factory for tests and scripts.  Production use
        should train externally and pass the fitted model to ``Predictor()``.

        Parameters
        ----------
        val_df
            Validation DataFrame (built by ``build_features``). Used for early
            stopping and threshold tuning.
        train_df
            Training DataFrame.  If ``None``, the caller is responsible for
            providing a pre-trained model to ``Predictor()`` directly.
        class_weight
            Passed to ``Layer2Model.fit``.  ``"balanced"`` is the default.
        """
        from ..models.layer2 import Layer2Model, load_config
        from ..models.threshold import ThresholdClassifier

        cfg = load_config()
        model = Layer2Model(config=cfg).fit(train_df, val_df, class_weight=class_weight)
        tuned = ThresholdClassifier(model).fit(val_df)
        return cls(model=tuned)

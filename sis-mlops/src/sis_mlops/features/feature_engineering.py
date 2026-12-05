"""Transformador de variables para series de tiempo (fit / transform, persistible).

Regla anti-fuga: la fila del periodo *t* solo usa valores observados hasta *t − horizon*.
Todas las variables móviles se calculan sobre la serie ya desplazada `horizon` meses.

Variables:
- lags (`lag_k`), medias y desvíos móviles (`roll_mean_w`, `roll_std_w`),
- media exponencial (`ewm_mean`), media expansiva (`expanding_mean`),
- momentum (`lag_h − roll_mean_w`) y variación interanual (`yoy_ratio`),
- calendario cíclico (`month_sin`, `month_cos`, `month`, `quarter`),
- columnas de grupo como categóricas nativas (categorías aprendidas en `fit`).
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from sis_mlops.data import PERIOD_COLUMN
from sis_mlops.exceptions import SisMlopsError
from sis_mlops.settings import FeaturesConfig


class FeatureEngineer:
    def __init__(
        self,
        config: FeaturesConfig,
        group_columns: list[str],
        categorical_columns: list[str],
        target_column: str,
    ) -> None:
        self.config = config
        self.group_columns = group_columns
        self.categorical_columns = categorical_columns
        self.target_column = target_column
        self.categories_: dict[str, list[str]] = {}
        self.feature_names_: list[str] = []
        self.is_fitted_ = False

    @property
    def max_history(self) -> int:
        """Meses de historia necesarios para calcular todas las variables de una fila."""
        return max(
            [*self.config.lags, *(w + self.config.horizon for w in self.config.rolling_windows)]
        )

    def fit(self, data: pd.DataFrame) -> FeatureEngineer:
        if self.config.include_group_features:
            self.categories_ = {
                c: sorted(data[c].astype(str).unique().tolist()) for c in self.categorical_columns
            }
        self.feature_names_ = [c for c in self._build(data).columns if self._is_feature(c)]
        self.is_fitted_ = True
        return self

    def transform(self, data: pd.DataFrame, drop_warmup: bool | None = None) -> pd.DataFrame:
        if not self.is_fitted_:
            raise SisMlopsError("FeatureEngineer no está ajustado: llame primero a fit()")
        frame = self._build(data)
        drop = self.config.drop_warmup if drop_warmup is None else drop_warmup
        if drop:
            frame = frame.loc[frame[f"lag_{max(self.config.lags)}"].notna()]
        return frame.reset_index(drop=True)

    def fit_transform(self, data: pd.DataFrame) -> pd.DataFrame:
        return self.fit(data).transform(data)

    def matrix(self, frame: pd.DataFrame) -> pd.DataFrame:
        """Matriz X con las columnas en el orden aprendido."""
        missing = [c for c in self.feature_names_ if c not in frame.columns]
        if missing:
            raise SisMlopsError(f"Faltan variables en la matriz: {missing}")
        return frame[self.feature_names_]

    # -------------------------------------------------------------------------

    def _is_feature(self, column: str) -> bool:
        return (
            column not in {PERIOD_COLUMN, self.target_column}
            and (column not in self.group_columns or column in self.categorical_columns)
            and (self.config.include_group_features or column not in self.group_columns)
        )

    def _build(self, data: pd.DataFrame) -> pd.DataFrame:
        cfg = self.config
        frame = data.sort_values([*self.group_columns, PERIOD_COLUMN]).reset_index(drop=True).copy()
        keys = [frame[c] for c in self.group_columns]
        target = frame[self.target_column].astype(float)
        grouped = target.groupby(keys, sort=False)
        shifted = grouped.shift(cfg.horizon)
        by_shifted = shifted.groupby(keys, sort=False)

        new: dict[str, pd.Series] = {}
        for lag in cfg.lags:
            new[f"lag_{lag}"] = grouped.shift(lag)
        for window in cfg.rolling_windows:
            new[f"roll_mean_{window}"] = by_shifted.transform(
                lambda s, w=window: s.rolling(w, min_periods=w).mean()
            )
            new[f"roll_std_{window}"] = by_shifted.transform(
                lambda s, w=window: s.rolling(w, min_periods=w).std()
            )
        new["ewm_mean"] = by_shifted.transform(lambda s: s.ewm(alpha=cfg.ewm_alpha).mean())
        new["expanding_mean"] = by_shifted.transform(lambda s: s.expanding().mean())
        first_window = min(cfg.rolling_windows)
        new["momentum"] = new[f"lag_{cfg.horizon}"] - new[f"roll_mean_{first_window}"]
        lag_12 = new["lag_12"]
        new["yoy_ratio"] = (new[f"lag_{cfg.horizon}"] / lag_12.where(lag_12 > 0)).replace(
            [np.inf, -np.inf], np.nan
        )
        if cfg.calendar_features:
            month = frame[PERIOD_COLUMN].dt.month
            new["month"] = month
            new["quarter"] = frame[PERIOD_COLUMN].dt.quarter
            new["month_sin"] = np.sin(2 * np.pi * month / 12)
            new["month_cos"] = np.cos(2 * np.pi * month / 12)

        frame = pd.concat([frame, pd.DataFrame(new, index=frame.index)], axis=1)
        if cfg.include_group_features:
            for column in self.categorical_columns:
                frame[column] = pd.Categorical(
                    frame[column].astype(str), categories=self.categories_.get(column)
                )
        return frame

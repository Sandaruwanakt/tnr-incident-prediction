"""Reusable feature preparation for the TNR coursework.

AI-assisted implementation: review and acknowledge according to course rules.
"""
import numpy as np
from sklearn.base import BaseEstimator, TransformerMixin


class TNRFeatureBuilder(TransformerMixin, BaseEstimator):
    """Apply deterministic, row-level rules before learned preprocessing."""

    def fit(self, X, y=None):
        return self

    def transform(self, X):
        result = X.copy()
        valid_bounds = (
            result['temp_min'].notna()
            & result['temp_max'].notna()
            & result['temp_min'].le(result['temp_max'])
        )
        invalid_temp = valid_bounds & (
            result['temp'].lt(result['temp_min'])
            | result['temp'].gt(result['temp_max'])
        )
        result.loc[invalid_temp, 'temp'] = np.nan
        # Combined expected boarding and alighting demand at the station.
        result['forecast_passenger_exchange'] = (
            result['on_train_forecast'] + result['off_train_forecast']
        )
        # Preserve proximity between 23:00 and 00:00.
        angle = 2 * np.pi * result['location_hour'] / 24
        result['hour_sin'] = np.sin(angle)
        result['hour_cos'] = np.cos(angle)
        return result

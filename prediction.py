"""Validated prediction and per-session monitoring for the coursework app."""
from datetime import datetime, timezone
from pathlib import Path
from time import perf_counter
import json
import joblib
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
SETTINGS = json.loads((ROOT / 'model_settings.json').read_text())
BASELINE = json.loads((ROOT / 'monitor_baseline.json').read_text())


def load_pipeline():
    return joblib.load(ROOT / SETTINGS['model_path'])


def validate_frame(data: pd.DataFrame) -> tuple[pd.DataFrame, list[str]]:
    if not 1 <= len(data) <= 1000:
        raise ValueError('Provide between 1 and 1,000 records.')
    if data.columns.duplicated().any():
        raise ValueError('Column names must be unique.')
    required = SETTINGS['required_fields']
    missing = sorted(set(required) - set(data.columns))
    if missing:
        raise ValueError('Missing columns: ' + ', '.join(missing))
    frame = data[required].copy()
    notices = []
    extras = set(data.columns) - set(required)
    if extras:
        notices.append('Extra columns are ignored; target labels are never used for prediction.')
    for col in SETTINGS['numeric_fields'] + ['year', 'train_service']:
        if frame[col].map(lambda value: isinstance(value, (bool, np.bool_))).any():
            raise ValueError(f'{col}: provide numbers, not true/false values.')
        try:
            frame[col] = pd.to_numeric(frame[col], errors='raise').astype(float)
        except (ValueError, TypeError) as error:
            raise ValueError(f'{col}: provide numeric values or blank measurements.') from error
        if np.isinf(frame[col]).any():
            raise ValueError(f'{col}: infinite values are not supported.')
    for col in ['year', 'train_service', 'location_hour']:
        values = frame[col]
        if values.isna().any() or (values % 1 != 0).any():
            raise ValueError(f'{col}: provide whole numbers without missing values.')
        frame[col] = values.astype(int)
    if not frame.location_hour.between(0, 23).all():
        raise ValueError('location_hour must be between 0 and 23.')
    for col in ['on_train_bookings', 'off_train_bookings', 'on_train_forecast',
                'off_train_forecast', 'rain_1h', 'snow_1h', 'wind_speed']:
        if frame[col].lt(0).any():
            raise ValueError(f'{col} cannot be negative.')
    for col in ['humidity', 'clouds_all']:
        if not frame[col].dropna().between(0, 100).all():
            raise ValueError(f'{col} must be between 0 and 100.')
    if frame.temp_min.gt(frame.temp_max).any():
        raise ValueError('Minimum temperature cannot exceed maximum temperature.')
    for col, categories in SETTINGS['categories'].items():
        if col not in ['year', 'train_service']:
            if frame[col].isna().any():
                raise ValueError(f'{col}: provide a category for every record.')
            frame[col] = frame[col].astype(str).str.strip()
            if frame[col].eq('').any():
                raise ValueError(f'{col}: blank categories are not supported.')
        unknown = int((~frame[col].isin(categories)).sum())
        if unknown:
            notices.append(f'{col}: {unknown} value(s) were not seen during training; interpret results cautiously.')
    invalid_temp = frame.temp.lt(frame.temp_min) | frame.temp.gt(frame.temp_max)
    if invalid_temp.any():
        notices.append(f'{int(invalid_temp.sum())} temperature reading(s) outside their bounds will be treated as missing.')
    if frame[SETTINGS['numeric_fields']].isna().any().any():
        notices.append('Missing numeric measurements are filled using the training-fitted preprocessing pipeline.')
    return frame, notices


def predict_frame(data: pd.DataFrame, pipeline):
    start = perf_counter()
    frame, notices = validate_frame(data)
    probability = pipeline.predict_proba(frame)[:, 1]
    alerts = probability >= SETTINGS['threshold']
    result = pd.DataFrame({'record': np.arange(1, len(frame)+1),
        'incident_probability': probability,
        'decision': np.where(alerts, 'Review suggested', 'Below alert threshold')})
    cleaned = pipeline.named_steps['preprocessing'].named_steps['features'].transform(frame)
    numeric = {}
    for col, reference in BASELINE['numeric'].items():
        values = cleaned[col].to_numpy(dtype=float)
        counts, _ = np.histogram(values[np.isfinite(values)], [-np.inf, *reference['cuts'], np.inf])
        numeric[col] = {'counts': counts.tolist(), 'missing': int(np.isnan(values).sum())}
    event = {'timestamp_utc': datetime.now(timezone.utc).isoformat(), 'records': len(frame),
        'alerts': int(alerts.sum()), 'probability_sum': float(probability.sum()),
        'latency_ms': (perf_counter()-start)*1000, 'numeric': numeric,
        'unknown_categories': {col: int((~frame[col].isin(values)).sum())
                               for col, values in BASELINE['categories'].items()}}
    return result, notices, event


def monitoring_summary(events: list[dict]):
    total = sum(event['records'] for event in events)
    if not total:
        return {}, pd.DataFrame()
    rows = []
    for col, reference in BASELINE['numeric'].items():
        counts = np.sum([event['numeric'][col]['counts'] for event in events], axis=0)
        observed = (counts+.5)/(counts.sum()+.5*len(counts))
        expected = np.asarray(reference['proportions'])
        psi = float(np.sum((observed-expected)*np.log(observed/expected)))
        missing_rate = sum(event['numeric'][col]['missing'] for event in events)/total
        status = 'More records needed' if total < 200 else (
            'Review input changes' if psi > .2 or missing_rate > reference['missing_rate']+.05 else 'No trigger')
        rows.append({'Feature': col, 'PSI': psi, 'Missing (%)': missing_rate*100,
                     'Baseline missing (%)': reference['missing_rate']*100, 'Status': status})
    summary = {'records': total, 'requests': len(events),
        'alert_rate': sum(event['alerts'] for event in events)/total,
        'mean_probability': sum(event['probability_sum'] for event in events)/total,
        'p95_latency_ms': float(np.quantile([event['latency_ms'] for event in events], .95)),
        'unknown_category_rates': {col:sum(event['unknown_categories'][col] for event in events)/total
                                   for col in BASELINE['categories']}}
    return summary, pd.DataFrame(rows)

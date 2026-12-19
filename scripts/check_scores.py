"""
Check how well the model finds accidents in police stops that it has not seen.

Loads the public data itself and needs no key. Takes a few minutes.
Usage: python scripts/check_scores.py
"""

import io
import sys
from pathlib import Path

import pandas as pd
import requests
from sklearn.base import clone
from sklearn.metrics import precision_score, roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold, StratifiedKFold, cross_val_predict

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from src.config import STATE_LIST
from src.data_processing import clean_traffic_data
from src.features import create_model_features
from src.models import load_model_assets, prepare_prediction_input

VIOLATIONS_URL = 'https://data.montgomerycountymd.gov/resource/4mse-ku6q.csv'
WEATHER_URL = 'https://archive-api.open-meteo.com/v1/archive'
FIRST_DAY = '2012-01-01'
LATER_FROM = '2025-08-29'  # The training data of the saved model ends the day before
LAST_DAY = '2026-11-30'  # Fixed, so that every run uses the same violations


def load_violations() -> pd.DataFrame:
    """Load the violations of the six states from the open data site of Montgomery County."""
    names = {
        'seq_id': 'Stop', 'date_of_stop': 'Date Of Stop', 'time_of_stop': 'Time Of Stop',
        'latitude': 'Latitude', 'longitude': 'Longitude', 'accident': 'Accident',
        'state': 'State', 'vehicle_type': 'VehicleType', 'gender': 'Gender'
    }
    response = requests.get(VIOLATIONS_URL, timeout=300, params={
        '$select': ','.join(names),
        '$where': f"state in {tuple(STATE_LIST)} and date_of_stop <= '{LAST_DAY}'",
        '$limit': 1000000
    })
    response.raise_for_status()
    df = pd.read_csv(io.StringIO(response.text)).rename(columns=names)
    df['Date Of Stop'] = df['Date Of Stop'].str[:10]
    df = clean_traffic_data(df)
    return df.sort_values(list(df.columns), ignore_index=True)  # The same order in every run


def add_weather(df: pd.DataFrame) -> pd.DataFrame:
    """Add the hourly weather. One place in the county stands for all stops."""
    names = {
        'temperature_2m': 'temperature', 'precipitation': 'precipitation', 'snowfall': 'snowfall',
        'windspeed_10m': 'windspeed', 'weathercode': 'weathercode'
    }
    response = requests.get(WEATHER_URL, timeout=300, params={
        'latitude': 39.1, 'longitude': -77.15, 'start_date': FIRST_DAY, 'end_date': LAST_DAY,
        'hourly': ','.join(names)
    })
    response.raise_for_status()
    weather = pd.DataFrame(response.json()['hourly']).rename(columns=names)
    weather.index = pd.to_datetime(weather.pop('time'))
    # The weather is in GMT and the stops are in local time. The notebook did not convert them,
    # so the training weather is 4 or 5 hours too early. This script repeats that on purpose.
    hour = df['DateTime'].dt.floor('h')
    return df.join(weather.reindex(hour).reset_index(drop=True))


def show(test: str, accident: pd.Series, score) -> None:
    """Print one line of the result table."""
    alarm = score >= 0.5
    found = f'{(alarm & (accident == 1)).sum():,} of {accident.sum():,}'
    precision = f'{precision_score(accident, alarm):.2f}' if alarm.any() else 'no alarm'
    print(f'{test:<48}{found:<18}{precision:<12}{roc_auc_score(accident, score):.2f}')


if __name__ == '__main__':
    model, columns = load_model_assets(
        PROJECT_ROOT / 'models' / 'accident_predictor_model.pkl',
        PROJECT_ROOT / 'models' / 'model_columns.pkl'
    )
    print('Loading violations and weather...')
    data = create_model_features(add_weather(load_violations()))
    X, y, stop = prepare_prediction_input(data, columns), data['Accident'], data['Stop']
    later = data['DateTime'] >= LATER_FROM
    for period, rows in [(f'before {LATER_FROM}', ~later), (f'{LATER_FROM} to {LAST_DAY}', later)]:
        print(f'Violations {period}: {rows.sum():,} from {stop[rows].nunique():,} stops, '
              f'{y[rows].sum():,} with an accident')

    print('Training 10 forests...\n')
    print(f'{"Test":<48}{"Accidents found":<18}{"Precision":<12}AUC (0.5 is chance)')
    recipe = clone(model)  # The same settings as the saved model, not yet trained
    for test, folds in [
        ('Same recipe, random split', StratifiedKFold(5, shuffle=True, random_state=0)),
        ('Same recipe, whole stops held out', StratifiedGroupKFold(5, shuffle=True, random_state=0))
    ]:
        scores = cross_val_predict(recipe, X[~later], y[~later], groups=stop[~later], cv=folds, method='predict_proba')
        show(test, y[~later], scores[:, 1])
    scores = model.predict_proba(X[later])[:, 1]
    show('Saved model, violations after its training data', y[later], scores)
    print(f'\nScores under 25% ("Low") on the later violations: {(scores < 0.25).mean():.1%}')

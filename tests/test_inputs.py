"""
Check that the app gives the model the same inputs as the training data.

Needs no network. Usage: python tests/test_inputs.py
"""

import datetime
import sys
from pathlib import Path
from unittest.mock import patch

import joblib
import pandas as pd
from streamlit.testing.v1 import AppTest

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

import src.models
from src.config import WEATHER_CODE_MAP

COLUMNS = joblib.load(PROJECT_ROOT / 'models' / 'model_columns.pkl')

# A row of the training data: row 2 in the output of notebook cells 7 and 10
TRAINING_ROW = {
    'temperature': 14.7, 'precipitation': 0.1, 'snowfall': 0.0, 'windspeed': 13.9,
    'Hour': 2, 'DayOfWeek': 'Sunday', 'Month': 4, 'PartOfDay': 'Night',
    'WeatherCondition': 'Light Drizzle', 'VehicleType': '02 - Automobile', 'State': 'DC', 'Gender': 'M'
}


def columns_set(feature, value):
    """Return the model columns of one feature that get a 1 for this value."""
    row = pd.DataFrame([{**TRAINING_ROW, feature: value}])
    encoded = src.models.prepare_prediction_input(row, COLUMNS).iloc[0]
    return [name for name in COLUMNS if name.startswith(f'{feature}_') and encoded[name]]


def test_month_reaches_the_model():
    # January has no column: the model sees it as no other month
    for month in range(2, 13):
        assert columns_set('Month', month) == [f'Month_{month}'], month


def test_model_knows_every_weather_condition():
    # Clear has no column: the model sees it as no other condition
    for condition in set(WEATHER_CODE_MAP.values()) - {'Clear'}:
        assert len(columns_set('WeatherCondition', condition)) == 1, condition


def test_app_builds_the_training_row():
    """Run the app with the time and weather of the training row. The 65 columns must be the same."""
    class Clock(datetime.datetime):
        @classmethod
        def now(cls, tz=None):
            assert tz, 'The app must use the clock at the address, not the clock of the server'
            return datetime.datetime(2023, 4, 30, 6, 59, tzinfo=datetime.timezone.utc).astimezone(tz)

    weather = {
        'current': {'temperature_2m': 58.46, 'weather_code': 51, 'wind_speed_10m': 13.9 / 1.60934},
        'hourly': {'precipitation': [0.1], 'snowfall': [0.0]}
    }
    app = AppTest.from_file(str(PROJECT_ROOT / 'streamlit_app' / 'main.py'), default_timeout=60)
    for key, value in {'selected_address': 'Test', 'lat': 39.16, 'lon': -77.23, 'prev_state': 'DC'}.items():
        app.session_state[key] = value
    prepare = src.models.prepare_prediction_input
    with patch('datetime.datetime', Clock), patch('requests.get') as get, \
            patch('src.models.prepare_prediction_input', wraps=prepare) as spy:
        get.return_value.json.return_value = weather
        app.run()
        next(button for button in app.button if 'Predict' in button.label).click().run()
    problems = [message.value for message in [*app.exception, *app.error, *app.warning]]
    assert not problems, problems

    built = prepare(*spy.call_args.args).iloc[0].astype(float)
    expected = pd.Series(0.0, index=COLUMNS)
    for name in ['temperature', 'precipitation', 'windspeed', 'Hour']:
        expected[name] = TRAINING_ROW[name]
    for name in ['DayOfWeek', 'Month', 'PartOfDay', 'WeatherCondition', 'VehicleType', 'State', 'Gender']:
        expected[f'{name}_{TRAINING_ROW[name]}'] = 1.0
    assert len(built) == 65 and list(built.index) == list(COLUMNS)
    wrong = [name for name in COLUMNS if abs(built[name] - expected[name]) > 1e-6]
    assert not wrong, wrong


if __name__ == '__main__':
    test_month_reaches_the_model()
    test_model_knows_every_weather_condition()
    test_app_builds_the_training_row()
    print('All 3 checks passed.')

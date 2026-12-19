# 🚦 RoadRisk AI

[![Python](https://img.shields.io/badge/Python-3.9+-blue.svg)](https://www.python.org/)
[![Streamlit](https://img.shields.io/badge/Streamlit-1.28+-FF4B4B.svg)](https://streamlit.io/)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)
[![scikit-learn](https://img.shields.io/badge/scikit--learn-1.3--1.9-orange.svg)](https://scikit-learn.org/)
[![Live Demo](https://img.shields.io/badge/Demo-Live-success.svg)](https://roadrisk-ai.streamlit.app)

> **A Streamlit app that feeds live weather and local time into a Random Forest trained on police traffic stops.**

[▶️ Live Demo](https://roadrisk-ai.streamlit.app)

The free host puts the app to sleep after 12 hours without visitors. If you see its sleeping page, press the button there.

---

## 📌 Overview

Pick an address in one of six states. The app looks up the place, its local time and its current weather. A Random Forest then returns a score from 0 to 100%.

| Input | Source |
|-------|--------|
| 📍 **State** | Your choice: DC, PA, FL, NC, NY or CA. In the training data this is the state of the license plate, not the place of the stop |
| 🌤️ **Weather** | Open-Meteo: temperature, rain, snow, wind and conditions at the address |
| 🕐 **Time** | Hour, weekday and month at the address, or a part of the day that you choose |
| 🚗 **Vehicle and driver** | Vehicle type and driver gender |

**Read this before you trust a score.** The model learned from violations that police wrote in Montgomery County, Maryland, from 2012 to August 2025. It learned whether a violation involved an accident, not whether a trip will end in one. A later test showed that it does not work on new stops. Of 4,077 violations issued after the training data ended, 122 involved an accident, and the model found none of them. [The test is below](#how-good-is-the-model).

The project shows how to connect live data to a model. It is not a guide to road safety.

---

## ✨ Key Features

- 🔍 **Address Search** - Looks in a box around the chosen state with Photon, or with Nominatim if Photon finds nothing
- 🌍 **Location-Aware Time** - Automatically detects timezone for selected location
- 🌡️ **Live Weather** - Real-time weather conditions from Open-Meteo API
- 📊 **Visual Risk Gauge** - Color-coded risk levels (Low/Moderate/High)
- 💬 **Risk Message** - One fixed message for each risk level
- 🗺️ **Interactive Map** - Shows selected location

---

## 🛠️ Technologies Used

| Category | Technology |
|----------|------------|
| **Frontend** | [Streamlit](https://streamlit.io/) |
| **ML Model** | [scikit-learn](https://scikit-learn.org/) (Random Forest) |
| **Geocoding** | [Photon](https://photon.komoot.io/) + [Nominatim](https://nominatim.org/) |
| **Weather API** | [Open-Meteo](https://open-meteo.com/) |
| **Timezone** | [TimezoneFinder](https://github.com/jannikmi/timezonefinder) + [pytz](https://pythonhosted.org/pytz/) |
| **Data Processing** | Pandas, NumPy |

---

## 📁 Project Structure

```
roadrisk-ai/
├── models/                  # Trained model artifacts (.pkl)
├── notebooks/               # The notebook that trained the model
├── scripts/
│   └── check_scores.py      # Tests the model on stops it has not seen
├── src/                     # Reusable Python modules
│   ├── config.py            # Constants and mappings
│   ├── data_processing.py   # Data cleaning functions
│   ├── features.py          # Feature engineering
│   └── models.py            # Model loading utilities
├── streamlit_app/           # Streamlit web application
│   └── main.py
├── tests/
│   └── test_inputs.py       # Checks the inputs that the model gets
├── .streamlit/              # Streamlit Cloud config
├── run.py                   # App launcher script
├── requirements.txt         # Python dependencies
└── README.md
```

---

## 🚀 Quick Start

### Prerequisites
- Python 3.9+
- pip

### Installation

1. **Clone the repository**
   ```bash
   git clone https://github.com/sr-dotcom/roadrisk-ai.git
   cd roadrisk-ai
   ```

2. **Create a virtual environment** (recommended)
   ```bash
   python -m venv .venv
   source .venv/bin/activate  # On Windows: .venv\Scripts\activate
   ```

3. **Install dependencies**
   ```bash
   pip install -r requirements.txt
   ```

4. **Run the application**
   ```bash
   python run.py
   ```
   Or directly:
   ```bash
   streamlit run streamlit_app/main.py
   ```

5. **Open your browser** at `http://localhost:8501`

---

## 📊 Model Information

| Aspect | Details |
|--------|---------|
| **Algorithm** | Random Forest Classifier |
| **Features** | Weather, time, state of the license plate, vehicle type, driver gender |
| **Data** | 31,707 violations from [Montgomery County open data](https://data.montgomerycountymd.gov/d/4mse-ku6q), with hourly weather from Open-Meteo. 80% for training, 20% for testing |
| **Output** | A score from 0 to 100%. It is not the chance of an accident |

### How good is the model?

The notebook tested the model on a random 20% of the violations. The model found 130 of 208 accidents, with a precision of 0.67. That test was too easy. One police stop often has several violations with the same inputs, so parts of the same stop were in the training data and in the test data.

A later test kept whole stops apart, and also used violations that are newer than the training data:

| Test | Accidents found | Precision | AUC |
|------|-----------------|-----------|-----|
| Same recipe, random split | 1,452 of 2,136 | 0.66 | 0.89 |
| Same recipe, whole stops held out | 16 of 2,136 | 0.07 | 0.55 |
| Saved model, violations after its training data | 0 of 122 | no alarm | 0.47 |

An accident counts as found when the score is 50% or more. An AUC of 0.5 is no better than chance. The first two rows use all 84,963 violations of the training period. The notebook used only 31,707 of them, because its other weather requests failed. On the later violations 99.8% of the scores were under 25%, so expect almost every score to be Low.

The saved model has one known fault: its training weather is 4 or 5 hours too early, because the notebook read GMT hours as local hours.

### Check it yourself

```bash
python scripts/check_scores.py   # Prints the table above. Loads the public data, needs no key, takes a few minutes
python tests/test_inputs.py      # Checks that the app gives the model the right inputs. Needs no network
```

### Risk Levels
The app adds one of three fixed messages to the score:
- 🟢 **Low Risk** (0-25%): Favorable conditions - standard caution advised
- 🟡 **Moderate Risk** (25-50%): Extra caution recommended
- 🔴 **High Risk** (50%+): Consider delaying travel or use extreme caution

---

## 🌐 Deployment

### Live Demo
**[https://roadrisk-ai.streamlit.app](https://roadrisk-ai.streamlit.app)**

### Deploy Your Own
1. Fork this repository
2. Go to [share.streamlit.io](https://share.streamlit.io)
3. Connect your GitHub account
4. Select this repository
5. Set main file: `streamlit_app/main.py`
6. Deploy!

---

## 📝 License

This project is licensed under the [MIT License](LICENSE).

---

## 👤 Author

**Naga Sathwik Reddy Gona**  
Master's in Data Science and Business Analytics  
University of North Carolina at Charlotte

Built by a team of five, August to November 2025. Naga Sathwik Reddy Gona led the team and built the features, the model and the app.

[![GitHub](https://img.shields.io/badge/GitHub-sr--dotcom-181717?logo=github)](https://github.com/sr-dotcom)

---

## 🙏 Acknowledgments

- [Montgomery County, Maryland](https://data.montgomerycountymd.gov/d/4mse-ku6q) for the traffic violations data
- [Open-Meteo](https://open-meteo.com/) for free weather API
- [Photon/Komoot](https://photon.komoot.io/) for geocoding services
- [OpenStreetMap/Nominatim](https://nominatim.org/) for fallback geocoding
- [Streamlit](https://streamlit.io/) for the web framework

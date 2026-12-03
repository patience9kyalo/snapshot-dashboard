# COVID-19 Global Snapshot Dashboard

<img width="943" height="476" alt="git" src="https://github.com/user-attachments/assets/50420e63-f387-4dc9-bdf8-fdef32fe93d1" />


A Streamlit dashboard for exploring a snapshot of COVID-19 data from 187 countries and regions. The app combines summary metrics, interactive choropleth mapping, machine-learning clustering, and model evaluation.

## Features

- Filter countries by WHO region
- View confirmed cases, deaths, recoveries, active cases, and case ratios
- Explore countries on an interactive Plotly world map
- Switch map metrics and linear or logarithmic colour scales
- Cluster countries into three groups with KMeans
- View the clustering silhouette score
- Compare baseline, logistic regression, SVM, and random forest classifiers
- Evaluate models with cross-validated accuracy and F1 scores

## Dataset

The application reads `data/country_wise_latest.csv`, which contains 187 country and region records. Its fields include:

- Confirmed, deaths, recovered, and active cases
- New cases, deaths, and recoveries
- Death and recovery rates per 100 cases
- Confirmed cases from the previous week
- Weekly change and percentage increase
- WHO region

Country names are converted to ISO-3 codes for map rendering. Special country names that are not recognized directly by `pycountry` are handled with explicit mappings.

## Tech Stack

- Python
- Streamlit
- Pandas
- NumPy
- Pycountry
- Scikit-learn
- Plotly Express

## Getting Started

### Prerequisites

- Python 3.10 or newer
- Internet access for the initial package installation

### Installation

Clone or download the project, open a terminal in the project directory, and create a virtual environment:

```powershell
python -m venv .venv
```

Activate the environment in Windows PowerShell:

```powershell
.venv\Scripts\Activate.ps1
```

If script execution is disabled, activate it from Command Prompt instead:

```bat
.venv\Scripts\activate.bat
```

Install the required packages:

```powershell
pip install streamlit pandas numpy pycountry scikit-learn plotly
```

### Run the Dashboard

```powershell
streamlit run app.py
```

Streamlit will print a local URL, usually `http://localhost:8501`. Open it in a browser to use the dashboard.

## Analysis Overview

### Feature Engineering

The application creates log-transformed versions of outbreak counts, ratio features, new-case momentum features, and optional WHO-region indicators.

### Clustering

Countries are standardized and grouped with KMeans using three clusters. The clustering quality is reported using the silhouette score.

### Classification

The project evaluates whether current country features predict whether weekly percentage growth is above or below a threshold derived from the upper 1/3 of observations:

- Dummy classifier as a baseline
- Logistic regression
- Support vector classifier
- Random forest classifier

Accuracy and F1 scores are calculated with 5-fold stratified cross-validation.

## Project Structure

```text
covid-19 analysis/
|-- app.py                         # Streamlit dashboard and analysis
|-- app.ipynb                      # Notebook development/reference
|-- data/
|   `-- country_wise_latest.csv    # COVID-19 country snapshot
|-- README.md
`-- .venv/                         # Optional local virtual environment
```

## Notes

- This dashboard displays the supplied dataset snapshot and is not an automatically updating live feed.
- Cross-validated results describe model performance on this dataset and should not be interpreted as evidence of causation or a real-time forecast.

# Traffic Demand Prediction using CatBoost

## Overview

This project implements a machine learning pipeline for predicting traffic demand using CatBoost Regressor. The model combines categorical, numerical, and engineered temporal features to learn traffic patterns and generate demand forecasts.

## Features

### Original Features

* geohash
* day
* RoadType
* NumberofLanes
* LargeVehicles
* Landmarks
* Temperature
* Weather
* timestamp

### Engineered Features

* hour
* minute
* time_of_day
* hour_sin
* hour_cos

## Feature Engineering

The timestamp column is transformed into multiple features:

* **hour** – extracted from timestamp
* **minute** – extracted from timestamp
* **time_of_day** – minutes since midnight
* **hour_sin** and **hour_cos** – cyclic encoding of hour to capture daily periodic patterns

Cyclic encoding helps the model understand that times such as 23:00 and 00:00 are temporally close.

## Model

**CatBoostRegressor**

### Hyperparameters

```text
iterations = 5000
learning_rate = 0.05
depth = 10
loss_function = RMSE
```

### Categorical Features

```text
geohash
RoadType
LargeVehicles
Landmarks
Weather
```

Missing categorical values are replaced with `"UNKNOWN"` before training.

## Project Structure

```text
.
├── train.py
├── README.md
├── requirements.txt
├── .gitignore
└── data/
    ├── train.csv
    └── test.csv
```

## Getting Started

### Clone the Repository

```bash
git clone https://github.com/codeengine67/traffic-demand-prediction.git
cd traffic-demand-prediction
```

### Create a Virtual Environment

```bash
python3 -m venv venv
```

Activate it:

#### Linux / macOS

```bash
source venv/bin/activate
```

#### Windows

```bash
venv\Scripts\activate
```

### Install Dependencies

```bash
pip install -r requirements.txt
```

## Dataset Setup

Place the dataset files inside the `data` directory:

```text
data/
├── train.csv
└── test.csv
```

> Note: The dataset is not included in this repository.

## Run the Project

```bash
python3 train.py
```

## Output

The script generates:

```text
submission.csv
```

with the following columns:

```text
Index
demand
```

## Training Pipeline

1. Load training and test datasets
2. Extract temporal features from timestamp
3. Apply cyclic hour encoding
4. Handle categorical features
5. Train CatBoostRegressor
6. Generate predictions for the test dataset
7. Export results to `submission.csv`

## Evaluation

During experimentation, model performance was evaluated using the R² (coefficient of determination) metric before training the final model on the complete training dataset.

## Future Improvements

* Cross-validation
* Hyperparameter optimization
* Geospatial feature engineering
* Model ensembling
* Advanced temporal feature extraction



## Author

Parijat Dey

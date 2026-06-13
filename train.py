import pandas as pd
import numpy as np
from catboost import CatBoostRegressor


print("Loading datasets...")

train = pd.read_csv("data/train.csv")
test = pd.read_csv("data/test.csv")

print("Train shape:", train.shape)
print("Test shape:", test.shape)

TARGET = "demand"

# Split features and target
X = train.drop(columns=[TARGET])
y = train[TARGET]

X_test = test.copy()

# Extract hour and minute from timestamp

X["hour"] = X["timestamp"].str.split(":").str[0].astype(int)
X["minute"] = X["timestamp"].str.split(":").str[1].astype(int)

X_test["hour"] = X_test["timestamp"].str.split(":").str[0].astype(int)
X_test["minute"] = X_test["timestamp"].str.split(":").str[1].astype(int)

# Cyclic hour encoding

X["hour_sin"] = np.sin(2 * np.pi * X["hour"] / 24)
X["hour_cos"] = np.cos(2 * np.pi * X["hour"] / 24)

X_test["hour_sin"] = np.sin(2 * np.pi * X_test["hour"] / 24)
X_test["hour_cos"] = np.cos(2 * np.pi * X_test["hour"] / 24)



X["time_of_day"] = X["hour"] * 60 + X["minute"]
X_test["time_of_day"] = X_test["hour"] * 60 + X_test["minute"]

X = X.drop(columns=["timestamp"])
X_test = X_test.drop(columns=["timestamp"])


# Explicit categorical columns

cat_features = [
    "geohash",
    "RoadType",
    "LargeVehicles",
    "Landmarks",
    "Weather"
]

# Force categorical columns to string
for col in cat_features:
    X[col] = X[col].fillna("UNKNOWN").astype(str)
    X_test[col] = X_test[col].fillna("UNKNOWN").astype(str)

print("\nCategorical features:")
print(cat_features)

print("\nMissing values in categorical columns:")
print(X[cat_features].isna().sum())

# Create validation split


print("\nTraining model...")

model = CatBoostRegressor(
    iterations=5000,
    learning_rate=0.05,
    depth=10,
    loss_function="RMSE",
    verbose=100
)

model.fit(
    X,
    y,
    cat_features=cat_features
)



print("Generating predictions for test set...")

predictions = model.predict(X_test)

submission = pd.DataFrame({
    "Index": test["Index"],
    "demand": predictions
})

submission.to_csv("submission.csv", index=False)

print("Submission file created!")
print(submission.head())


import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from xgboost import XGBRegressor
from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OrdinalEncoder, StandardScaler
from sklearn.metrics import mean_squared_error

import pvlib

train_data_path = r"3_8760\simulation.parquet"


def get_feature_pipeline(num_features=None, cat_features=None):
    """Constructs a data preprocessing pipeline for the dataset, which includes transformations for both numerical and categorical features."""
    if num_features is None:
        num_features = ["CustomColumn1", "CustomColumn2"]
    # imputer fills in missing values, scaler standardizes the features to have mean 0 and variance 1
    num_transformer = Pipeline(steps=[("imputer", SimpleImputer(strategy="median")), ("scaler", StandardScaler())])

    if cat_features is None:
        cat_features = ["CustomColumn1", "CustomColumn2"]
    # imputer fills in missing values with the string "missing", onehot encoder converts categorical variables into a one-hot encoded format, where each category is represented as a binary vector
    cat_transformer = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="constant", fill_value="missing")),
            ("ordinal", OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1)),
        ]
    )

    preprocessor = ColumnTransformer(transformers=[("num", num_transformer, num_features), ("cat", cat_transformer, cat_features)])

    return preprocessor


df = pd.read_parquet(train_data_path)
df.set_index("TS", inplace=True)
df.index = pd.to_datetime(df.index)
df.index = df.index.tz_localize("Etc/GMT-1")


site = pvlib.location.Location(
    latitude=38.0234,
    longitude=-1.3025,
    tz="Etc/GMT-1",
)

solpos = site.get_solarposition(
    times=df.index,
)

surface_tilt = 25
surface_azimuth = 180


df = df[["GlobInc", "Tamb", "E_Grid"]]
# df["GlobInc2"] = df["GlobInc"] ** 2
# df["Tamb2"] = df["Tamb"] ** 2
# df["GlobInc_Tamb"] = df["GlobInc"] * df["Tamb"]


# df = df[["GlobHor", "GlobInc", "Tamb", "E_Grid"]]


# df["aoi"] = pvlib.irradiance.aoi(
#     surface_tilt=surface_tilt,
#     surface_azimuth=surface_azimuth,
#     solar_zenith=solpos["apparent_zenith"],
#     solar_azimuth=solpos["azimuth"],
# )

# df["apparent_zenith"] = solpos["apparent_zenith"]
# df["azimuth"] = solpos["azimuth"]
# df["month"] = df.index.month
# df["month_sin"] = np.sin(2 * np.pi * df["month"] / 12)
# df["month_cos"] = np.cos(2 * np.pi * df["month"] / 12)
# df = df.drop(columns=["month"])
# df["GlobInc_Tamb"] = df["GlobInc"] * df["Tamb"]
# df["GlobInc_aoi"] = df["GlobInc"] * df["aoi"]

df_raw = df.copy()
df = df[df["E_Grid"] > 0]

y_column = "E_Grid"
num_features = df.select_dtypes(include=["int64", "float64"]).columns.drop(y_column).tolist()
cat_features = df.select_dtypes(include=["object"]).columns.tolist()

X = df.drop(columns=[y_column])
y = np.log1p(df[y_column])  # Log transform is critical for XGBoost accuracy

X_train, X_val, y_train, y_val = train_test_split(X, y, test_size=0.15, random_state=42)

preprocessor = get_feature_pipeline(num_features=num_features, cat_features=cat_features)


xgb_model = Pipeline(
    steps=[
        ("preprocessor", preprocessor),
        ("regressor", XGBRegressor(n_estimators=1000, learning_rate=0.05, max_depth=6)),
    ]
)

xgb_model.fit(X_train, y_train)

val_preds = xgb_model.predict(X_val)
y_val_actual = np.expm1(y_val)
val_preds_actual = np.expm1(val_preds)
mse = mean_squared_error(y_val_actual, val_preds_actual)
print(f"Validation RMSE: {np.sqrt(mse):.4f}")

# Plotting results
# plt.scatter(y_val_actual, val_preds_actual)
# plt.xlabel("Truth ($)")
# plt.ylabel("Predicted ($)")
# plt.title("XGBoost: Truth vs Predictions")
# plt.show()

# Get the feature names after preprocessing
feature_names = xgb_model.named_steps["preprocessor"].get_feature_names_out()

# Extract the fitted XGBoost model
model = xgb_model.named_steps["regressor"]

# Create a Series for easy plotting
# importances = pd.Series(model.feature_importances_, index=feature_names)
# importances.sort_values().plot(kind="barh", figsize=(10, 6))
# plt.title("XGBoost Feature Importance (Gain)")
# plt.show()


import shap

# Transform the validation data through the pipeline's preprocessor
X_val_transformed = xgb_model.named_steps["preprocessor"].transform(X_val)

# Explain the model's predictions
explainer = shap.TreeExplainer(model)
shap_values = explainer.shap_values(X_val_transformed)

# Plot summary
# shap.summary_plot(shap_values, X_val_transformed, feature_names=feature_names)


from sklearn.inspection import permutation_importance

result = permutation_importance(xgb_model, X_val, y_val, n_repeats=10, random_state=42)

# Plotting
# perm_importances = pd.Series(result.importances_mean, index=X_val.columns)
# perm_importances.sort_values().plot(kind="barh")
# plt.title("Permutation Importance (Validation Set)")
# plt.show()

y = df_raw[y_column]
X = df_raw.drop(columns=[y_column])
y_pred = np.expm1(xgb_model.predict(X))

X_test = X.copy()
X_test.iloc[5100, X_test.columns.get_loc("GlobInc")] = 1500
y_pred_test = np.expm1(xgb_model.predict(X_test))

plt.scatter(X["GlobInc"], y_pred)
plt.scatter(X["GlobInc"], y, alpha=0.5)
plt.xlabel("GlobInc")
plt.ylabel("Predicted E_Grid")
plt.title("Predicted E_Grid vs GlobInc")
plt.show()

plt.scatter(X_test["GlobInc"], y_pred_test)
# plt.scatter(X["GlobInc"], y, alpha=0.5)
plt.xlabel("GlobInc")
plt.ylabel("Predicted E_Grid")
plt.title("Predicted E_Grid vs GlobInc")
plt.show()

# plt.scatter(X["Tamb"], y_pred)
# plt.scatter(X["Tamb"], y, alpha=0.5)
# plt.xlabel("Tamb")
# plt.ylabel("Predicted E_Grid")
# plt.title("Predicted E_Grid vs Tamb")
# plt.show()

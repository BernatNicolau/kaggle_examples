import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from pygam.terms import SplineTerm, TensorTerm
from xgboost import XGBRegressor
from pygam import LinearGAM, s, f, te
from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OrdinalEncoder, StandardScaler
from sklearn.metrics import mean_squared_error
from mpl_toolkits.mplot3d import Axes3D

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
# df.index = df.index.tz_localize("Etc/GMT-1")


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
df = df[df["E_Grid"] < df["E_Grid"].quantile(0.95)]

y_column = "E_Grid"
num_features = df.select_dtypes(include=["int64", "float64"]).columns.drop(y_column).tolist()
cat_features = df.select_dtypes(include=["object"]).columns.tolist()

features = ["GlobInc", "Tamb"]

X = df.drop(columns=[y_column])
y = np.log1p(df[y_column])

X_train, X_val, y_train, y_val = train_test_split(X, y, test_size=0.15, random_state=42)

# 2. DEFINE THE GAM STRUCTURE
# s(0) means a spline on the 1st column (GlobHor), and so on.
# 'n_splines' controls flexibility. 'basis='cp'' is for Circular Periodic (perfect for months).
gam = LinearGAM(
    s(0, constraints="monotonic_inc")  # GlobInc
    + s(1),  # Tamb
    # + te(0, 1)  # Interaction between GlobInc and Tamb
)

# 3. FIT THE MODEL
gam.gridsearch(X_train.values, y_train.values)  # gridsearch finds the best smoothing 'lambda'

# 4. PREDICT & EVALUATE
val_preds = gam.predict(X_val)
y_val_actual = np.expm1(y_val)
val_preds_actual = np.expm1(val_preds)

rmse = np.sqrt(mean_squared_error(y_val_actual, val_preds_actual))
print(f"Validation RMSE: {rmse:.4f}")

# 5. VISUALIZE IMPACT (The "Why")
# This shows the partial dependence plots for each feature
# Filter out the intercept term for plotting
plot_terms = [t for t in gam.terms if not t.isintercept]
fig = plt.figure(figsize=(15, 10))

for i, term in enumerate(plot_terms):
    # --- Case 1: 2D Tensor Interaction (e.g., GlobInc * Tamb) ---
    if isinstance(term, TensorTerm):
        ax = fig.add_subplot(2, 2, i + 1, projection="3d")

        # Generate a 2D grid for the two features in the tensor
        XX = gam.generate_X_grid(term=i, n=50)
        Z, confi = gam.partial_dependence(term=i, X=XX, width=0.95)

        # Reshape for 3D plotting
        # term.feature is a list of indices for tensors, e.g., [0, 1]
        X0 = XX[:, term.feature[0]].reshape(50, 50)
        X1 = XX[:, term.feature[1]].reshape(50, 50)
        Z = Z.reshape(50, 50)

        ax.plot_surface(X0, X1, Z, cmap="viridis", alpha=0.8)
        ax.set_xlabel(features[term.feature[0]])
        ax.set_ylabel(features[term.feature[1]])
        ax.set_zlabel("Partial Dependence")
        ax.set_title(f"Interaction: {features[term.feature[0]]} & {features[term.feature[1]]}")

    # --- Case 2: 1D Splines (e.g., s(month)) ---
    elif isinstance(term, SplineTerm):
        ax = fig.add_subplot(2, 2, i + 1)
        XX = gam.generate_X_grid(term=i)
        pdep, confi = gam.partial_dependence(term=i, X=XX, width=0.95)

        ax.plot(XX[:, term.feature], pdep)
        ax.plot(XX[:, term.feature], confi, c="r", ls="--")
        ax.set_title(f"Spline: {features[term.feature]}")

plt.tight_layout()
plt.show()

y = df_raw[y_column]
X = df_raw.drop(columns=[y_column])
raw_log_pred = gam.predict(X)
y_pred = np.expm1(raw_log_pred)
y_pred = np.where(X["GlobInc"] == 0, 0, np.maximum(0, np.minimum(y_pred, y.max())))

df_final = pd.concat([df_raw, pd.Series(y_pred, index=df_raw.index, name="Predicted_E_Grid")], axis=1)
df_final.to_csv("3_8760\predictions.csv")

X_test = X.copy()
X_test.iloc[5100, X_test.columns.get_loc("GlobInc")] = 1500
X_test.iloc[5100]

X_test.iloc[5124, X_test.columns.get_loc("GlobInc")] = 0
X_test.iloc[5124]
y_pred_test = np.where(X_test["GlobInc"] == 0, 0, np.maximum(0, np.minimum(np.expm1(gam.predict(X_test)), y.max())))

y_pred_test[5100]
y_pred_test[5124]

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
extracted_functions = {}

# Get the number of features the model expects
n_features = len(features)

for i, term in enumerate(gam.terms):
    if term.isintercept:
        continue

    # 1. Generate the grid for the target feature
    res = 1000
    grid_values = np.linspace(X.iloc[:, term.feature].min(), X.iloc[:, term.feature].max(), res)

    # 2. Create a dummy X matrix filled with zeros (or means)
    # Shape will be (1000, 2)
    dummy_X = np.zeros((res, n_features))

    # 3. Fill the specific column for this term with our grid values
    dummy_X[:, term.feature] = grid_values

    # 4. Now call partial_dependence with the correct shape
    pdep = gam.partial_dependence(term=i, X=dummy_X)

    extracted_functions[features[term.feature]] = pd.DataFrame({"input_val": grid_values, "contribution": pdep})

fig, axes = plt.subplots(1, 2, figsize=(12, 5))

for i, (feature_name, table) in enumerate(extracted_functions.items()):
    axes[i].plot(table["input_val"], table["contribution"], color="blue", linewidth=2)
    axes[i].set_title(f"Function: f({feature_name})")
    axes[i].set_xlabel(feature_name)
    axes[i].set_ylabel("Contribution (Log-scale)")
    axes[i].grid(True, alpha=0.3)

plt.tight_layout()
plt.show()

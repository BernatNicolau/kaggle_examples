import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from xgboost import XGBRegressor
from sklearn.model_selection import GridSearchCV
from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OrdinalEncoder, StandardScaler
from sklearn.metrics import mean_squared_error


train_data_path = r"2_houses\train.csv"
test_data_path = r"2_houses\test.csv"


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


df = pd.read_csv(train_data_path)
df = df.drop(columns=["Id"])

y_column = "SalePrice"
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
plt.scatter(y_val_actual, val_preds_actual)
plt.xlabel("Truth ($)")
plt.ylabel("Predicted ($)")
plt.title("XGBoost: Truth vs Predictions")
plt.show()

raw_test_df = pd.read_csv(test_data_path)
test_preds = xgb_model.predict(raw_test_df)
test_preds_actual = np.expm1(test_preds)

results_df = pd.DataFrame(index=raw_test_df["Id"], data={"SalePrice": test_preds_actual})
results_df.to_csv(r"2_houses\houses_predictions_xgboost_finetuning.csv")

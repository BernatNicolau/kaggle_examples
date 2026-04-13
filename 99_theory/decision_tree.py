import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.tree import DecisionTreeRegressor, plot_tree
from sklearn.impute import SimpleImputer

# --- 1. TOY DATA PREPARATION ---
# We will use only 2 numerical features to make it easy to visualize
train_path = r"2_houses\train.csv"
df = pd.read_csv(train_path)

# Let's pick two highly intuitive features
features = ["GrLivArea", "OverallQual"]
X = df[features]
y = df["SalePrice"]
y_log = np.log1p(y)

# Fill missing values simply for this toy example
imputer = SimpleImputer(strategy="median")
X_transformed = imputer.fit_transform(X)

# --- 2. BUILD THE TREE ---
# We set max_depth=3 so the tree doesn't get too big to look at
full_tree = DecisionTreeRegressor(random_state=42)
full_tree.fit(X_transformed, y_log)

pruned_tree = DecisionTreeRegressor(random_state=42, ccp_alpha=0.01)
pruned_tree.fit(X_transformed, y_log)

print(f"Number of nodes in the BIG tree: {full_tree.tree_.node_count}")
print(f"Number of nodes in the PRUNED tree: {pruned_tree.tree_.node_count}")


# --- 3. VISUALIZE THE LOGIC ---
plt.figure(figsize=(20, 10))
plot_tree(pruned_tree, feature_names=features, filled=True, rounded=True, fontsize=12)
plt.title("Decision Tree Logic: How it decides House Prices")
plt.show()

# --- 4. MAKE A 'MANUAL' PREDICTION ---
# Let's predict a house with 2000 sqft and Quality of 8
test_house = np.array([[2000, 8]])
prediction = pruned_tree.predict(test_house)
prediction = np.expm1(prediction)  # Convert back from log scale
print(f"Predicted Price for 2000sqft, Qual 8: ${prediction[0]:,.2f}")

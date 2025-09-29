# supply_chain_xgboost.py
# Optimized for XGBoost >=2.0 and scikit-learn <0.22

import os
import joblib
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_squared_error, r2_score, mean_absolute_error
import xgboost as xgb
import matplotlib.pyplot as plt

RANDOM_STATE = 42
CSV_PATH = "D:\\supply_chain_optimization\\supply_chain_data.csv"   # <- change if needed

# -------------------------
# 1. Load dataset
# -------------------------
df = pd.read_csv(CSV_PATH)
print("Dataset shape:", df.shape)
print("Columns:", list(df.columns))

TARGET = "Costs"
if TARGET not in df.columns:
    raise ValueError(f"Target column '{TARGET}' not found. Available: {df.columns.tolist()}")

# -------------------------
# 2. Basic cleaning
# -------------------------
print("\nMissing values per column:\n", df.isna().sum())

num_cols = df.select_dtypes(include=[np.number]).columns.tolist()
cat_cols = df.select_dtypes(include=['object', 'category']).columns.tolist()

df[TARGET] = pd.to_numeric(df[TARGET], errors='coerce')

for c in num_cols:
    if df[c].isna().any():
        df[c] = df[c].fillna(df[c].median())

for c in cat_cols:
    if df[c].isna().any():
        df[c] = df[c].fillna(df[c].mode().iloc[0])

print("\nMissing values after imputation:\n", df.isna().sum().sum())

# -------------------------
# 3. Encoding
# -------------------------
for idc in ["SKU", "Product ID", "ID"]:
    if idc in df.columns:
        print(f"Dropping identifier column: {idc}")
        df = df.drop(columns=[idc])

cat_cols = df.select_dtypes(include=['object', 'category']).columns.tolist()
print("Categorical columns to encode:", cat_cols)

df_encoded = pd.get_dummies(df, columns=cat_cols, drop_first=True)
print("Shape after encoding:", df_encoded.shape)

# -------------------------
# 4. Train/test split
# -------------------------
X = df_encoded.drop(columns=[TARGET])
y = df_encoded[TARGET]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=RANDOM_STATE
)
print(f"\nTrain shape: {X_train.shape}, Test shape: {X_test.shape}")

# -------------------------
# 5. Train XGBoost regressor
# -------------------------
model = xgb.XGBRegressor(
    n_estimators=1000,
    learning_rate=0.05,
    max_depth=6,
    subsample=0.8,
    colsample_bytree=0.8,
    tree_method="hist",
    random_state=RANDOM_STATE,
    verbosity=0,
    eval_metric="rmse"   # ✅ moved here for XGBoost >=2.0
)

eval_set = [(X_test, y_test)]
model.fit(X_train, y_train, eval_set=eval_set, verbose=False)

# Best iteration detection
evals_result = model.evals_result()
rmse_values = evals_result['validation_0']['rmse']
best_iteration = np.argmin(rmse_values)
print(f"Best iteration: {best_iteration}, Best RMSE: {rmse_values[best_iteration]:.3f}")

# Retrain with optimal trees
model = xgb.XGBRegressor(
    n_estimators=best_iteration + 1,
    learning_rate=0.05,
    max_depth=6,
    subsample=0.8,
    colsample_bytree=0.8,
    tree_method="hist",
    random_state=RANDOM_STATE,
    verbosity=0,
    eval_metric="rmse"
)
model.fit(X_train, y_train)

# -------------------------
# 6. Predictions & evaluation
# -------------------------
y_pred = model.predict(X_test)

# ✅ Manual RMSE (works for all sklearn versions)
rmse = np.sqrt(mean_squared_error(y_test, y_pred))
mae = mean_absolute_error(y_test, y_pred)
r2 = r2_score(y_test, y_pred)

print("\nEvaluation on test set:")
print(f"RMSE: {rmse:.3f}")
print(f"MAE:  {mae:.3f}")
print(f"R²:   {r2:.3f}")

# -------------------------
# 7. Feature importance
# -------------------------
plt.figure(figsize=(8, 10))
xgb.plot_importance(model, importance_type="gain", max_num_features=25, xlabel="Gain")
plt.title("XGBoost Feature Importance (gain) - top 25")
plt.tight_layout()
plt.show()

importance_dict = model.get_booster().get_score(importance_type="gain")
imp_df = pd.DataFrame([{"feature": k, "gain": v} for k, v in importance_dict.items()]) \
    .sort_values("gain", ascending=False).reset_index(drop=True)

print("\nTop features by gain:")
print(imp_df.head(15).to_string(index=False))

# -------------------------
# 8. Save model
# -------------------------
MODEL_PATH = "xgb_supply_chain_costs.joblib"
joblib.dump(model, MODEL_PATH)
print(f"\nModel saved to: {MODEL_PATH}")

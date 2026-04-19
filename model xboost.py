# -*- coding: utf-8 -*-
"""
Created on Tue Mar  3 08:50:44 2026

@author: yulia
"""


import matplotlib.pyplot as plt
import pandas as pd
import numpy as np
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from xgboost import XGBRegressor
from sklearn.multioutput import  MultiOutputRegressor
from sklearn.model_selection import train_test_split, GridSearchCV, RepeatedKFold
from sklearn.metrics import r2_score, mean_squared_error, mean_absolute_error
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.preprocessing import StandardScaler
from sklearn.inspection import PartialDependenceDisplay
import shap

df = pd.read_excel(r"C:\Users\yulia\Desktop\Model hydrochar\Hydrochar_EC.xlsx")

# Define outputs
output_cols = ["EC","H","C"]

# Eliminate the raws without the output parameters
df = df.dropna(subset=output_cols)

# Starting inputs
original_input_cols = [
    "N_LB","Ash_LB","S_LB",
    "N_SS","Ash_SS","S_SS",
    "C_LB","H_LB","O_LB","C_SS","H_SS","O_SS",
    "Cellulose","Hemicellulose","Lignin",
    "SS_ratio","T (°C)","RT (min)"
]


# Define the type of feedstock by creating an extra column where all of them are identigieng as mix
# Then, columns with a SS_ratio = 0 are renamed as LB and columns with a LB_ratio = 0 are renamed as LB
df["type"] = "mix"
df.loc[df["SS_ratio"] == 0, "type"] = "LB"
df.loc[df["LB_ratio"] == 0, "type"] = "SS"

# Fill missing values 
class SimpleDataFrameImputer(BaseEstimator, TransformerMixin):
    def __init__(self, strategy="median"):
        self.strategy = strategy
        self.imputer = SimpleImputer(strategy=self.strategy)
        self.columns = None
        
    def fit(self, X, y=None):
        self.columns = X.columns
        self.imputer.fit(X)
        return self
    
    def transform(self, X):
        X_imputed = self.imputer.transform(X)
        return pd.DataFrame(X_imputed, columns=self.columns)

# Normalization of input data 
class UltimateAnalysisNormalizer(BaseEstimator, TransformerMixin):
    def __init__(self, groups):
        self.groups = groups

    def fit(self, X, y=None):
        return self

    def transform(self, X):
        X = X.copy()
        for cols in self.groups.values():
            row_sum = X[cols].sum(axis=1)
            X[cols] = X[cols].div(row_sum, axis=0).mul(100)
        return X  

# Ratios calculation
class RatioCalculator(BaseEstimator, TransformerMixin):
    def __init__(self, ratios):
        self.ratios = ratios

    def fit(self, X, y=None):
        return self

    def transform(self, X):
        X = X.copy()
        for col, (num, den, factor) in self.ratios.items():
            X[col] = factor * X[num] / X[den]
        return X

# Final inputs used in the model
class FeatureSelector(BaseEstimator, TransformerMixin):
    def __init__(self, final_inputs):
        self.final_inputs = final_inputs

    def fit(self, X, y=None):
        return self

    def transform(self, X):
        X = X.copy()
        return X[self.final_inputs]

# Groups for each class
groups = {
    "SS": ["C_SS","H_SS","N_SS","O_SS","S_SS","Ash_SS"],
    "LB": ["C_LB","H_LB","N_LB","O_LB","S_LB","Ash_LB"]
}

ratios = {
    "H/C_SS": ("H_SS", "C_SS", 12),
    "O/C_SS": ("O_SS", "C_SS", 12/16),
    "H/C_LB": ("H_LB", "C_LB", 12),
    "O/C_LB": ("O_LB", "C_LB", 12/16)
}

final_inputs = [
    "N_LB","Ash_LB","S_LB",
    "N_SS","Ash_SS","S_SS",
    "Cellulose","Hemicellulose","Lignin",
    "SS_ratio","T (°C)","RT (min)",
    "H/C_SS","O_SS",
    "H/C_LB","O_LB"
]

# Input and output matrix definition
X = df[original_input_cols].copy()
Y = df[output_cols].copy()

# Split the dataset into train=90% and test=10%. Stratify allows a balance distribution between  SS, LB and mix data in the test and train set 
X_train, X_test, Y_train, Y_test = train_test_split(
    X, Y, test_size=0.1, random_state=42,  stratify=df["type"]
)

xgb = XGBRegressor(
    objective="reg:squarederror",
    random_state=42,
    n_jobs=-1,
    tree_method="hist"   
)

#Pipeline: Data - Imputer - Normalization -  Ratios - Final inputs selection - Scaler - Algorithm selection - ramdon forest
pipeline = Pipeline([
    ("imputer", SimpleDataFrameImputer(strategy="median")),  
    ("normalizer", UltimateAnalysisNormalizer(groups)),       
    ("ratios", RatioCalculator(ratios)),                
    ("features", FeatureSelector(final_inputs)),             
    ("scaler", StandardScaler()),
   
    ("model", MultiOutputRegressor(xgb))
])


param_grid = {
    "model__estimator__n_estimators": [300, 600],
    "model__estimator__max_depth": [3, 6, 10],
    "model__estimator__learning_rate": [0.01, 0.05, 0.1],
    "model__estimator__subsample": [0.7, 1.0],
    "model__estimator__colsample_bytree": [0.7, 1.0]
}

# Cross-Validation: data is divided in 5 folds - the process is repeated 10 times using different data mixtures
cv = RepeatedKFold(n_splits=5, n_repeats=10, random_state=42)

# Model configuration
grid = GridSearchCV(
    pipeline,
    param_grid=param_grid,
    cv=cv,
    scoring="r2",
    n_jobs=-1,
    verbose=1
)

# Training the model
grid.fit(X_train, Y_train)

# best_model now contains the best-performing model found during GridSearch
best_model = grid.best_estimator_

## Model Evaluation 
# Predictions made by the best pipeline
Y_train_pred = best_model.predict(X_train)
Y_test_pred = best_model.predict(X_test)

# Convert to DataFrame 
Y_train_pred = pd.DataFrame(Y_train_pred, columns=output_cols)
Y_test_pred = pd.DataFrame(Y_test_pred, columns=output_cols)

# Ground truth 
Y_train_actual = Y_train.copy()
Y_test_actual = Y_test.copy()

print("---- Individual metrics ----")
for col in output_cols:
    r2 = r2_score(Y_test_actual[col], Y_test_pred[col])
    rmse = np.sqrt(mean_squared_error(Y_test_actual[col], Y_test_pred[col]))
    mae = mean_absolute_error(Y_test_actual[col], Y_test_pred[col])
    
    print(f"{col} → R2: {r2:.3f} | RMSE: {rmse:.3f} | MAE: {mae:.3f}")

print("\n---- Global metrics ----")
r2_global = r2_score(Y_test_actual, Y_test_pred, multioutput="uniform_average")
rmse_global = np.sqrt(mean_squared_error(Y_test_actual, Y_test_pred))
mae_global = mean_absolute_error(Y_test_actual, Y_test_pred)

print(f"R2_global: {r2_global:.3f}")
print(f"RMSE_global: {rmse_global:.3f}")
print(f"MAE_global: {mae_global:.3f}")

# Individul plots analysis 
for col in output_cols:
    r2_train = r2_score(Y_train_actual[col], Y_train_pred[col])
    rmse_train = np.sqrt(mean_squared_error(Y_train_actual[col], Y_train_pred[col]))

    r2_test = r2_score(Y_test_actual[col], Y_test_pred[col])
    rmse_test = np.sqrt(mean_squared_error(Y_test_actual[col], Y_test_pred[col]))

    plt.figure(figsize=(6,6))

    lims = [
        min(Y_train_actual[col].min(), Y_test_actual[col].min()),
        max(Y_train_actual[col].max(), Y_test_actual[col].max())
    ]

    plt.scatter(Y_train_actual[col], Y_train_pred[col],
                facecolors='none', edgecolor="blue", alpha=0.7,s=80, label="Train")

    plt.scatter(Y_test_actual[col], Y_test_pred[col],
                facecolors='none', edgecolor="red", alpha=0.7,s=80, label="Test")

    plt.plot(lims, lims, 'k--', linewidth=2, label="Bisector")

    plt.text(
        0.05, 0.95,
        f"Train: R²={r2_train:.3f}, RMSE={rmse_train:.2f}\n"
        f"Test: R²={r2_test:.3f}, RMSE={rmse_test:.2f}",
        transform=plt.gca().transAxes,
        verticalalignment='top',
        bbox=dict(boxstyle="round", facecolor="white", alpha=0.8)
    )

    plt.xlabel(f"Actual {col}")
    plt.ylabel(f"Predicted {col}")
    plt.title(f"Predicted vs Actual ({col})")
    plt.legend()
    plt.tight_layout()
    plt.show()
    
# Global model
scaler = StandardScaler()

Y_train_scaled = scaler.fit_transform(Y_train_actual)
Y_train_pred_scaled = scaler.transform(Y_train_pred)

Y_test_scaled = scaler.transform(Y_test_actual)
Y_test_pred_scaled = scaler.transform(Y_test_pred)

# Flatten
y_train_real = Y_train_scaled.flatten()
y_train_pred = Y_train_pred_scaled.flatten()

y_test_real = Y_test_scaled.flatten()
y_test_pred = Y_test_pred_scaled.flatten()

# Plot
plt.figure(figsize=(6,6))

lims = [
    min(y_train_real.min(), y_test_real.min()),
    max(y_train_real.max(), y_test_real.max())
]

plt.scatter(y_train_real, y_train_pred, edgecolor="blue", facecolors="none",alpha=0.5, label="Train")
plt.scatter(y_test_real, y_test_pred, edgecolor="red", facecolors="none", alpha=0.5, label="Test")
plt.plot(lims, lims, 'k--', linewidth=2)

plt.xlabel("Actual")
plt.ylabel("Predicted")
plt.title("Global Model Performance")
plt.text(
    0.05, 0.95,
    f"Global R² = {r2_global:.3f}\nRMSE = {rmse_global:.2f}\nMAE = {mae_global:.2f}",
    transform=plt.gca().transAxes,
    fontsize=12,
    verticalalignment='top',
    bbox=dict(boxstyle="round", facecolor="white", alpha=0.8)
)
plt.legend()
plt.tight_layout()
plt.show()


# residual analysis
# Residual > 0 → model underpredicted
# Residual < 0 → model overpredicted
# Residual = 0 → perfect prediction
Y_train_actual = Y_train_actual.reset_index(drop=True)
Y_test_actual = Y_test_actual.reset_index(drop=True)
Y_train_pred = Y_train_pred.reset_index(drop=True)
Y_test_pred = Y_test_pred.reset_index(drop=True)

for col in output_cols:
    residuals_train = Y_train_actual[col] - Y_train_pred[col]
    residuals_test = Y_test_actual[col] - Y_test_pred[col]

    y_min = min(residuals_train.min(), residuals_test.min())
    y_max = max(residuals_train.max(), residuals_test.max())

    plt.figure(figsize=(6,4))

    plt.scatter(Y_train_pred[col].values, residuals_train.values,
                facecolors='none', edgecolor='blue', s=60, label="Train")
    
    plt.scatter(Y_test_pred[col].values, residuals_test.values,
                facecolors='none', edgecolor='red', s=60, label="Test")

    plt.axhline(0, color='black', linewidth=1, linestyle='--')

    plt.xlabel(f"Predicted {col}")
    plt.ylabel("Residuals")
    plt.title(f"Residuals vs Predicted ({col})")

    plt.ylim(y_min - 0.5, y_max + 0.5)
    plt.legend()
    plt.tight_layout()
    plt.show()

# Feature importance analysis revealed which parameters govern - Global
importances = np.mean(
    [est.feature_importances_
     for est in best_model.named_steps["model"].estimators_],
    axis=0
)

importance_df = pd.DataFrame({
    "Feature": final_inputs,
    "Importance": importances
}).sort_values("Importance", ascending=False)

print("\nGlobal feature importance:")
print(importance_df.head(10))

plt.figure(figsize=(6,5))
plt.barh(
    importance_df["Feature"][:15][::-1],
    importance_df["Importance"][:15][::-1]
)
plt.xlabel("Importance")
plt.title("Global Feature Importance")
plt.tight_layout()
plt.show()

# Feature importance per Output
importance_all = []

for i, col in enumerate(output_cols):
    model_i = best_model.named_steps["model"].estimators_[i]
    
    df_temp = pd.DataFrame({
        "Feature": final_inputs,
        "Importance": model_i.feature_importances_,
        "Output": col
    })
    
    importance_all.append(df_temp)

importance_all = pd.concat(importance_all)

# Pivot table (MUY útil)
pivot_df = importance_all.pivot(index="Feature", columns="Output", values="Importance")

print(pivot_df.head())

pivot_df.plot(kind="bar", figsize=(10,6))
plt.title("Feature Importance per Output")
plt.ylabel("Importance")
plt.tight_layout()
plt.show()

# Feature importance per Output - Summary

for i, col in enumerate(output_cols):
    model_i = best_model.named_steps["model"].estimators_[i]
    importances = model_i.feature_importances_

    importance_df = pd.DataFrame({
        "Feature": final_inputs,
        "Importance": importances
    }).sort_values("Importance", ascending=False)

    print(f"\nTop features for {col}:")
    print(importance_df.head(10))

    # Plot
    plt.figure(figsize=(6,4))
    plt.barh(
        importance_df["Feature"][:10][::-1],
        importance_df["Importance"][:10][::-1]
    )
    plt.title(f"Feature Importance ({col})")
    plt.xlabel("Importance")
    plt.tight_layout()
    plt.show()
    
# Partial Dependence Plot (PDP)
# what happens to Y when X increases
features = ["Lignin", "N_SS", "Hemicellulose"]

fig, ax = plt.subplots(1, 3, figsize=(18,5))

for i, feature in enumerate(features):
    PartialDependenceDisplay.from_estimator(
        best_model,
        X_test,
        features=[feature],
        target=0,   #  0=EC, 1=H, 2=C
        kind="average",
        ax=ax[i]
    )

    ax[i].set_title(f"PDP of EC vs {feature}")
    ax[i].set_ylabel("EC")

plt.tight_layout()
plt.show()


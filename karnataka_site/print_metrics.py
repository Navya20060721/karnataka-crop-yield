"""Prints MAE, MSE, RMSE, R2, MAPE for both models (districts held out, 5-fold).
Run:  python print_metrics.py"""
import numpy as np
from sklearn.model_selection import GroupKFold, cross_val_predict
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
import app

df, features, use_weather = app.load_data()
numeric = [c for c in features if c not in app.CATEGORICAL]
X, y = df[features], df["Yield"]
print("Rows:", len(df), "| Weather used:", use_weather, "| Features:", features)
models = {
    "Linear Regression": app.make_pipeline(app.LinearRegression(), numeric),
    "Random Forest": app.make_pipeline(
        app.RandomForestRegressor(n_estimators=200, min_samples_leaf=2, random_state=42, n_jobs=1), numeric),
}
print(f"{'Model':20s}{'MAE':>8s}{'MSE':>8s}{'RMSE':>8s}{'R2':>8s}{'MAPE%':>8s}")
for name, m in models.items():
    p = cross_val_predict(m, X, y, groups=df["District"], cv=GroupKFold(n_splits=5))
    mse = mean_squared_error(y, p)
    mape = float(np.mean(np.abs((y - p) / y)) * 100)
    print(f"{name:20s}{mean_absolute_error(y,p):8.3f}{mse:8.3f}{mse**0.5:8.3f}{r2_score(y,p):8.3f}{mape:8.1f}")

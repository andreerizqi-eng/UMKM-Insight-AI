import numpy as np
import pandas as pd
import plotly.graph_objects as go
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error
from xgboost import XGBRegressor


def calculate_wape(y_true, y_pred) -> float:
    """Weighted Absolute Percentage Error (WAPE) dalam persen."""
    y_true = np.array(y_true, dtype=float)
    y_pred = np.array(y_pred, dtype=float)
    denom = np.sum(np.abs(y_true))
    if denom == 0:
        return 0.0
    return float((np.sum(np.abs(y_true - y_pred)) / denom) * 100)


def build_time_features(df: pd.DataFrame) -> pd.DataFrame:
    """Membuat fitur waktu dan lag features untuk model ML."""
    data = df.copy()
    data["day_of_week"] = data["date"].dt.dayofweek
    data["day_of_month"] = data["date"].dt.day
    data["month"] = data["date"].dt.month
    data["lag_1"] = data["revenue"].shift(1)
    data["lag_7"] = data["revenue"].shift(7)
    data["rolling_mean_7"] = data["revenue"].shift(1).rolling(window=7, min_periods=1).mean()
    data = data.bfill().fillna(0)
    return data


def run_forecasting(ts_df: pd.DataFrame, horizon_days: int = 14) -> dict:
    """
    Melatih dan membandingkan Moving Average, Random Forest, dan XGBoost
    menggunakan Time-Based Split (80% train / 20% test).
    """
    if ts_df.empty or "date" not in ts_df.columns or "revenue" not in ts_df.columns:
        return {"error": "Kolom tanggal atau pendapatan tidak tersedia."}

    # Agregasi ke level harian & isi tanggal kosong dengan 0
    daily = (
        ts_df.set_index("date")["revenue"]
        .resample("D")
        .sum()
        .reset_index()
    )
    daily.columns = ["date", "revenue"]

    if len(daily) < 30:
        return {
            "error": (
                f"Data historis hanya {len(daily)} hari. "
                "Minimal diperlukan 30 hari data untuk peramalan yang andal."
            )
        }

    feat_df = build_time_features(daily)
    feature_cols = ["day_of_week", "day_of_month", "month", "lag_1", "lag_7", "rolling_mean_7"]

    # Time-Based Split (tanpa shuffle)
    split_idx = int(len(feat_df) * 0.8)
    train_df = feat_df.iloc[:split_idx].copy()
    test_df = feat_df.iloc[split_idx:].copy()

    X_train, y_train = train_df[feature_cols], train_df["revenue"]
    X_test, y_test = test_df[feature_cols], test_df["revenue"]

    # 1. Baseline: Moving Average (7 hari)
    ma_pred = test_df["rolling_mean_7"].values

    # 2. Random Forest Regressor
    rf_model = RandomForestRegressor(n_estimators=100, random_state=42, n_jobs=-1)
    rf_model.fit(X_train, y_train)
    rf_pred = np.clip(rf_model.predict(X_test), 0, None)

    # 3. XGBoost Regressor
    xgb_model = XGBRegressor(
        n_estimators=100, learning_rate=0.05, max_depth=4, random_state=42, verbosity=0
    )
    xgb_model.fit(X_train, y_train)
    xgb_pred = np.clip(xgb_model.predict(X_test), 0, None)

    # Evaluasi metrik
    results = {
        "Moving Average": ma_pred,
        "Random Forest": rf_pred,
        "XGBoost": xgb_pred,
    }
    models = {
        "Random Forest": rf_model,
        "XGBoost": xgb_model,
    }

    metrics_rows = []
    for name, preds in results.items():
        mae = mean_absolute_error(y_test, preds)
        rmse = np.sqrt(mean_squared_error(y_test, preds))
        wape = calculate_wape(y_test, preds)
        metrics_rows.append({
            "Model": name,
            "MAE (Rp)": round(mae, 0),
            "RMSE (Rp)": round(rmse, 0),
            "WAPE (%)": round(wape, 2),
        })

    metrics_df = pd.DataFrame(metrics_rows).sort_values(by="WAPE (%)").reset_index(drop=True)
    best_model_name = metrics_df.iloc[0]["Model"]
    best_wape = float(metrics_df.iloc[0]["WAPE (%)"])

    # Prediksi masa depan (horizon_days ke depan) secara rekursif
    history_rev = list(daily["revenue"].values)
    last_date = daily["date"].max()
    future_dates = pd.date_range(start=last_date + pd.Timedelta(days=1), periods=horizon_days, freq="D")
    future_preds = []

    if best_model_name in models:
        best_model = models[best_model_name]
        for f_date in future_dates:
            lag_1 = history_rev[-1]
            lag_7 = history_rev[-7] if len(history_rev) >= 7 else history_rev[0]
            roll_7 = float(np.mean(history_rev[-7:]))
            X_future = pd.DataFrame([{
                "day_of_week": f_date.dayofweek,
                "day_of_month": f_date.day,
                "month": f_date.month,
                "lag_1": lag_1,
                "lag_7": lag_7,
                "rolling_mean_7": roll_7,
            }])
            pred_val = float(max(0, best_model.predict(X_future)[0]))
            future_preds.append(pred_val)
            history_rev.append(pred_val)
    else:
        # Moving Average fallback
        avg_val = float(np.mean(history_rev[-7:]))
        future_preds = [avg_val] * horizon_days

    future_df = pd.DataFrame({
        "Tanggal": future_dates,
        "Prediksi Pendapatan": [round(v, 0) for v in future_preds],
    })

    # Grafik evaluasi + proyeksi
    fig = go.Figure()
    recent_actual = test_df.copy()
    fig.add_trace(go.Scatter(
        x=recent_actual["date"],
        y=recent_actual["revenue"],
        mode="lines",
        name="Aktual (Test Set)",
        line=dict(color="#1B365D", width=2),
    ))
    fig.add_trace(go.Scatter(
        x=recent_actual["date"],
        y=results[best_model_name],
        mode="lines",
        name=f"Prediksi Test ({best_model_name})",
        line=dict(color="#2C5E8A", width=2, dash="dot"),
    ))
    fig.add_trace(go.Scatter(
        x=future_df["Tanggal"],
        y=future_df["Prediksi Pendapatan"],
        mode="lines+markers",
        name=f"Proyeksi {horizon_days} Hari Ke Depan",
        line=dict(color="#E11D48", width=2.5),
        marker=dict(size=5),
    ))
    fig.update_layout(
        title=f"Evaluasi & Proyeksi Penjualan ({best_model_name})",
        xaxis_title="Tanggal",
        yaxis_title="Pendapatan Harian (Rp)",
        yaxis_tickprefix="Rp ",
        yaxis_tickformat=",.0f",
        hovermode="x unified",
        plot_bgcolor="white",
        margin=dict(l=20, r=20, t=50, b=20),
    )

    return {
        "error": None,
        "metrics_df": metrics_df,
        "best_model": best_model_name,
        "best_wape": best_wape,
        "future_df": future_df,
        "fig": fig,
    }
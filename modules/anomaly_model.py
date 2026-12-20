import pandas as pd
import plotly.graph_objects as go
from sklearn.ensemble import IsolationForest


def detect_transaction_anomalies(df: pd.DataFrame, contamination: float = 0.02) -> dict:
    """
    Mendeteksi transaksi dengan nilai Total Pembayaran ekstrem menggunakan Isolation Forest.
    """
    if df.empty or "revenue" not in df.columns:
        return {"error": "Kolom pendapatan tidak tersedia."}

    work_df = df.copy()
    model = IsolationForest(contamination=contamination, random_state=42)
    preds = model.fit_predict(work_df[["revenue"]])
    scores = model.decision_function(work_df[["revenue"]])

    work_df["anomaly_flag"] = preds
    work_df["anomaly_score"] = scores.round(4)

    anomalies_df = work_df[work_df["anomaly_flag"] == -1].copy()
    anomalies_df = anomalies_df.sort_values(by="revenue", ascending=False).reset_index(drop=True)

    # Buat scatter plot transaksi normal vs anomali
    fig = go.Figure()
    normal_df = work_df[work_df["anomaly_flag"] == 1]

    x_col = "date" if "date" in work_df.columns and work_df["date"].notna().any() else None
    x_normal = normal_df[x_col] if x_col else normal_df.index
    x_anom = anomalies_df[x_col] if x_col else anomalies_df.index

    fig.add_trace(go.Scatter(
        x=x_normal,
        y=normal_df["revenue"],
        mode="markers",
        name="Transaksi Normal",
        marker=dict(color="#3B82F6", size=4, opacity=0.4),
    ))
    fig.add_trace(go.Scatter(
        x=x_anom,
        y=anomalies_df["revenue"],
        mode="markers",
        name="Anomali Terdeteksi",
        marker=dict(color="#DC2626", size=7, symbol="diamond"),
    ))
    fig.update_layout(
        title="Deteksi Anomali Nilai Transaksi (Isolation Forest)",
        xaxis_title="Tanggal Transaksi" if x_col else "Indeks Transaksi",
        yaxis_title="Total Pembayaran (Rp)",
        yaxis_tickprefix="Rp ",
        yaxis_tickformat=",.0f",
        plot_bgcolor="white",
        margin=dict(l=20, r=20, t=50, b=20),
    )

    display_cols = [
        c for c in ["order_id", "date", "category", "qty", "revenue", "payment_method", "province", "anomaly_score"]
        if c in anomalies_df.columns
    ]

    return {
        "error": None,
        "total_anomalies": int(len(anomalies_df)),
        "anomaly_pct": round((len(anomalies_df) / max(len(work_df), 1)) * 100, 2),
        "max_anomaly_value": float(anomalies_df["revenue"].max()) if not anomalies_df.empty else 0.0,
        "anomalies_table": anomalies_df[display_cols],
        "fig": fig,
    }
import pandas as pd
import plotly.express as px
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
from sklearn.preprocessing import StandardScaler


def run_rfm_clustering(df: pd.DataFrame, n_clusters: int = 4) -> dict:
    """Menjalankan segmentasi pelanggan RFM (Recency, Frequency, Monetary) + K-Means."""
    required = ["customer_id", "date", "revenue"]
    if not all(c in df.columns for c in required):
        return {"error": "Kolom customer_id, date, atau revenue tidak lengkap."}

    work_df = df.dropna(subset=["customer_id", "date"]).copy()
    if work_df["customer_id"].nunique() < n_clusters + 1:
        return {"error": "Jumlah pelanggan unik terlalu sedikit untuk clustering."}

    snapshot_date = work_df["date"].max() + pd.Timedelta(days=1)

    rfm = (
        work_df.groupby("customer_id")
        .agg(
            Recency=("date", lambda x: (snapshot_date - x.max()).days),
            Frequency=("order_id", "nunique") if "order_id" in work_df.columns else ("date", "count"),
            Monetary=("revenue", "sum"),
        )
        .reset_index()
    )

    # Normalisasi sebelum K-Means
    scaler = StandardScaler()
    rfm_scaled = scaler.fit_transform(rfm[["Recency", "Frequency", "Monetary"]])

    kmeans = KMeans(n_clusters=n_clusters, random_state=42, n_init=10)
    rfm["Cluster"] = kmeans.fit_predict(rfm_scaled)

    sil_score = float(silhouette_score(rfm_scaled, rfm["Cluster"]))

    # Beri label bisnis berdasarkan rata-rata Monetary tiap klaster
    cluster_order = (
        rfm.groupby("Cluster")["Monetary"]
        .mean()
        .sort_values(ascending=False)
        .index.tolist()
    )
    label_names = ["High Value", "Loyal", "Potential", "At Risk / Low"]
    label_map = {
        c: label_names[i] if i < len(label_names) else f"Segment {i+1}"
        for i, c in enumerate(cluster_order)
    }
    rfm["Segmen"] = rfm["Cluster"].map(label_map)

    summary = (
        rfm.groupby("Segmen")
        .agg(
            Jumlah_Pelanggan=("customer_id", "count"),
            Rata_Recency_Hari=("Recency", "mean"),
            Rata_Frequency=("Frequency", "mean"),
            Rata_Monetary=("Monetary", "mean"),
        )
        .round(1)
        .reset_index()
    )

    fig = px.scatter(
        rfm,
        x="Recency",
        y="Monetary",
        size="Frequency",
        color="Segmen",
        hover_data=["customer_id", "Recency", "Frequency", "Monetary"],
        title="Sebaran Segmen Pelanggan (RFM + K-Means)",
        labels={"Recency": "Recency (Hari Sejak Transaksi Terakhir)", "Monetary": "Total Belanja (Rp)"},
    )
    fig.update_layout(plot_bgcolor="white", margin=dict(l=20, r=20, t=50, b=20))

    return {
        "error": None,
        "rfm_table": rfm,
        "summary": summary,
        "silhouette_score": round(sil_score, 3),
        "fig": fig,
    }
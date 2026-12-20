import os
import streamlit as st
from modules.anomaly_model import detect_transaction_anomalies
from modules.data_loader import get_data_quality_report, load_data
from modules.data_preprocessing import get_default_mapping, preprocess_data
from modules.forecasting_model import run_forecasting
from modules.insight_generator import generate_business_insights
from modules.report_generator import generate_pdf_report
from modules.rfm_model import run_rfm_clustering
from modules.sales_analysis import (
    calculate_kpis,
    format_rupiah,
    get_product_performance,
    plot_payment_distribution,
    plot_province_distribution,
    plot_revenue_trend,
    plot_top_products,
)

st.set_page_config(
    page_title="UMKM Insight AI",
    page_icon=":material/analytics:",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown("""
<style>
    /* Membuat setiap KPI metric terlihat seperti Card modern */
    [data-testid="stMetric"] {
        background-color: #FFFFFF;
        border: 1px solid #E2E8F0;
        border-radius: 12px;
        padding: 16px 20px;
        box-shadow: 0 1px 3px rgba(0, 0, 0, 0.05);
    }
    [data-testid="stMetricLabel"] {
        font-size: 0.9rem;
        color: #64748B;
        font-weight: 600;
    }
    [data-testid="stMetricValue"] {
        font-size: 1.6rem;
        color: #1B365D;
        font-weight: 700;
    }

    /* Merapikan garis tab aktif */
    .stTabs [data-baseweb="tab-list"] {
        gap: 8px;
    }
    .stTabs [data-baseweb="tab"] {
        padding: 8px 16px;
        border-radius: 8px 8px 0 0;
        font-weight: 600;
    }

    /* === PERAPIAN SIDEBAR === */
    [data-testid="stSidebar"] {
        background-color: #FFFFFF;
        border-right: 1px solid #E2E8F0;
    }
    [data-testid="stSidebar"] .block-container {
        padding-top: 1.5rem;
        padding-left: 1.2rem;
        padding-right: 1.2rem;
    }
    /* Kecilkan & rapikan ukuran judul bagian sidebar */
    [data-testid="stSidebar"] h2 {
        font-size: 0.95rem !important;
        text-transform: uppercase;
        letter-spacing: 0.05em;
        color: #1B365D;
        margin-top: 0.5rem;
        margin-bottom: 0.6rem;
    }
    /* Rapikan kotak file uploader */
    [data-testid="stFileUploader"] section {
        padding: 0.75rem;
        border-radius: 10px;
        border: 1px dashed #CBD5E1;
        background-color: #F8FAFC;
    }
    /* Rapikan expander pemetaan kolom */
    [data-testid="stSidebar"] [data-testid="stExpander"] {
        border: 1px solid #E2E8F0;
        border-radius: 10px;
        background-color: #F8FAFC;
    }
</style>
""", unsafe_allow_html=True)

st.title(":material/analytics: UMKM Insight AI")
st.caption("Platform Business Intelligence & Predictive Analytics Berbasis AI untuk UMKM Indonesia")

# ==================== SIDEBAR: SUMBER DATA ====================
with st.sidebar:
    st.markdown("### :material/analytics: UMKM Insight AI")
    st.caption("Panel Kontrol Analitik & AI")
    st.divider()

    st.header("1. Sumber Data")
    data_source = st.radio(
        "Pilih sumber dataset:",
        ["Sample Dataset", "Upload File Sendiri"],
        label_visibility="collapsed",
    )

    raw_df = None
    if data_source == "Sample Dataset":
        sample_path = os.path.join("data", "all_months_clean.csv")
        if os.path.exists(sample_path):
            raw_df = load_data(sample_path)
            st.caption("Aktif: `all_months_clean.csv`")
        else:
            st.error("File `data/all_months_clean.csv` tidak ditemukan.")
    else:
        uploaded_file = st.file_uploader(
            "Unggah CSV / Excel (.xlsx)",
            type=["csv", "xlsx", "xls"],
        )
        if uploaded_file is not None:
            raw_df = load_data(uploaded_file)

    if raw_df is None:
        st.info("Unggah file untuk memulai.")
        st.stop()

    st.divider()

    # ==================== SIDEBAR: PENGATURAN ANALISIS ====================
    st.header("2. Pengaturan Analisis")
    filter_completed = st.toggle("Filter hanya status 'Selesai'", value=True)
    forecast_horizon = st.selectbox("Horizon Prediksi (Hari)", [7, 14, 30], index=1)
    contamination = st.slider("Sensitivitas Anomali (%)", 1, 5, 2) / 100.0

    st.write("")
    mapping = get_default_mapping(raw_df)
    with st.expander(":material/tune: Pemetaan Kolom"):
        all_cols = [None] + list(raw_df.columns)
        for key in mapping:
            current_idx = all_cols.index(mapping[key]) if mapping[key] in all_cols else 0
            mapping[key] = st.selectbox(f"Kolom `{key}`", all_cols, index=current_idx, key=f"map_{key}")

# Jalankan Preprocessing
prep = preprocess_data(raw_df, mapping, filter_completed=filter_completed)
df = prep["df"]
ts_df = prep["ts_df"]
caps = prep["capabilities"]

# Hitung KPI & Produk
kpis = calculate_kpis(df)
prod_df = get_product_performance(df) if caps["product_analytics"] else None

# ==================== NAVIGASI TAB ====================
tab_overview, tab_data, tab_forecast, tab_anomaly, tab_rfm, tab_insight = st.tabs([
    ":material/dashboard: Dashboard & Produk",
    ":material/fact_check: Kualitas Data",
    ":material/trending_up: Sales Forecasting",
    ":material/warning: Deteksi Anomali",
    ":material/group: Segmentasi (RFM)",
    ":material/lightbulb: Insight & Laporan",
])

# -------------------- TAB 1: DASHBOARD & PRODUK --------------------
with tab_overview:
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Total Pendapatan", format_rupiah(kpis["total_revenue"]))
    c2.metric("Total Transaksi", f"{kpis['total_orders']:,}".replace(",", "."))
    c3.metric("Total Unit Terjual", f"{kpis['total_qty']:,}".replace(",", "."))
    c4.metric("Rata-rata Transaksi (AOV)", format_rupiah(kpis["aov"]))

    st.divider()
    freq_label = st.radio("Resolusi Tren Waktu:", ["Bulanan", "Mingguan", "Harian"], horizontal=True)
    freq_code = {"Bulanan": "M", "Mingguan": "W", "Harian": "D"}[freq_label]
    fig_trend = plot_revenue_trend(ts_df, freq=freq_code)
    if fig_trend:
        st.plotly_chart(fig_trend, use_container_width=True)
    else:
        st.warning("Kolom tanggal tidak memadai untuk menampilkan grafik tren waktu.")

    col_left, col_right = st.columns(2)
    with col_left:
        if caps["payment_analysis"]:
            st.plotly_chart(plot_payment_distribution(df), use_container_width=True)
    with col_right:
        if caps["province_analysis"]:
            st.plotly_chart(plot_province_distribution(df), use_container_width=True)

    if prod_df is not None and not prod_df.empty:
        st.subheader("Performa Kategori Produk")
        st.plotly_chart(plot_top_products(prod_df), use_container_width=True)
        with st.expander("Lihat Tabel Klasifikasi Produk (Best / Moderate / Low Seller)"):
            st.dataframe(prod_df, use_container_width=True)

# -------------------- TAB 2: KUALITAS DATA --------------------
with tab_data:
    st.subheader("Laporan Validasi & Kualitas Data Mentah")
    qr = get_data_quality_report(raw_df)
    q1, q2, q3 = st.columns(3)
    q1.metric("Total Baris Awal", f"{qr['total_rows']:,}".replace(",", "."))
    q2.metric("Total Kolom", qr["total_cols"])
    q3.metric("Baris Duplikat", qr["duplicate_rows"])

    st.write(
        f"Setelah pembersihan & filter status: **{prep['total_after_filter']:,}** baris aktif "
        f"(baris dengan tanggal kosong yang dikeluarkan dari analisis waktu: **{prep['dropped_dates_count']:,}**)."
    )

    if not qr["missing_df"].empty:
        st.warning("Ditemukan kolom dengan nilai kosong (Missing Values):")
        st.dataframe(qr["missing_df"], use_container_width=True)
    else:
        st.success("Tidak ada nilai kosong pada dataset.")

    st.subheader("Pratinjau Data (10 Baris Pertama)")
    st.dataframe(raw_df.head(10), use_container_width=True)

# -------------------- TAB 3: SALES FORECASTING --------------------
forecast_res = None
with tab_forecast:
    st.subheader(f"Peramalan Penjualan ({forecast_horizon} Hari Ke Depan)")
    if not caps["forecasting"]:
        st.info("Fitur peramalan dinonaktifkan karena kolom tanggal atau pendapatan tidak memadai.")
    else:
        with st.spinner("Melatih model Moving Average, Random Forest, dan XGBoost..."):
            forecast_res = run_forecasting(ts_df, horizon_days=forecast_horizon)
        if forecast_res.get("error"):
            st.warning(forecast_res["error"])
        else:
            st.success(
                f"Model terbaik berdasarkan WAPE terendah: **{forecast_res['best_model']}** "
                f"(WAPE: **{forecast_res['best_wape']:.2f}%**)"
            )
            st.plotly_chart(forecast_res["fig"], use_container_width=True)
            col_m, col_f = st.columns(2)
            with col_m:
                st.write("**Perbandingan Evaluasi Model (Time-Based Split 80/20)**")
                st.dataframe(forecast_res["metrics_df"], use_container_width=True)
            with col_f:
                st.write(f"**Tabel Proyeksi {forecast_horizon} Hari Ke Depan**")
                st.dataframe(forecast_res["future_df"], use_container_width=True)

# -------------------- TAB 4: DETEKSI ANOMALI --------------------
anomaly_res = None
with tab_anomaly:
    st.subheader("Deteksi Anomali Nilai Transaksi (Isolation Forest)")
    if not caps["anomaly_detection"]:
        st.info("Fitur deteksi anomali membutuhkan kolom pendapatan.")
    else:
        st.info(
            "**Catatan Responsible AI:** Anomali yang ditandai oleh model adalah penyimpangan statistik "
            "dan **bukan bukti otomatis kecurangan** — lonjakan dapat dipicu pesanan grosir atau promo.", icon=":material/info:",
        )
        anomaly_res = detect_transaction_anomalies(df, contamination=contamination)
        a1, a2, a3 = st.columns(3)
        a1.metric("Jumlah Anomali", anomaly_res["total_anomalies"])
        a2.metric("Persentase Anomali", f"{anomaly_res['anomaly_pct']}%")
        a3.metric("Nilai Anomali Tertinggi", format_rupiah(anomaly_res["max_anomaly_value"]))

        st.plotly_chart(anomaly_res["fig"], use_container_width=True)
        st.dataframe(anomaly_res["anomalies_table"].head(50), use_container_width=True)

# -------------------- TAB 5: SEGMENTASI PELANGGAN (GRACEFUL DEGRADATION) --------------------
rfm_res = None
with tab_rfm:
    st.subheader("Segmentasi Pelanggan (RFM + K-Means Clustering)")
    if not caps["customer_segmentation"]:
        st.warning(
            "**Graceful Degradation Aktif:** Pastikan kolom **`customer_id`**, **`date`**, dan **`revenue`** "
            "sudah terpetakan dengan benar di sidebar kiri (**Sesuaikan Pemetaan Kolom**).",
            icon=":material/info:",
        )
    else:
        n_clusters = st.slider("Jumlah Segmen (Klaster K-Means)", 3, 5, 4)
        rfm_res = run_rfm_clustering(df, n_clusters=n_clusters)
        if rfm_res.get("error"):
            st.warning(rfm_res["error"])
        else:
            st.success(f"Clustering selesai! **Silhouette Score: {rfm_res['silhouette_score']}**")
            st.plotly_chart(rfm_res["fig"], use_container_width=True)
            st.write("**Ringkasan Profil Segmen Pelanggan**")
            st.dataframe(rfm_res["summary"], use_container_width=True)

# -------------------- TAB 6: INSIGHT & EKSPOR LAPORAN --------------------
with tab_insight:
    st.subheader(":material/lightbulb: Automated Business Insights (Deterministik)")
    insights = generate_business_insights(df, kpis, prod_df, forecast_res, anomaly_res, rfm_res)
    for item in insights:
        st.markdown(f"- {item}")

    st.divider()
    st.subheader("Unduh Laporan")
    col_dl1, col_dl2 = st.columns(2)

    with col_dl1:
        metrics_for_pdf = forecast_res["metrics_df"] if forecast_res and not forecast_res.get("error") else None
        pdf_bytes = generate_pdf_report(kpis, insights, metrics_df=metrics_for_pdf)
        st.download_button(
            label="Unduh Ringkasan Laporan (PDF)",
            icon=":material/picture_as_pdf:",
            data=pdf_bytes,
            file_name="Laporan_UMKM_Insight_AI.pdf",
            mime="application/pdf",
        )

    with col_dl2:
        csv_bytes = df.to_csv(index=False).encode("utf-8-sig")
        st.download_button(
            label="Unduh Data Bersih (CSV)",
            icon=":material/download:",
            data=csv_bytes,
            file_name="data_bersih_umkm.csv",
            mime="text/csv",
        )
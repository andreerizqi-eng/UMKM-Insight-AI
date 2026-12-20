import pandas as pd


def format_rupiah(value: float) -> str:
    return f"Rp {value:,.0f}".replace(",", ".")


def generate_business_insights(
    df: pd.DataFrame,
    kpis: dict,
    prod_df: pd.DataFrame = None,
    forecast_res: dict = None,
    anomaly_res: dict = None,
    rfm_res: dict = None,
) -> list:
    """
    Menghasilkan daftar rekomendasi bisnis deterministik (bebas halusinasi angka)
    beserta peringatan kualitas model AI.
    """
    insights = []

    # 1. Ringkasan Performa Umum
    total_rev = format_rupiah(kpis.get("total_revenue", 0))
    total_ord = kpis.get("total_orders", 0)
    aov = format_rupiah(kpis.get("aov", 0))
    insights.append(
        f"**Performa Penjualan:** Dari **{total_ord:,}** transaksi selesai, total pendapatan mencapai "
        f"**{total_rev}** dengan rata-rata nilai transaksi (AOV) sebesar **{aov}**."
    )

    # 2. Produk / Kategori Terlaris & Terendah
    if prod_df is not None and not prod_df.empty:
        top_cat = prod_df.iloc[0]["Kategori Produk"]
        top_share = prod_df.iloc[0]["Kontribusi (%)"]
        insights.append(
            f"**Produk Unggulan:** Kategori **{top_cat}** menjadi kontributor utama dengan porsi "
            f"**{top_share:.1f}%**. Pastikan ketersediaan stok kategori ini diprioritaskan agar tidak terjadi *stockout*."
        )
        if len(prod_df) >= 3:
            low_cat = prod_df.iloc[-1]["Kategori Produk"]
            low_share = prod_df.iloc[-1]["Kontribusi (%)"]
            insights.append(
                f"**Evaluasi Stok Lambat:** Kategori **{low_cat}** memiliki kontribusi terendah (**{low_share:.1f}%**). "
                f"Pertimbangkan strategi *bundling* atau diskon cuci gudang untuk mengurangi risiko stok tertahan."
            )

    # 3. Dominasi Metode Pembayaran
    if "payment_method" in df.columns and not df.empty:
        pay_counts = df["payment_method"].value_counts()
        if not pay_counts.empty:
            top_pay = pay_counts.index[0]
            top_pay_pct = (pay_counts.iloc[0] / len(df)) * 100
            insights.append(
                f"**Preferensi Pembayaran:** Metode **{top_pay}** mendominasi sebesar **{top_pay_pct:.1f}%** "
                f"dari total transaksi. Jika COD dominan, perhatikan manajemen risiko gagal kirim (*return rate*)."
            )

    # 4. Pasar / Wilayah Terbesar
    if "province" in df.columns and not df.empty:
        prov_counts = df["province"].value_counts()
        if not prov_counts.empty:
            top_prov = prov_counts.index[0]
            top_prov_pct = (prov_counts.iloc[0] / len(df)) * 100
            insights.append(
                f"**Konsentrasi Wilayah:** Pasar terbesar berasal dari provinsi **{top_prov}** "
                f"(**{top_prov_pct:.1f}%** transaksi). Strategi promosi dan kerja sama logistik dapat difokuskan di area ini."
            )

    # 5. Hasil Sales Forecasting + Peringatan Kualitas Model (Responsible AI)
    if forecast_res and not forecast_res.get("error"):
        best_model = forecast_res["best_model"]
        best_wape = forecast_res["best_wape"]
        future_total = format_rupiah(forecast_res["future_df"]["Prediksi Pendapatan"].sum())
        horizon = len(forecast_res["future_df"])
        if best_wape > 50:
            insights.append(
                f"**Prediksi Penjualan ({horizon} Hari) — Peringatan Akurasi:** Model terbaik adalah **{best_model}** "
                f"dengan WAPE tinggi (**{best_wape:.2f}%**). Proyeksi sebesar **{future_total}** bersifat indikatif saja "
                f"karena volume transaksi harian pada dataset ini terlalu jarang. Gunakan data historis lebih padat untuk akurasi optimal."
            )
        else:
            insights.append(
                f"**Prediksi Penjualan ({horizon} Hari):** Model terbaik adalah **{best_model}** "
                f"(WAPE: **{best_wape:.2f}%**). Total proyeksi pendapatan {horizon} hari ke depan diperkirakan sekitar **{future_total}**."
            )

    # 6. Hasil Anomaly Detection
    if anomaly_res and not anomaly_res.get("error"):
        n_anom = anomaly_res["total_anomalies"]
        max_val = format_rupiah(anomaly_res["max_anomaly_value"])
        insights.append(
            f"**Deteksi Anomali:** Teridentifikasi **{n_anom}** transaksi dengan pola nilai ekstrem "
            f"(tertinggi mencapai **{max_val}**). Disarankan meninjau ulang transaksi tersebut—anomali dapat berupa pesanan grosir atau lonjakan promo, bukan selalu indikasi kecurangan."
        )

    # 7. Hasil Segmentasi Pelanggan (RFM) jika tersedia
    if rfm_res and not rfm_res.get("error") and "summary" in rfm_res:
        summary_df = rfm_res["summary"]
        hv_row = summary_df[summary_df["Segmen"] == "High Value"]
        if not hv_row.empty:
            n_hv = int(hv_row["Jumlah_Pelanggan"].values[0])
            insights.append(
                f"**Segmentasi Pelanggan (RFM):** Terdapat **{n_hv}** pelanggan di segmen **High Value**. "
                f"Fokuskan program loyalitas, *voucher* eksklusif, atau penawaran produk baru untuk mempertahankan mereka."
            )

    return insights
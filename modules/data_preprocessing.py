import pandas as pd


def auto_detect_column(columns: list, candidates: list):
    """
    Mencari nama kolom yang paling cocok dari daftar kandidat (case-insensitive).
    """
    col_map = {col.lower().strip(): col for col in columns}
    for cand in candidates:
        if cand.lower() in col_map:
            return col_map[cand.lower()]
    for col in columns:
        col_lower = col.lower()
        for cand in candidates:
            if cand.lower() in col_lower:
                return col
    return None


def get_default_mapping(df: pd.DataFrame) -> dict:
    """
    Menghasilkan pemetaan kolom otomatis, disesuaikan dengan dataset UMKM Indonesia
    (termasuk all_months_clean.csv) maupun format dataset ritel umum.
    """
    cols = list(df.columns)
    return {
        "order_id": auto_detect_column(cols, ["order_id", "transaction_id", "id_transaksi", "no_pesanan"]),
        "date": auto_detect_column(cols, ["Waktu Pesanan Dibuat", "transaction_date", "order_date", "tanggal"]),
        "category": auto_detect_column(cols, ["product_categories", "category", "product_name", "kategori", "produk"]),
        "qty": auto_detect_column(cols, ["total_qty", "quantity", "qty", "jumlah"]),
        "revenue": auto_detect_column(cols, ["Total Pembayaran", "total_amount", "revenue", "sales", "omzet"]),
        "status": auto_detect_column(cols, ["Status Pesanan", "status", "order_status"]),
        "payment_method": auto_detect_column(cols, ["Metode Pembayaran", "payment_method", "pembayaran"]),
        "province": auto_detect_column(cols, ["Provinsi", "province", "wilayah", "kota"]),
        "customer_id": auto_detect_column(cols, ["customer_id", "pelanggan_id", "id_pelanggan", "buyer_id"]),
    }


def preprocess_data(df: pd.DataFrame, mapping: dict, filter_completed: bool = True) -> dict:
    """
    Membersihkan dataset berdasarkan mapping kolom dan menentukan modul AI yang bisa aktif
    (Graceful Degradation).
    """
    clean_df = df.copy()

    # Hapus duplikat baris penuh
    clean_df = clean_df.drop_duplicates()

    # Standarisasi nama kolom internal
    rename_dict = {v: k for k, v in mapping.items() if v is not None and v in clean_df.columns}
    clean_df = clean_df.rename(columns=rename_dict)

    # Konversi tipe data tanggal
    if "date" in clean_df.columns:
        clean_df["date"] = pd.to_datetime(clean_df["date"], errors="coerce")

    # Konversi kolom numerik (qty & revenue)
    for num_col in ["qty", "revenue"]:
        if num_col in clean_df.columns:
            clean_df[num_col] = pd.to_numeric(
                clean_df[num_col].astype(str).str.replace(r"[^\d.-]", "", regex=True),
                errors="coerce"
            ).fillna(0)

    # Filter status pesanan Selesai jika kolom status tersedia dan dipilih
    total_before_filter = len(clean_df)
    if filter_completed and "status" in clean_df.columns:
        mask_selesai = clean_df["status"].astype(str).str.strip().str.lower() == "selesai"
        if mask_selesai.any():
            clean_df = clean_df[mask_selesai].copy()

    # Cek ketersediaan kolom untuk Graceful Degradation
    has_date = "date" in clean_df.columns and clean_df["date"].notna().sum() >= 14
    has_revenue = "revenue" in clean_df.columns
    has_qty = "qty" in clean_df.columns
    has_category = "category" in clean_df.columns
    has_payment = "payment_method" in clean_df.columns
    has_province = "province" in clean_df.columns
    has_customer_id = "customer_id" in clean_df.columns and clean_df["customer_id"].notna().any()

    # Dataset khusus time-series (membuang baris tanggal kosong)
    ts_df = clean_df.dropna(subset=["date"]).copy() if "date" in clean_df.columns else pd.DataFrame()
    dropped_dates_count = len(clean_df) - len(ts_df) if "date" in clean_df.columns else 0

    return {
        "df": clean_df,
        "ts_df": ts_df,
        "total_before_filter": total_before_filter,
        "total_after_filter": len(clean_df),
        "dropped_dates_count": dropped_dates_count,
        "capabilities": {
            "sales_analytics": has_revenue,
            "product_analytics": has_category and (has_revenue or has_qty),
            "forecasting": has_date and has_revenue,
            "anomaly_detection": has_revenue,
            "customer_segmentation": has_customer_id and has_date and has_revenue,
            "payment_analysis": has_payment,
            "province_analysis": has_province,
        }
    }
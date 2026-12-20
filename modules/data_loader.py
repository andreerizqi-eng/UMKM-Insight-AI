import pandas as pd
import os


def load_data(uploaded_file):
    """
    Membaca file CSV (auto-detect delimiter ',' atau ';') atau Excel (.xlsx/.xls)
    dari upload Streamlit atau path file lokal.
    """
    if isinstance(uploaded_file, str):
        file_name = uploaded_file
    else:
        file_name = uploaded_file.name

    ext = os.path.splitext(file_name)[1].lower()

    if ext == ".csv":
        # Auto-detect delimiter (';' pada all_months_clean.csv atau ',' pada CSV umum)
        try:
            df = pd.read_csv(uploaded_file, sep=None, engine="python", encoding="utf-8-sig")
        except Exception:
            if not isinstance(uploaded_file, str):
                uploaded_file.seek(0)
            df = pd.read_csv(uploaded_file, sep=";", encoding="utf-8-sig")
    elif ext in [".xlsx", ".xls"]:
        df = pd.read_excel(uploaded_file)
    else:
        raise ValueError(f"Format file '{ext}' tidak didukung. Gunakan CSV atau Excel (.xlsx).")

    return df


def get_data_quality_report(df: pd.DataFrame) -> dict:
    """
    Menghasilkan ringkasan kualitas data untuk ditampilkan di halaman Upload / Validasi.
    """
    total_rows, total_cols = df.shape
    duplicate_rows = int(df.duplicated().sum())
    missing_series = df.isnull().sum()
    missing_df = pd.DataFrame({
        "Kolom": missing_series.index,
        "Nilai Kosong": missing_series.values,
        "Persentase (%)": ((missing_series.values / max(total_rows, 1)) * 100).round(2)
    })
    missing_df = missing_df[missing_df["Nilai Kosong"] > 0].sort_values(
        by="Nilai Kosong", ascending=False
    ).reset_index(drop=True)

    return {
        "total_rows": total_rows,
        "total_cols": total_cols,
        "duplicate_rows": duplicate_rows,
        "missing_df": missing_df,
        "total_missing_cells": int(missing_series.sum()),
    }
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go


def format_rupiah(value: float) -> str:
    """Memformat angka ke format Rupiah Indonesia (contoh: Rp 1.045.550.734)."""
    return f"Rp {value:,.0f}".replace(",", ".")


def calculate_kpis(df: pd.DataFrame) -> dict:
    """Menghitung KPI utama bisnis dari dataset yang sudah dibersihkan."""
    total_revenue = float(df["revenue"].sum()) if "revenue" in df.columns else 0.0
    total_orders = int(len(df))
    total_qty = int(df["qty"].sum()) if "qty" in df.columns else 0
    aov = float(total_revenue / total_orders) if total_orders > 0 else 0.0
    unique_customers = (
        int(df["customer_id"].nunique())
        if "customer_id" in df.columns and df["customer_id"].notna().any()
        else None
    )

    return {
        "total_revenue": total_revenue,
        "total_orders": total_orders,
        "total_qty": total_qty,
        "aov": aov,
        "unique_customers": unique_customers,
    }


def plot_revenue_trend(ts_df: pd.DataFrame, freq: str = "M"):
    """
    Membuat line chart tren pendapatan berdasarkan waktu.
    freq: 'D' (Harian), 'W' (Mingguan), 'M' (Bulanan).
    """
    if ts_df.empty or "date" not in ts_df.columns or "revenue" not in ts_df.columns:
        return None

    freq_map = {"D": "D", "W": "W", "M": "ME"}
    label_map = {"D": "Harian", "W": "Mingguan", "M": "Bulanan"}
    pandas_freq = freq_map.get(freq, "ME")

    trend_df = (
        ts_df.set_index("date")["revenue"]
        .resample(pandas_freq)
        .sum()
        .reset_index()
    )
    trend_df.columns = ["Tanggal", "Pendapatan"]

    fig = px.line(
        trend_df,
        x="Tanggal",
        y="Pendapatan",
        markers=True,
        title=f"Tren Pendapatan {label_map.get(freq, 'Bulanan')}",
        labels={"Tanggal": "Periode", "Pendapatan": "Total Pendapatan (Rp)"},
    )
    fig.update_traces(line=dict(color="#1B365D", width=2.5), marker=dict(size=6, color="#2C5E8A"))
    fig.update_layout(
        hovermode="x unified",
        yaxis_tickprefix="Rp ",
        yaxis_tickformat=",.0f",
        margin=dict(l=20, r=20, t=50, b=20),
        plot_bgcolor="white",
    )
    return fig


def get_product_performance(df: pd.DataFrame) -> pd.DataFrame:
    """
    Mengelompokkan performa produk/kategori menjadi Best Seller, Moderate Seller,
    dan Low Seller berdasarkan kuartil kontribusi pendapatan.
    """
    if "category" not in df.columns:
        return pd.DataFrame()

    agg_dict = {"order_count": ("category", "count")}
    if "revenue" in df.columns:
        agg_dict["total_revenue"] = ("revenue", "sum")
    if "qty" in df.columns:
        agg_dict["total_qty"] = ("qty", "sum")

    prod_df = df.groupby("category").agg(**agg_dict).reset_index()
    prod_df = prod_df.rename(columns={"category": "Kategori Produk"})

    sort_col = "total_revenue" if "total_revenue" in prod_df.columns else "order_count"
    prod_df = prod_df.sort_values(by=sort_col, ascending=False).reset_index(drop=True)

    # Hitung persentase kontribusi & klasifikasi berbasis kuartil
    total_metric = prod_df[sort_col].sum()
    prod_df["Kontribusi (%)"] = ((prod_df[sort_col] / max(total_metric, 1)) * 100).round(2)

    if len(prod_df) >= 3:
        q75 = prod_df[sort_col].quantile(0.75)
        q25 = prod_df[sort_col].quantile(0.25)

        def classify(val):
            if val >= q75:
                return "Best Seller"
            elif val <= q25:
                return "Low Seller"
            return "Moderate Seller"

        prod_df["Klasifikasi"] = prod_df[sort_col].apply(classify)
    else:
        prod_df["Klasifikasi"] = "Best Seller"

    return prod_df


def plot_top_products(prod_df: pd.DataFrame, top_n: int = 10):
    """Membuat horizontal bar chart untuk Top N kategori produk."""
    if prod_df.empty:
        return None

    top_df = prod_df.head(top_n).sort_values(by="order_count", ascending=True)
    metric_col = "total_revenue" if "total_revenue" in top_df.columns else "order_count"
    x_label = "Total Pendapatan (Rp)" if metric_col == "total_revenue" else "Jumlah Transaksi"

    fig = px.bar(
        top_df.sort_values(by=metric_col, ascending=True),
        x=metric_col,
        y="Kategori Produk",
        orientation="h",
        color="Klasifikasi",
        color_discrete_map={
            "Best Seller": "#1B365D",
            "Moderate Seller": "#3B82F6",
            "Low Seller": "#94A3B8",
        },
        title=f"Top {top_n} Performa Kategori Produk",
        labels={metric_col: x_label, "Kategori Produk": ""},
    )
    fig.update_layout(
        margin=dict(l=20, r=20, t=50, b=20),
        plot_bgcolor="white",
        legend_title_text="Status",
    )
    if metric_col == "total_revenue":
        fig.update_xaxes(tickprefix="Rp ", tickformat=",.0f")
    return fig


def plot_payment_distribution(df: pd.DataFrame):
    """Membuat donut chart distribusi metode pembayaran."""
    if "payment_method" not in df.columns:
        return None

    pay_df = df["payment_method"].value_counts().head(7).reset_index()
    pay_df.columns = ["Metode Pembayaran", "Jumlah Transaksi"]

    fig = px.pie(
        pay_df,
        values="Jumlah Transaksi",
        names="Metode Pembayaran",
        hole=0.45,
        title="Distribusi Metode Pembayaran",
        color_discrete_sequence=px.colors.sequential.Blues_r,
    )
    fig.update_traces(textposition="inside", textinfo="percent+label")
    fig.update_layout(margin=dict(l=20, r=20, t=50, b=20), showlegend=True)
    return fig


def plot_province_distribution(df: pd.DataFrame, top_n: int = 10):
    """Membuat bar chart sebaran transaksi per provinsi."""
    if "province" not in df.columns:
        return None

    prov_df = df["province"].value_counts().head(top_n).reset_index()
    prov_df.columns = ["Provinsi", "Jumlah Transaksi"]
    prov_df = prov_df.sort_values(by="Jumlah Transaksi", ascending=True)

    fig = px.bar(
        prov_df,
        x="Jumlah Transaksi",
        y="Provinsi",
        orientation="h",
        title=f"Top {top_n} Sebaran Wilayah (Provinsi)",
        color="Jumlah Transaksi",
        color_continuous_scale="Blues",
    )
    fig.update_layout(
        margin=dict(l=20, r=20, t=50, b=20),
        plot_bgcolor="white",
        coloraxis_showscale=False,
    )
    return fig
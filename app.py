import io
import re
from datetime import datetime
from typing import Iterable

import numpy as np
import pandas as pd
import plotly.express as px
import streamlit as st


# =========================================================
# Slow / Non-Moving Materials Ageing Dashboard
# Author/Brand@Anil Kumar Padhi
# =========================================================

st.set_page_config(
    page_title="Slow Moving Ageing Dashboard",
    page_icon="📦",
    layout="wide",
    initial_sidebar_state="expanded",
)


# ---------- Premium UI CSS ----------
st.markdown(
    """
    <style>
        .block-container {
            padding-top: 1.2rem;
            padding-bottom: 2rem;
            max-width: 1500px;
        }
        .main-header {
            background: linear-gradient(135deg, #0f172a 0%, #1d4ed8 48%, #f97316 100%);
            padding: 24px 28px;
            border-radius: 22px;
            color: white;
            box-shadow: 0 14px 40px rgba(15, 23, 42, 0.22);
            margin-bottom: 18px;
        }
        .main-header h1 {
            font-size: 2.1rem;
            margin: 0 0 6px 0;
            letter-spacing: -0.03em;
        }
        .main-header p {
            margin: 0;
            opacity: 0.92;
            font-size: 1rem;
        }
        .brand-pill {
            display: inline-block;
            margin-top: 12px;
            padding: 6px 12px;
            border: 1px solid rgba(255,255,255,0.35);
            border-radius: 999px;
            background: rgba(255,255,255,0.12);
            font-size: 0.85rem;
        }
        div[data-testid="stMetric"] {
            background: #ffffff;
            border: 1px solid #e5e7eb;
            padding: 14px 16px;
            border-radius: 18px;
            box-shadow: 0 8px 24px rgba(15, 23, 42, 0.07);
        }
        div[data-testid="stMetricLabel"] p {
            font-size: 0.82rem;
            color: #475569;
        }
        div[data-testid="stMetricValue"] {
            font-size: 1.35rem;
            color: #0f172a;
        }
        .section-card {
            border: 1px solid #e5e7eb;
            border-radius: 18px;
            padding: 16px 18px;
            background: #ffffff;
            box-shadow: 0 8px 24px rgba(15, 23, 42, 0.06);
            margin-bottom: 14px;
        }
        .small-note {
            color: #64748b;
            font-size: 0.88rem;
        }
        .danger-text { color: #b91c1c; font-weight: 700; }
        .success-text { color: #047857; font-weight: 700; }
    </style>
    """,
    unsafe_allow_html=True,
)


# ---------- Constants ----------
REQUIRED_COLUMNS = [
    "Material",
    "Plant",
    "Stock Quantity",
    "Stock Value",
    "Days w/o Consumption",
    "Days without Posting",
]

AGEING_LABELS = ["0-90", "91-180", "181-365", "366-730", "731-1095", "1096+"]
AGEING_BINS = [-1, 90, 180, 365, 730, 1095, np.inf]
RISK_ORDER = ["Critical", "Very Slow", "Slow", "Watch", "Normal"]

PLANT_SHORT_NAMES = {
    "I070": "DEL WH",
    "I030": "ZRK WH",
    "I080": "JAI WH",
    "I360": "HYD WH",
    "I290": "BNG WH",
    "I270": "MUM WH",
    "I190": "KOL WH",
    "I330": "CHN WH",
}


# ---------- Helper Functions ----------
def clean_column_name(col: object) -> str:
    return str(col).replace("\n", " ").strip()


def extract_last_bracket_value(text: object) -> str:
    if pd.isna(text):
        return ""
    match = re.search(r"\(([^()]*)\)\s*$", str(text).strip())
    return match.group(1).strip() if match else ""


def remove_last_bracket_value(text: object) -> str:
    if pd.isna(text):
        return ""
    return re.sub(r"\s*\([^()]*\)\s*$", "", str(text).strip()).strip()


def normalize_text_series(series: pd.Series) -> pd.Series:
    return (
        series.fillna("Blank")
        .astype(str)
        .str.replace(r"\s+", " ", regex=True)
        .str.strip()
        .replace({"": "Blank", "nan": "Blank", "None": "Blank"})
    )


def numeric_series(series: pd.Series) -> pd.Series:
    return pd.to_numeric(
        series.astype(str).str.replace(",", "", regex=False).str.strip(), errors="coerce"
    ).fillna(0)


def parse_excel_or_text_date(series: pd.Series) -> pd.Series:
    """Handles Excel serial dates, real Excel dates, and text dates."""
    parsed = pd.to_datetime(series, errors="coerce", dayfirst=True)
    serial = pd.to_numeric(series, errors="coerce")
    serial_mask = serial.notna() & serial.between(20000, 70000)
    parsed.loc[serial_mask] = pd.to_datetime(
        serial.loc[serial_mask], unit="D", origin="1899-12-30", errors="coerce"
    )
    return parsed


def inr_human(value: float) -> str:
    value = float(value or 0)
    abs_value = abs(value)
    sign = "-" if value < 0 else ""
    if abs_value >= 10_000_000:
        return f"{sign}₹{abs_value / 10_000_000:,.2f} Cr"
    if abs_value >= 100_000:
        return f"{sign}₹{abs_value / 100_000:,.2f} L"
    return f"{sign}₹{abs_value:,.0f}"


def number_human(value: float) -> str:
    value = float(value or 0)
    if abs(value) >= 10_000_000:
        return f"{value / 10_000_000:,.2f} Cr"
    if abs(value) >= 100_000:
        return f"{value / 100_000:,.2f} L"
    return f"{value:,.0f}"


def weighted_avg(values: pd.Series, weights: pd.Series) -> float:
    values = pd.to_numeric(values, errors="coerce").fillna(0)
    weights = pd.to_numeric(weights, errors="coerce").fillna(0)
    if weights.sum() == 0:
        return float(values.mean()) if len(values) else 0.0
    return float(np.average(values, weights=weights))


def recommendation(row: pd.Series) -> str:
    risk = row.get("Risk Category", "")
    storage = str(row.get("Storage Location Clean", "")).upper()
    value = float(row.get("Stock Value", 0) or 0)
    days_consumption = float(row.get("Days w/o Consumption", 0) or 0)
    days_posting = float(row.get("Days without Posting", 0) or 0)

    if "DEFECT" in storage:
        return "Quality action: repair / return / write-off after approval"
    if risk == "Critical" and value >= 100000:
        return "Critical liquidation: management review, discount, bundle, transfer or vendor return"
    if risk == "Critical":
        return "Liquidate / bundle with fast movers / stop fresh purchase"
    if risk == "Very Slow" and value >= 100000:
        return "High value slow stock: sales push, pricing scheme, transfer to demand location"
    if risk == "Very Slow":
        return "Review demand, freeze procurement, push secondary sale"
    if days_consumption >= 180 and days_posting <= 30:
        return "Recently posted but not consumed: verify inbound planning and demand"
    if risk == "Slow":
        return "Monitor ageing, run sales scheme, check forecast accuracy"
    if risk == "Watch":
        return "Watchlist: keep under review"
    return "Normal movement"


@st.cache_data(show_spinner=False)
def load_excel(uploaded_file, sheet_name: str) -> pd.DataFrame:
    df = pd.read_excel(uploaded_file, sheet_name=sheet_name)
    df.columns = [clean_column_name(c) for c in df.columns]
    df = df.dropna(how="all")
    return df


@st.cache_data(show_spinner=False)
def prepare_data(df: pd.DataFrame) -> pd.DataFrame:
    data = df.copy()
    data.columns = [clean_column_name(c) for c in data.columns]

    missing = [c for c in REQUIRED_COLUMNS if c not in data.columns]
    if missing:
        raise ValueError("Missing required column(s): " + ", ".join(missing))

    # Standard clean fields
    data["Material"] = normalize_text_series(data["Material"])
    data["Plant"] = normalize_text_series(data["Plant"])
    data["Storage Location"] = normalize_text_series(data.get("Storage Location", pd.Series(index=data.index, dtype="object")))
    data["Product Type"] = normalize_text_series(data.get("Product Type", pd.Series(index=data.index, dtype="object")))
    data["Product Group"] = normalize_text_series(data.get("Product Group", pd.Series(index=data.index, dtype="object")))

    # Numeric fields
    for col in ["Stock Quantity", "Stock Value", "Stock Value CC Currency", "Days w/o Consumption", "Days without Posting"]:
        if col in data.columns:
            data[col] = numeric_series(data[col])

    # Date fields
    if "Date of Last Consumption" in data.columns:
        data["Date of Last Consumption Clean"] = parse_excel_or_text_date(data["Date of Last Consumption"])
    else:
        data["Date of Last Consumption Clean"] = pd.NaT

    if "Date of Last Posting" in data.columns:
        data["Date of Last Posting Clean"] = parse_excel_or_text_date(data["Date of Last Posting"])
    else:
        data["Date of Last Posting Clean"] = pd.NaT

    # Extract names and codes
    data["Material Code"] = data["Material"].apply(extract_last_bracket_value)
    data["Material Name"] = data["Material"].apply(remove_last_bracket_value)
    data.loc[data["Material Code"].eq(""), "Material Code"] = data.loc[data["Material Code"].eq(""), "Material"]

    data["Plant Code"] = data["Plant"].apply(extract_last_bracket_value)
    data["Plant Name"] = data["Plant"].apply(remove_last_bracket_value)
    data["Plant Short Name"] = data["Plant Code"].map(PLANT_SHORT_NAMES).fillna(data["Plant Name"])

    data["Storage Location Code"] = data["Storage Location"].apply(extract_last_bracket_value)
    data["Storage Location Clean"] = data["Storage Location"].apply(remove_last_bracket_value)
    data["Storage Location Clean"] = data["Storage Location Clean"].replace({"": "Blank"})

    # Ageing and risk buckets
    data["Ageing Bucket"] = pd.cut(
        data["Days w/o Consumption"],
        bins=AGEING_BINS,
        labels=AGEING_LABELS,
        include_lowest=True,
    ).astype(str)

    data["Risk Category"] = pd.cut(
        data["Days w/o Consumption"],
        bins=[-1, 90, 180, 365, 730, np.inf],
        labels=["Normal", "Watch", "Slow", "Very Slow", "Critical"],
        include_lowest=True,
    ).astype(str)

    data["Value per Unit"] = np.where(
        data["Stock Quantity"].replace(0, np.nan).notna(),
        data["Stock Value"] / data["Stock Quantity"].replace(0, np.nan),
        0,
    )
    data["Value per Unit"] = data["Value per Unit"].replace([np.inf, -np.inf], 0).fillna(0)

    # ABC classification by stock value contribution
    data = data.sort_values("Stock Value", ascending=False).reset_index(drop=True)
    total_value = data["Stock Value"].sum()
    if total_value > 0:
        data["Cumulative Value %"] = data["Stock Value"].cumsum() / total_value * 100
        data["ABC Class"] = np.select(
            [data["Cumulative Value %"] <= 80, data["Cumulative Value %"] <= 95],
            ["A", "B"],
            default="C",
        )
    else:
        data["Cumulative Value %"] = 0
        data["ABC Class"] = "C"

    risk_rank_map = {"Critical": 1, "Very Slow": 2, "Slow": 3, "Watch": 4, "Normal": 5}
    data["Risk Rank"] = data["Risk Category"].map(risk_rank_map).fillna(99).astype(int)
    data["Recommended Action"] = data.apply(recommendation, axis=1)
    return data


def build_summary(df: pd.DataFrame, group_cols: Iterable[str]) -> pd.DataFrame:
    group_cols = list(group_cols)
    if df.empty:
        return pd.DataFrame(columns=group_cols)

    summary = (
        df.groupby(group_cols, dropna=False, observed=False)
        .agg(
            Lines=("Material", "size"),
            Distinct_Materials=("Material Code", "nunique"),
            Stock_Qty=("Stock Quantity", "sum"),
            Stock_Value=("Stock Value", "sum"),
            Avg_Days_No_Consumption=("Days w/o Consumption", "mean"),
            Max_Days_No_Consumption=("Days w/o Consumption", "max"),
            Avg_Days_Without_Posting=("Days without Posting", "mean"),
        )
        .reset_index()
    )
    total = summary["Stock_Value"].sum()
    summary["Value Share %"] = np.where(total > 0, summary["Stock_Value"] / total * 100, 0)
    return summary.sort_values("Stock_Value", ascending=False).reset_index(drop=True)


def to_excel_bytes(clean_df: pd.DataFrame, filtered_df: pd.DataFrame) -> bytes:
    output = io.BytesIO()

    age_summary = build_summary(filtered_df, ["Ageing Bucket", "Risk Category"])
    plant_summary = build_summary(filtered_df, ["Plant Short Name", "Plant Code", "Plant Name"])
    storage_summary = build_summary(filtered_df, ["Storage Location Clean", "Storage Location Code"])
    material_summary = build_summary(filtered_df, ["Material Code", "Material Name"])
    product_summary = build_summary(filtered_df, ["Product Group", "Product Type"])

    action_columns = [
        "Material Code", "Material Name", "Plant Short Name", "Plant Code", "Storage Location Clean",
        "Product Group", "Stock Quantity", "Stock Value", "Ageing Bucket", "Risk Category",
        "Days w/o Consumption", "Days without Posting", "Recommended Action"
    ]
    export_df = filtered_df.copy()
    if "Risk Rank" not in export_df.columns:
        risk_rank_map = {"Critical": 1, "Very Slow": 2, "Slow": 3, "Watch": 4, "Normal": 5}
        export_df["Risk Rank"] = export_df["Risk Category"].map(risk_rank_map).fillna(99).astype(int)
    action_list = export_df.sort_values(["Risk Rank", "Stock Value"], ascending=[True, False])[action_columns]
    high_value_risk = export_df[(export_df["Stock Value"] >= 100000) & (export_df["Days w/o Consumption"] >= 365)].sort_values(["Risk Rank", "Stock Value"], ascending=[True, False])[action_columns]

    executive = pd.DataFrame(
        {
            "Metric": [
                "Report generated on",
                "Filtered material lines",
                "Distinct materials",
                "Total stock quantity",
                "Total stock value",
                "Critical value >=730 days",
                "Very slow value 365-729 days",
                "High value risk lines >=₹1L and >=365 days",
                "High value risk amount",
                "Weighted average days without consumption",
            ],
            "Value": [
                datetime.now().strftime("%d-%b-%Y %I:%M %p"),
                len(filtered_df),
                filtered_df["Material Code"].nunique(),
                round(filtered_df["Stock Quantity"].sum(), 2),
                round(filtered_df["Stock Value"].sum(), 2),
                round(filtered_df.loc[filtered_df["Risk Category"].eq("Critical"), "Stock Value"].sum(), 2),
                round(filtered_df.loc[filtered_df["Risk Category"].eq("Very Slow"), "Stock Value"].sum(), 2),
                len(high_value_risk),
                round(high_value_risk["Stock Value"].sum(), 2),
                round(weighted_avg(filtered_df["Days w/o Consumption"], filtered_df["Stock Value"]), 2),
            ],
        }
    )

    with pd.ExcelWriter(output, engine="xlsxwriter", datetime_format="dd-mmm-yyyy") as writer:
        executive.to_excel(writer, index=False, sheet_name="Executive Summary")
        age_summary.to_excel(writer, index=False, sheet_name="Ageing Summary")
        plant_summary.to_excel(writer, index=False, sheet_name="Plant Summary")
        storage_summary.to_excel(writer, index=False, sheet_name="Storage Summary")
        material_summary.to_excel(writer, index=False, sheet_name="Material Summary")
        product_summary.to_excel(writer, index=False, sheet_name="Product Summary")
        action_list.to_excel(writer, index=False, sheet_name="Action List")
        high_value_risk.to_excel(writer, index=False, sheet_name="High Value Risk")
        filtered_df.to_excel(writer, index=False, sheet_name="Filtered Data")
        clean_df.to_excel(writer, index=False, sheet_name="Clean Full Data")

        workbook = writer.book
        header_fmt = workbook.add_format({"bold": True, "font_color": "white", "bg_color": "#1D4ED8", "border": 1})
        money_fmt = workbook.add_format({"num_format": "₹#,##0.00"})
        qty_fmt = workbook.add_format({"num_format": "#,##0"})
        pct_fmt = workbook.add_format({"num_format": "0.00"})
        date_fmt = workbook.add_format({"num_format": "dd-mmm-yyyy"})

        sheet_frames = {
            "Executive Summary": executive,
            "Ageing Summary": age_summary,
            "Plant Summary": plant_summary,
            "Storage Summary": storage_summary,
            "Material Summary": material_summary,
            "Product Summary": product_summary,
            "Action List": action_list,
            "High Value Risk": high_value_risk,
            "Filtered Data": filtered_df,
            "Clean Full Data": clean_df,
        }

        for sheet_name, frame in sheet_frames.items():
            worksheet = writer.sheets[sheet_name]
            worksheet.freeze_panes(1, 0)
            worksheet.set_zoom(90)
            max_row, max_col = frame.shape
            if max_col > 0:
                worksheet.autofilter(0, 0, max_row, max_col - 1)
                for col_num, col_name in enumerate(frame.columns):
                    worksheet.write(0, col_num, col_name, header_fmt)
                    width = min(max(len(str(col_name)) + 4, 14), 34)
                    worksheet.set_column(col_num, col_num, width)
                    if "Value" in str(col_name) or "Amount" in str(col_name):
                        worksheet.set_column(col_num, col_num, 18, money_fmt)
                    elif "Qty" in str(col_name) or "Quantity" in str(col_name) or "Lines" in str(col_name):
                        worksheet.set_column(col_num, col_num, 14, qty_fmt)
                    elif "%" in str(col_name) or "Days" in str(col_name):
                        worksheet.set_column(col_num, col_num, 16, pct_fmt)
                    elif "Date" in str(col_name):
                        worksheet.set_column(col_num, col_num, 16, date_fmt)

        writer.sheets["Executive Summary"].set_column("A:A", 46)
        writer.sheets["Executive Summary"].set_column("B:B", 24)

    return output.getvalue()


def show_dataframe(df: pd.DataFrame, height: int = 420) -> None:
    st.dataframe(df, width="stretch", height=height, hide_index=True)


def plot_bar(df: pd.DataFrame, x: str, y: str, title: str, orientation: str = "v"):
    if df.empty:
        st.info("No data available for this chart.")
        return
    fig = px.bar(df, x=x, y=y, text_auto=".2s", orientation=orientation, title=title)
    fig.update_layout(margin=dict(l=10, r=10, t=45, b=10), height=430)
    st.plotly_chart(fig, width="stretch")


# ---------- Header ----------
st.markdown(
    """
    <div class="main-header">
        <h1>📦 Slow Moving / Non-Moving Materials Ageing Dashboard</h1>
        <p>Upload SAP slow-moving material export and review ageing, stock value exposure, plant-wise blockage, high-risk items, and action priorities.</p>
        <span class="brand-pill">Built for @ANIL KUMAR PADHI • GitHub + Streamlit Ready</span>
    </div>
    """,
    unsafe_allow_html=True,
)


# ---------- Upload ----------
with st.sidebar:
    st.header("1) Upload File")
    uploaded = st.file_uploader("Upload SAP slow/non-moving material Excel", type=["xlsx", "xls"])

    st.markdown("---")
    st.header("2) Ageing Rules")
    high_value_threshold = st.number_input("High value threshold ₹", min_value=0, value=100000, step=25000)
    critical_days = st.number_input("Critical days without consumption", min_value=1, value=730, step=30)
    very_slow_days = st.number_input("Very slow days without consumption", min_value=1, value=365, step=30)

if uploaded is None:
    st.info("Upload your SAP slow-moving material Excel file to start the dashboard.")
    st.markdown(
        """
        **Expected columns:** Material, Plant, Storage Location, Product Type, Product Group, Stock Quantity, Stock Value, Date of Last Consumption, Date of Last Posting, Days w/o Consumption, Days without Posting.

        **Dashboard output:** executive KPIs, ageing buckets, risk categories, plant-wise blocked value, top materials, storage-wise exposure, ABC value class, recommended action list, and Excel report download.
        """
    )
    st.stop()

try:
    excel_file = pd.ExcelFile(uploaded)
except Exception as exc:
    st.error(f"Unable to read Excel file: {exc}")
    st.stop()

with st.sidebar:
    sheet_name = st.selectbox("Select sheet", excel_file.sheet_names, index=0)

try:
    raw_df = load_excel(uploaded, sheet_name)
    clean_df = prepare_data(raw_df)
except Exception as exc:
    st.error(str(exc))
    st.stop()

# Dynamic risk recalculation based on sidebar rules
clean_df["Risk Category"] = np.select(
    [
        clean_df["Days w/o Consumption"] >= critical_days,
        clean_df["Days w/o Consumption"] >= very_slow_days,
        clean_df["Days w/o Consumption"] >= 180,
        clean_df["Days w/o Consumption"] >= 90,
    ],
    ["Critical", "Very Slow", "Slow", "Watch"],
    default="Normal",
)
risk_rank_map = {"Critical": 1, "Very Slow": 2, "Slow": 3, "Watch": 4, "Normal": 5}
clean_df["Risk Rank"] = clean_df["Risk Category"].map(risk_rank_map).fillna(99).astype(int)
clean_df["Recommended Action"] = clean_df.apply(recommendation, axis=1)

# ---------- Filters ----------
with st.sidebar:
    st.markdown("---")
    st.header("3) Filters")

    plant_filter = st.multiselect(
        "Plant",
        sorted(clean_df["Plant Short Name"].dropna().unique().tolist()),
        default=sorted(clean_df["Plant Short Name"].dropna().unique().tolist()),
    )
    storage_filter = st.multiselect(
        "Storage Location",
        sorted(clean_df["Storage Location Clean"].dropna().unique().tolist()),
        default=sorted(clean_df["Storage Location Clean"].dropna().unique().tolist()),
    )
    product_group_filter = st.multiselect(
        "Product Group",
        sorted(clean_df["Product Group"].dropna().unique().tolist()),
        default=sorted(clean_df["Product Group"].dropna().unique().tolist()),
    )
    risk_filter = st.multiselect(
        "Risk Category",
        ["Critical", "Very Slow", "Slow", "Watch", "Normal"],
        default=["Critical", "Very Slow", "Slow", "Watch", "Normal"],
    )
    age_filter = st.multiselect("Ageing Bucket", AGEING_LABELS, default=AGEING_LABELS)
    min_value = st.number_input("Minimum stock value ₹", min_value=0, value=0, step=50000)

filtered = clean_df[
    clean_df["Plant Short Name"].isin(plant_filter)
    & clean_df["Storage Location Clean"].isin(storage_filter)
    & clean_df["Product Group"].isin(product_group_filter)
    & clean_df["Risk Category"].isin(risk_filter)
    & clean_df["Ageing Bucket"].isin(age_filter)
    & (clean_df["Stock Value"] >= min_value)
].copy()

# ---------- KPI Section ----------
if filtered.empty:
    st.warning("No rows found for the selected filters.")
    st.stop()

stock_value = filtered["Stock Value"].sum()
stock_qty = filtered["Stock Quantity"].sum()
critical_value = filtered.loc[filtered["Risk Category"].eq("Critical"), "Stock Value"].sum()
very_slow_value = filtered.loc[filtered["Risk Category"].eq("Very Slow"), "Stock Value"].sum()
high_value_risk = filtered[(filtered["Stock Value"] >= high_value_threshold) & (filtered["Days w/o Consumption"] >= very_slow_days)]
weighted_days = weighted_avg(filtered["Days w/o Consumption"], filtered["Stock Value"])

kpi1, kpi2, kpi3, kpi4, kpi5 = st.columns(5)
kpi1.metric("Material Lines", f"{len(filtered):,}", f"{filtered['Material Code'].nunique():,} distinct")
kpi2.metric("Total Stock Qty", number_human(stock_qty))
kpi3.metric("Total Stock Value", inr_human(stock_value))
kpi4.metric(f"Critical Value ≥{critical_days} Days", inr_human(critical_value))
kpi5.metric("High Value Risk", inr_human(high_value_risk["Stock Value"].sum()), f"{len(high_value_risk):,} lines")

st.caption(
    f"Weighted average days without consumption: **{weighted_days:,.0f} days** | Very slow value: **{inr_human(very_slow_value)}**"
)

# ---------- Summaries ----------
age_summary = build_summary(filtered, ["Ageing Bucket", "Risk Category"])
plant_summary = build_summary(filtered, ["Plant Short Name", "Plant Code", "Plant Name"])
storage_summary = build_summary(filtered, ["Storage Location Clean", "Storage Location Code"])
material_summary = build_summary(filtered, ["Material Code", "Material Name"])
product_summary = build_summary(filtered, ["Product Group", "Product Type"])
abc_summary = build_summary(filtered, ["ABC Class"])

# Order summaries
age_summary["Ageing Bucket"] = pd.Categorical(age_summary["Ageing Bucket"], categories=AGEING_LABELS, ordered=True)
age_summary = age_summary.sort_values(["Ageing Bucket", "Stock_Value"], ascending=[True, False])

# ---------- Tabs ----------
tab1, tab2, tab3, tab4, tab5, tab6 = st.tabs(
    [
        "📌 Executive Summary",
        "⏳ Ageing Analysis",
        "🏭 Plant / Storage View",
        "📦 Material Action List",
        "🧮 ABC & Product View",
        "⬇️ Export Report",
    ]
)

with tab1:
    c1, c2 = st.columns([1.2, 1])
    with c1:
        st.subheader("Risk Category Value Exposure")
        risk_summary = build_summary(filtered, ["Risk Category"])
        risk_summary["Risk Category"] = pd.Categorical(risk_summary["Risk Category"], categories=RISK_ORDER, ordered=True)
        risk_summary = risk_summary.sort_values("Risk Category")
        plot_bar(risk_summary, "Risk Category", "Stock_Value", "Stock Value by Risk Category")
    with c2:
        st.subheader("Management Notes")
        critical_pct = (critical_value / stock_value * 100) if stock_value else 0
        high_value_pct = (high_value_risk["Stock Value"].sum() / stock_value * 100) if stock_value else 0
        st.markdown(
            f"""
            <div class="section-card">
                <p><b>Total blocked value under current filters:</b> {inr_human(stock_value)}</p>
                <p><span class="danger-text">Critical stock:</span> {inr_human(critical_value)} ({critical_pct:.1f}% of filtered value)</p>
                <p><b>High-value risk:</b> {inr_human(high_value_risk['Stock Value'].sum())} ({high_value_pct:.1f}% of filtered value)</p>
                <p><b>Suggested review:</b> Start with Critical + High Value Risk list, then plant-wise transfer / discount / return action.</p>
                <p class="small-note">Critical and very slow thresholds can be changed from the sidebar.</p>
            </div>
            """,
            unsafe_allow_html=True,
        )

    st.subheader("Top 15 Blocked Materials by Value")
    show_dataframe(
        material_summary.head(15)[
            ["Material Code", "Material Name", "Lines", "Stock_Qty", "Stock_Value", "Avg_Days_No_Consumption", "Max_Days_No_Consumption", "Value Share %"]
        ],
        height=430,
    )

with tab2:
    c1, c2 = st.columns(2)
    with c1:
        st.subheader("Ageing Bucket Summary")
        show_dataframe(age_summary, height=380)
    with c2:
        plot_bar(age_summary, "Ageing Bucket", "Stock_Value", "Stock Value by Ageing Bucket")

    st.subheader("Ageing Bucket vs Plant Heatmap")
    heat = filtered.pivot_table(
        index="Plant Short Name",
        columns="Ageing Bucket",
        values="Stock Value",
        aggfunc="sum",
        fill_value=0,
        observed=False,
    )
    heat = heat.reindex(columns=AGEING_LABELS, fill_value=0)
    fig = px.imshow(
        heat,
        text_auto=".2s",
        aspect="auto",
        title="Plant-wise Stock Value Heatmap by Ageing Bucket",
        labels=dict(x="Ageing Bucket", y="Plant", color="Stock Value"),
    )
    fig.update_layout(height=520, margin=dict(l=10, r=10, t=45, b=10))
    st.plotly_chart(fig, width="stretch")

    st.subheader("Value vs Days Without Consumption")
    scatter_df = filtered.sort_values("Stock Value", ascending=False).head(500)
    fig = px.scatter(
        scatter_df,
        x="Days w/o Consumption",
        y="Stock Value",
        size="Stock Quantity",
        color="Risk Category",
        hover_data=["Material Code", "Material Name", "Plant Short Name", "Storage Location Clean"],
        title="Stock Value Exposure vs Ageing Days",
    )
    fig.update_layout(height=520, margin=dict(l=10, r=10, t=45, b=10))
    st.plotly_chart(fig, width="stretch")

with tab3:
    c1, c2 = st.columns(2)
    with c1:
        st.subheader("Plant-wise Blocked Value")
        plot_bar(plant_summary.head(15).sort_values("Stock_Value"), "Stock_Value", "Plant Short Name", "Top Plants by Stock Value", orientation="h")
    with c2:
        st.subheader("Storage Location Exposure")
        plot_bar(storage_summary.sort_values("Stock_Value"), "Storage Location Clean", "Stock_Value", "Stock Value by Storage Location")

    st.subheader("Plant Summary Table")
    show_dataframe(plant_summary, height=420)

    st.subheader("Storage Summary Table")
    show_dataframe(storage_summary, height=320)

with tab4:
    st.subheader("Priority Action List")
    action_cols = [
        "Material Code", "Material Name", "Plant Short Name", "Plant Code", "Storage Location Clean",
        "Product Group", "Stock Quantity", "Stock Value", "Ageing Bucket", "Risk Category",
        "Days w/o Consumption", "Days without Posting", "Date of Last Consumption Clean",
        "Date of Last Posting Clean", "Recommended Action"
    ]
    action_view = filtered.sort_values(["Risk Rank", "Stock Value"], ascending=[True, False])[action_cols]
    show_dataframe(action_view, height=560)

    st.subheader(f"High Value Risk Items: ≥{inr_human(high_value_threshold)} and ≥{very_slow_days} days")
    show_dataframe(high_value_risk.sort_values(["Risk Rank", "Stock Value"], ascending=[True, False])[action_cols], height=430)

with tab5:
    c1, c2 = st.columns(2)
    with c1:
        st.subheader("ABC Value Class")
        plot_bar(abc_summary.sort_values("ABC Class"), "ABC Class", "Stock_Value", "Stock Value by ABC Class")
    with c2:
        st.subheader("Product Group / Type")
        show_dataframe(product_summary, height=430)

    st.subheader("Material Summary")
    show_dataframe(
        material_summary[
            ["Material Code", "Material Name", "Lines", "Stock_Qty", "Stock_Value", "Avg_Days_No_Consumption", "Max_Days_No_Consumption", "Value Share %"]
        ],
        height=560,
    )

with tab6:
    st.subheader("Download Excel Analysis Report")
    st.write(
        "The export includes Executive Summary, Ageing Summary, Plant Summary, Storage Summary, Material Summary, Product Summary, Action List, High Value Risk, Filtered Data, and Clean Full Data."
    )
    report_bytes = to_excel_bytes(clean_df, filtered)
    st.download_button(
        label="Download Slow Moving Ageing Report.xlsx",
        data=report_bytes,
        file_name=f"Slow_Moving_Ageing_Report_{datetime.now().strftime('%Y%m%d_%H%M%S')}.xlsx",
        mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
        width="stretch",
    )

    st.markdown("---")
    st.subheader("Raw Cleaned Data Preview")
    show_dataframe(clean_df.head(100), height=400)


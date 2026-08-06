"""
Agentic AI-Based Expense Receipt Manager Using OCR and Exploratory Data Analysis
----------------------------------------------------------------------------------
A single-file Streamlit application containing:
  1. OCR Agent        - extracts merchant, date, amount from a receipt image
  2. Categorization    - rule-based auto-classification of expenses
  3. Storage Layer     - SQLite database for persistent, queryable records
  4. EDA Agent          - exploratory data analysis over stored expenses
  5. Dashboard / UI     - Streamlit frontend with Plotly visualizations

NOTE: pytesseract is a wrapper around the Tesseract OCR engine. The engine
itself must be installed separately on the host machine:
  - Windows : https://github.com/UB-Mannheim/tesseract/wiki
  - macOS   : brew install tesseract
  - Linux   : sudo apt-get install tesseract-ocr
"""

import os
import re
import sqlite3
from datetime import datetime, date
from io import BytesIO

import numpy as np
import pandas as pd
import plotly.express as px
import streamlit as st
from PIL import Image

try:
    import cv2
    import pytesseract
    OCR_AVAILABLE = True
except ImportError:
    OCR_AVAILABLE = False

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------

DB_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "expenses.db")

CATEGORY_KEYWORDS = {
    "Food": ["restaurant", "cafe", "food", "pizza", "burger", "kitchen", "dine",
              "eatery", "bakery", "coffee", "starbucks", "mcdonald", "kfc",
              "dominos", "swiggy", "zomato", "canteen", "hotel", "meal"],
    "Groceries": ["mart", "grocery", "supermarket", "bigbasket", "grofers",
                   "reliance fresh", "dmart", "provision", "kirana", "fruits",
                   "vegetable"],
    "Travel": ["uber", "ola", "taxi", "cab", "airlines", "airways", "flight",
                "railway", "irctc", "petrol", "fuel", "diesel", "metro", "bus",
                "travels", "transport", "parking", "toll"],
    "Utilities": ["electricity", "water bill", "gas", "recharge", "broadband",
                   "wifi", "internet", "mobile bill", "airtel", "jio", "vodafone",
                   "bsnl", "dth", "utility"],
    "Shopping": ["mall", "store", "fashion", "clothing", "shoes", "amazon",
                  "flipkart", "myntra", "electronics", "mobiles", "apparel",
                  "boutique", "retail"],
    "Entertainment": ["cinema", "movie", "pvr", "inox", "netflix", "spotify",
                        "prime video", "hotstar", "gaming", "theatre", "event",
                        "ticket"],
    "Health": ["pharmacy", "medical", "hospital", "clinic", "medicine", "chemist",
                "apollo", "diagnostic", "doctor", "health"],
}
DEFAULT_CATEGORY = "Others"
ALL_CATEGORIES = list(CATEGORY_KEYWORDS.keys()) + [DEFAULT_CATEGORY]

MONTH_NAMES = ("jan|feb|mar|apr|may|jun|jul|aug|sep|oct|nov|dec|january|february|"
               "march|april|june|july|august|september|october|november|december")

DATE_PATTERNS = [
    r"\b(\d{1,2}[/\-.]\d{1,2}[/\-.]\d{2,4})\b",
    rf"\b(\d{{1,2}}\s+(?:{MONTH_NAMES})[a-z]*\.?\s*,?\s*\d{{2,4}})\b",
    rf"\b((?:{MONTH_NAMES})[a-z]*\.?\s+\d{{1,2}},?\s+\d{{2,4}})\b",
]

AMOUNT_KEYWORDS = ["grand total", "total amount", "amount due", "net amount",
                    "total", "amount payable", "balance due", "amount"]


# ---------------------------------------------------------------------------
# Database layer
# ---------------------------------------------------------------------------

def get_connection():
    conn = sqlite3.connect(DB_PATH, check_same_thread=False)
    return conn


def init_db():
    conn = get_connection()
    conn.execute("""
        CREATE TABLE IF NOT EXISTS expenses (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            merchant TEXT,
            expense_date TEXT,
            amount REAL,
            category TEXT,
            raw_text TEXT,
            uploaded_at TEXT
        )
    """)
    conn.commit()
    conn.close()


def insert_expense(merchant, expense_date, amount, category, raw_text):
    conn = get_connection()
    conn.execute(
        "INSERT INTO expenses (merchant, expense_date, amount, category, raw_text, uploaded_at) "
        "VALUES (?, ?, ?, ?, ?, ?)",
        (merchant, expense_date, amount, category, raw_text,
         datetime.now().strftime("%Y-%m-%d %H:%M:%S")),
    )
    conn.commit()
    conn.close()


def update_expense(row_id, merchant, expense_date, amount, category):
    conn = get_connection()
    conn.execute(
        "UPDATE expenses SET merchant=?, expense_date=?, amount=?, category=? WHERE id=?",
        (merchant, expense_date, amount, category, row_id),
    )
    conn.commit()
    conn.close()


def delete_expenses(ids):
    if not ids:
        return
    conn = get_connection()
    conn.executemany("DELETE FROM expenses WHERE id=?", [(i,) for i in ids])
    conn.commit()
    conn.close()


def fetch_expenses():
    conn = get_connection()
    df = pd.read_sql_query("SELECT * FROM expenses ORDER BY expense_date DESC", conn)
    conn.close()
    return df


# ---------------------------------------------------------------------------
# OCR Agent
# ---------------------------------------------------------------------------

def preprocess_image(pil_image):
    """Prepares a receipt image for better OCR accuracy."""
    img = np.array(pil_image.convert("RGB"))
    img = cv2.cvtColor(img, cv2.COLOR_RGB2BGR)
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    gray = cv2.bilateralFilter(gray, 9, 75, 75)
    _, thresh = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    return thresh


def extract_text(pil_image):
    """Runs OCR on a receipt image and returns raw extracted text."""
    if not OCR_AVAILABLE:
        return ""
    processed = preprocess_image(pil_image)
    text = pytesseract.image_to_string(processed)
    if not text.strip():
        text = pytesseract.image_to_string(pil_image)
    return text


def parse_amount(text):
    lines = [l.strip() for l in text.splitlines() if l.strip()]
    number_pattern = r"[₹$]?\s?(\d{1,3}(?:[,\d]{0,10})(?:\.\d{1,2})?)"

    # Priority 1: look for a keyword line (e.g. "Total", "Grand Total")
    for keyword in AMOUNT_KEYWORDS:
        for line in lines:
            if keyword in line.lower():
                matches = re.findall(number_pattern, line)
                if matches:
                    try:
                        cleaned = matches[-1].replace(",", "")
                        return round(float(cleaned), 2)
                    except ValueError:
                        continue

    # Priority 2: fall back to the largest number found anywhere in the text
    all_matches = re.findall(number_pattern, text)
    values = []
    for m in all_matches:
        cleaned = m.replace(",", "")
        try:
            values.append(float(cleaned))
        except ValueError:
            continue
    return round(max(values), 2) if values else 0.0


def parse_date(text):
    for pattern in DATE_PATTERNS:
        match = re.search(pattern, text, re.IGNORECASE)
        if match:
            raw = match.group(1)
            parsed = try_parse_date_string(raw)
            if parsed:
                return parsed
    return date.today().strftime("%Y-%m-%d")


def try_parse_date_string(raw):
    formats = [
        "%d/%m/%Y", "%d-%m-%Y", "%d.%m.%Y", "%d/%m/%y", "%d-%m-%y",
        "%m/%d/%Y", "%m-%d-%Y", "%d %b %Y", "%d %B %Y", "%b %d, %Y",
        "%B %d, %Y", "%d %b, %Y", "%d %B, %Y",
    ]
    raw_clean = raw.replace(",", "")
    for fmt in formats:
        try:
            return datetime.strptime(raw_clean, fmt.replace(",", "")).strftime("%Y-%m-%d")
        except ValueError:
            continue
    return None


def parse_merchant(text):
    lines = [l.strip() for l in text.splitlines() if l.strip()]
    for line in lines[:5]:
        # skip lines that are mostly numbers/symbols or too short
        letters = sum(c.isalpha() for c in line)
        if letters >= 3 and not re.search(r"^\d", line):
            return line.title()[:60]
    return "Unknown Merchant"


def categorize_expense(merchant, raw_text):
    """Rule-based Categorization Module."""
    combined = f"{merchant} {raw_text}".lower()
    for category, keywords in CATEGORY_KEYWORDS.items():
        for kw in keywords:
            if kw in combined:
                return category
    return DEFAULT_CATEGORY


def run_ocr_agent(pil_image):
    """Full OCR Agent pipeline: extract -> parse fields."""
    raw_text = extract_text(pil_image)
    merchant = parse_merchant(raw_text)
    expense_date = parse_date(raw_text)
    amount = parse_amount(raw_text)
    category = categorize_expense(merchant, raw_text)
    return {
        "merchant": merchant,
        "date": expense_date,
        "amount": amount,
        "category": category,
        "raw_text": raw_text,
    }


# ---------------------------------------------------------------------------
# EDA Agent
# ---------------------------------------------------------------------------

def compute_eda(df):
    """Exploratory Data Analysis Agent: returns summary stats + chart data."""
    if df.empty:
        return None

    d = df.copy()
    d["expense_date"] = pd.to_datetime(d["expense_date"], errors="coerce")
    d["month"] = d["expense_date"].dt.to_period("M").astype(str)

    total_spend = d["amount"].sum()
    avg_transaction = d["amount"].mean()
    total_transactions = len(d)

    category_summary = (
        d.groupby("category")["amount"].sum().reset_index().sort_values("amount", ascending=False)
    )
    monthly_summary = (
        d.groupby("month")["amount"].sum().reset_index().sort_values("month")
    )
    top_merchants = (
        d.groupby("merchant")["amount"].sum().reset_index()
        .sort_values("amount", ascending=False).head(5)
    )

    return {
        "total_spend": total_spend,
        "avg_transaction": avg_transaction,
        "total_transactions": total_transactions,
        "category_summary": category_summary,
        "monthly_summary": monthly_summary,
        "top_merchants": top_merchants,
    }


# ---------------------------------------------------------------------------
# Streamlit Frontend
# ---------------------------------------------------------------------------

def apply_custom_style():
    st.markdown("""
        <style>
            .main { background-color: #F7F8FA; }
            .block-container { padding-top: 2rem; }
            h1, h2, h3 { color: #1F2A44; font-family: 'Segoe UI', sans-serif; }
            .metric-card {
                background: #FFFFFF;
                border: 1px solid #E5E7EB;
                border-radius: 10px;
                padding: 18px 20px;
                box-shadow: 0 1px 3px rgba(0,0,0,0.05);
            }
            .metric-label { font-size: 0.85rem; color: #6B7280; font-weight: 500; }
            .metric-value { font-size: 1.6rem; color: #111827; font-weight: 700; }
            section[data-testid="stSidebar"] {
                background-color: #1F2A44;
            }
            section[data-testid="stSidebar"] * { color: #F3F4F6 !important; }
            .stButton>button {
                background-color: #2F6FED; color: white; border-radius: 6px;
                border: none; padding: 0.5rem 1.2rem; font-weight: 600;
            }
            .stButton>button:hover { background-color: #1E54C4; }
        </style>
    """, unsafe_allow_html=True)


def metric_card(label, value):
    st.markdown(f"""
        <div class="metric-card">
            <div class="metric-label">{label}</div>
            <div class="metric-value">{value}</div>
        </div>
    """, unsafe_allow_html=True)


def page_upload():
    st.subheader("📤 Upload Receipt")
    st.caption("Upload a receipt image. The OCR Agent will extract merchant, date, "
               "and amount, and the categorization module will assign an expense category.")

    if not OCR_AVAILABLE:
        st.warning(
            "OCR libraries are not available in this environment (pytesseract / opencv-python). "
            "Install dependencies from requirements.txt and ensure the Tesseract OCR engine is "
            "installed on your system. You can still add expenses manually below."
        )

    uploaded_file = st.file_uploader("Choose a receipt image", type=["jpg", "jpeg", "png"])

    if uploaded_file is not None:
        image = Image.open(uploaded_file)
        col1, col2 = st.columns([1, 1.3])
        with col1:
            st.image(image, caption="Uploaded Receipt", use_container_width=True)

        with col2:
            if OCR_AVAILABLE:
                with st.spinner("Running OCR Agent..."):
                    result = run_ocr_agent(image)
            else:
                result = {"merchant": "", "date": date.today().strftime("%Y-%m-%d"),
                           "amount": 0.0, "category": DEFAULT_CATEGORY, "raw_text": ""}

            st.markdown("**Review & correct extracted details:**")
            merchant = st.text_input("Merchant", value=result["merchant"])
            expense_date = st.date_input(
                "Date",
                value=datetime.strptime(result["date"], "%Y-%m-%d").date()
                if result["date"] else date.today(),
            )
            amount = st.number_input("Amount", min_value=0.0, value=float(result["amount"]), step=1.0)
            category = st.selectbox(
                "Category", ALL_CATEGORIES,
                index=ALL_CATEGORIES.index(result["category"]) if result["category"] in ALL_CATEGORIES else len(ALL_CATEGORIES) - 1,
            )

            if st.button("💾 Save Expense"):
                insert_expense(merchant, expense_date.strftime("%Y-%m-%d"), amount, category, result["raw_text"])
                st.success("Expense saved successfully.")
                st.rerun()

        if result.get("raw_text"):
            with st.expander("View raw OCR text"):
                st.text(result["raw_text"])

    st.divider()
    with st.expander("➕ Add expense manually (no receipt image)"):
        with st.form("manual_entry"):
            c1, c2, c3, c4 = st.columns(4)
            m_merchant = c1.text_input("Merchant", key="m_merchant")
            m_date = c2.date_input("Date", value=date.today(), key="m_date")
            m_amount = c3.number_input("Amount", min_value=0.0, step=1.0, key="m_amount")
            m_category = c4.selectbox("Category", ALL_CATEGORIES, key="m_category")
            submitted = st.form_submit_button("Add Expense")
            if submitted:
                insert_expense(m_merchant, m_date.strftime("%Y-%m-%d"), m_amount, m_category, "")
                st.success("Expense added.")
                st.rerun()


def page_dashboard():
    st.subheader("📊 Monthly Dashboard")
    df = fetch_expenses()

    if df.empty:
        st.info("No expenses recorded yet. Upload a receipt to get started.")
        return

    eda = compute_eda(df)

    c1, c2, c3 = st.columns(3)
    with c1:
        metric_card("Total Spend", f"₹{eda['total_spend']:,.2f}")
    with c2:
        metric_card("Transactions", f"{eda['total_transactions']}")
    with c3:
        metric_card("Avg. Transaction", f"₹{eda['avg_transaction']:,.2f}")

    st.write("")
    col1, col2 = st.columns(2)

    with col1:
        fig_pie = px.pie(eda["category_summary"], names="category", values="amount",
                          title="Category-wise Spending", hole=0.45,
                          color_discrete_sequence=px.colors.qualitative.Set2)
        st.plotly_chart(fig_pie, use_container_width=True)

    with col2:
        fig_bar = px.bar(eda["monthly_summary"], x="month", y="amount",
                          title="Month-wise Spending Trend", text_auto=".2s",
                          color_discrete_sequence=["#2F6FED"])
        fig_bar.update_layout(xaxis_title="Month", yaxis_title="Amount (₹)")
        st.plotly_chart(fig_bar, use_container_width=True)

    st.write("")
    fig_top = px.bar(eda["top_merchants"], x="merchant", y="amount",
                      title="Top 5 Merchants by Spending",
                      color_discrete_sequence=["#F59E0B"])
    fig_top.update_layout(xaxis_title="Merchant", yaxis_title="Amount (₹)")
    st.plotly_chart(fig_top, use_container_width=True)


def page_expenses():
    st.subheader("📋 All Expenses")
    df = fetch_expenses()

    if df.empty:
        st.info("No expenses recorded yet.")
        return

    with st.expander("🔍 Filters", expanded=True):
        f1, f2, f3 = st.columns(3)
        categories = f1.multiselect("Category", ALL_CATEGORIES)
        merchant_search = f2.text_input("Search merchant")
        date_range = f3.date_input("Date range", value=())

    filtered = df.copy()
    if categories:
        filtered = filtered[filtered["category"].isin(categories)]
    if merchant_search:
        filtered = filtered[filtered["merchant"].str.contains(merchant_search, case=False, na=False)]
    if isinstance(date_range, tuple) and len(date_range) == 2:
        start, end = date_range
        filtered = filtered[
            (pd.to_datetime(filtered["expense_date"]) >= pd.to_datetime(start)) &
            (pd.to_datetime(filtered["expense_date"]) <= pd.to_datetime(end))
        ]

    st.caption(f"Showing {len(filtered)} of {len(df)} records")
    display_df = filtered[["id", "merchant", "expense_date", "amount", "category"]].rename(
        columns={"id": "ID", "merchant": "Merchant", "expense_date": "Date",
                 "amount": "Amount", "category": "Category"}
    )
    st.dataframe(display_df, use_container_width=True, hide_index=True)

    col1, col2 = st.columns([1, 1])
    with col1:
        csv_bytes = filtered.to_csv(index=False).encode("utf-8")
        st.download_button("⬇️ Export to CSV", data=csv_bytes,
                            file_name="expense_report.csv", mime="text/csv")

    with col2:
        ids_to_delete = st.multiselect("Select ID(s) to delete", filtered["id"].tolist())
        if st.button("🗑️ Delete Selected"):
            delete_expenses(ids_to_delete)
            st.success("Selected records deleted.")
            st.rerun()

    st.divider()
    st.markdown("**✏️ Edit a record**")
    edit_id = st.selectbox("Select record ID to edit", [None] + filtered["id"].tolist())
    if edit_id:
        row = df[df["id"] == edit_id].iloc[0]
        e1, e2, e3, e4 = st.columns(4)
        new_merchant = e1.text_input("Merchant", value=row["merchant"], key="edit_merchant")
        new_date = e2.date_input(
            "Date", value=datetime.strptime(row["expense_date"], "%Y-%m-%d").date(), key="edit_date"
        )
        new_amount = e3.number_input("Amount", min_value=0.0, value=float(row["amount"]), key="edit_amount")
        new_category = e4.selectbox(
            "Category", ALL_CATEGORIES,
            index=ALL_CATEGORIES.index(row["category"]) if row["category"] in ALL_CATEGORIES else len(ALL_CATEGORIES) - 1,
            key="edit_category",
        )
        if st.button("Update Record"):
            update_expense(edit_id, new_merchant, new_date.strftime("%Y-%m-%d"), new_amount, new_category)
            st.success("Record updated.")
            st.rerun()


def main():
    st.set_page_config(page_title="Expense Receipt Manager", page_icon="🧾", layout="wide")
    apply_custom_style()
    init_db()

    st.sidebar.title("🧾 Expense Manager")
    st.sidebar.caption("Agentic AI · OCR · EDA")
    page = st.sidebar.radio("Navigate", ["Upload Receipt", "Dashboard", "All Expenses"])
    st.sidebar.divider()
    st.sidebar.caption("Built with Streamlit, Pytesseract & Plotly")

    st.title(" Expense Receipt Manager")
    st.caption("Upload receipts, auto-extract details with OCR, and explore your spending through an interactive dashboard.")
    st.divider()

    if page == "Upload Receipt":
        page_upload()
    elif page == "Dashboard":
        page_dashboard()
    elif page == "All Expenses":
        page_expenses()


if __name__ == "__main__":
    main()

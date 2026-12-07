import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
from pathlib import Path
from datetime import date

# ============================================================
# MEDISTOCK AI — Clinical inventory intelligence prototype
# ============================================================

st.set_page_config(
    page_title="MediStock AI | Clinical Inventory Intelligence",
    page_icon="💊",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ---------- Paths and schema ----------
ROOT_DIR = Path(__file__).resolve().parent
DATA_DIR = ROOT_DIR / "data"
DATA_DIR.mkdir(exist_ok=True)
DATA_FILE = DATA_DIR / "inventory.csv"
ROOT_DATA_FILE = ROOT_DIR / "inventory.csv"

REQUIRED_COLUMNS = [
    "Facility", "Medicine", "Stock", "Daily_Consumption",
    "Days_To_Expiry", "Reorder_Level", "Lead_Time_Days", "Distance_KM"
]
NUMERIC_COLUMNS = REQUIRED_COLUMNS[2:]

SAMPLE_DATA = [
    ["Facility A", "Medicine X", 100, 20, 180, 80, 7, 5],
    ["Facility A", "Medicine Y", 500, 10, 240, 100, 5, 5],
    ["Facility A", "Medicine Z", 60, 15, 25, 80, 6, 5],
    ["Facility B", "Medicine X", 400, 15, 210, 100, 7, 12],
    ["Facility B", "Medicine Y", 80, 20, 150, 100, 5, 12],
    ["Facility B", "Medicine Z", 300, 10, 300, 80, 6, 12],
    ["Facility C", "Medicine X", 50, 10, 120, 70, 4, 20],
    ["Facility C", "Medicine Y", 250, 8, 90, 80, 5, 20],
    ["Facility C", "Medicine Z", 100, 5, 12, 40, 6, 20],
]

# ---------- Clinical visual system ----------
st.markdown("""
<style>
:root {
  --navy: #12304A;
  --blue: #1769AA;
  --pale: #EAF3FA;
  --ink: #1F2937;
  --muted: #64748B;
  --line: #DCE6EF;
  --green: #16835D;
  --amber: #B7791F;
  --red: #C53B43;
}
.stApp { background: #F6F9FC; color: var(--ink); }
[data-testid="stHeader"] { background: rgba(246,249,252,.92); }
.block-container { padding-top: 1.7rem; padding-bottom: 3rem; max-width: 1450px; }
h1, h2, h3 { color: var(--navy) !important; letter-spacing: -0.02em; }
h1 { font-weight: 760 !important; }
[data-testid="stSidebar"] { background: #EDF4F9; border-right: 1px solid #DCE6EF; }
[data-testid="stSidebar"] h1, [data-testid="stSidebar"] h2 { color: var(--navy) !important; }
[data-testid="stMetric"] {
  background: #FFFFFF; border: 1px solid var(--line); padding: 16px 18px;
  border-radius: 14px; box-shadow: 0 2px 8px rgba(18,48,74,.035);
}
[data-testid="stMetricLabel"] { color: #536779; }
[data-testid="stMetricValue"] { color: var(--navy); font-weight: 750; }
div.stButton > button, div.stDownloadButton > button, button[kind="primary"] {
  border-radius: 9px; font-weight: 650; border: 1px solid #1769AA;
}
div.stButton > button[kind="primary"], button[kind="primary"] {
  background: #1769AA; color: white;
}
div[data-testid="stForm"] {
  background: white; border: 1px solid var(--line); border-radius: 14px;
  padding: 18px;
}
div[data-testid="stAlert"] { border-radius: 10px; }
hr { border-color: var(--line); }
.small-muted { color: #64748B; font-size: .88rem; }
.hero {
  background: linear-gradient(110deg, #12304A 0%, #1769AA 100%);
  color: white; padding: 25px 28px; border-radius: 18px; margin-bottom: 20px;
}
.hero h1 { color: white !important; margin: 0; font-size: 2.1rem; }
.hero p { color: #E7F1F8; margin: 7px 0 0 0; }
.section-kicker {
  color: #1769AA; text-transform: uppercase; font-size: .75rem;
  font-weight: 800; letter-spacing: .09em;
}
</style>
""", unsafe_allow_html=True)


def validate_inventory(frame: pd.DataFrame) -> pd.DataFrame:
    """Validate and normalise inventory rows before they enter the app."""
    missing = [col for col in REQUIRED_COLUMNS if col not in frame.columns]
    if missing:
        raise ValueError("Missing required columns: " + ", ".join(missing))

    clean = frame[REQUIRED_COLUMNS].copy()
    for col in ["Facility", "Medicine"]:
        clean[col] = clean[col].astype(str).str.strip()
        if (clean[col] == "").any() or clean[col].str.lower().isin(["nan", "none"]).any():
            raise ValueError(f"{col} cannot be blank.")

    for col in NUMERIC_COLUMNS:
        clean[col] = pd.to_numeric(clean[col], errors="coerce")
    if clean[NUMERIC_COLUMNS].isna().any().any():
        raise ValueError("Numeric fields contain blank or invalid values.")
    if (clean[NUMERIC_COLUMNS] < 0).any().any():
        raise ValueError("Inventory values cannot be negative.")
    if clean.duplicated(subset=["Facility", "Medicine"]).any():
        raise ValueError("Each facility can have only one row per medicine.")

    integer_columns = ["Stock", "Days_To_Expiry", "Reorder_Level", "Lead_Time_Days"]
    for col in integer_columns:
        if not np.all(np.isclose(clean[col], np.round(clean[col]))):
            raise ValueError(f"{col} must contain whole numbers.")
        clean[col] = clean[col].astype(int)
    return clean.reset_index(drop=True)


def load_initial_data():
    """Prefer data/inventory.csv, then root inventory.csv, otherwise demo rows."""
    if DATA_FILE.exists():
        return validate_inventory(pd.read_csv(DATA_FILE)), "CSV: data/inventory.csv"
    if ROOT_DATA_FILE.exists():
        return validate_inventory(pd.read_csv(ROOT_DATA_FILE)), "CSV: inventory.csv"
    demo = pd.DataFrame(SAMPLE_DATA, columns=REQUIRED_COLUMNS)
    save_inventory(demo)
    return validate_inventory(demo), "Built-in demonstration data"


def save_inventory(frame: pd.DataFrame):
    """Save to the app's canonical data path (ephemeral on hosted local storage)."""
    clean = validate_inventory(frame)
    DATA_FILE.parent.mkdir(parents=True, exist_ok=True)
    clean.to_csv(DATA_FILE, index=False)


def calculate_predictions(frame: pd.DataFrame) -> pd.DataFrame:
    result = frame.copy()
    result["Days_Remaining"] = np.where(
        result["Daily_Consumption"] > 0,
        result["Stock"] / result["Daily_Consumption"],
        np.inf,
    )

    def classify(row):
        if row["Daily_Consumption"] <= 0:
            return "Needs data"
        if row["Days_Remaining"] <= row["Lead_Time_Days"]:
            return "Critical"
        if row["Stock"] <= row["Reorder_Level"]:
            return "High"
        if row["Days_Remaining"] <= row["Lead_Time_Days"] + 3:
            return "Warning"
        return "Safe"

    result["Risk"] = result.apply(classify, axis=1)
    result["Recommended_Action"] = result["Risk"].map({
        "Critical": "Escalate for urgent replenishment review",
        "High": "Review and prepare a purchase order",
        "Warning": "Monitor daily and confirm supplier lead time",
        "Safe": "No immediate action indicated",
        "Needs data": "Record a reliable daily consumption value",
    })
    return result


def calculate_expiry(frame: pd.DataFrame, threshold: int = 30) -> pd.DataFrame:
    result = frame.copy()
    result["Expiry_Status"] = np.where(
        result["Days_To_Expiry"] <= threshold, "Near expiry", "Not near expiry"
    )
    result["Estimated_Units_At_Risk"] = np.where(
        result["Expiry_Status"] == "Near expiry", result["Stock"], 0
    )
    return result


def calculate_procurement(frame: pd.DataFrame, safety_days: int = 7) -> pd.DataFrame:
    result = calculate_predictions(frame)
    result["Target_Stock"] = np.ceil(
        (result["Lead_Time_Days"] + safety_days) * result["Daily_Consumption"]
    )
    result["Suggested_Order"] = np.maximum(
        0, result["Target_Stock"] - result["Stock"]
    ).astype(int)
    result["Procurement_Priority"] = result["Risk"].map({
        "Critical": "Urgent", "High": "High", "Warning": "Medium",
        "Safe": "Low", "Needs data": "Review data",
    })
    return result


def calculate_redistribution(frame: pd.DataFrame) -> pd.DataFrame:
    predicted = calculate_predictions(frame)
    recommendations = []
    for medicine in predicted["Medicine"].unique():
        group = predicted[predicted["Medicine"] == medicine]
        donors = group[
            (group["Days_Remaining"] > group["Lead_Time_Days"] + 3)
            & (group["Daily_Consumption"] > 0)
        ].copy().sort_values("Days_Remaining", ascending=False)
        receivers = group[
            group["Risk"].isin(["Critical", "High", "Warning"])
        ].copy().sort_values("Days_Remaining")

        donor_available = {}
        for idx, donor in donors.iterrows():
            protected = max(
                float(donor["Reorder_Level"]),
                (float(donor["Lead_Time_Days"]) + 3) * float(donor["Daily_Consumption"]),
            )
            donor_available[idx] = max(0.0, float(donor["Stock"]) - protected)

        for _, receiver in receivers.iterrows():
            required = max(
                0.0,
                (float(receiver["Lead_Time_Days"]) + 3)
                * float(receiver["Daily_Consumption"]) - float(receiver["Stock"]),
            )
            for donor_idx, donor in donors.iterrows():
                available = donor_available[donor_idx]
                transfer = min(required, available)
                if transfer >= 1:
                    units = int(np.floor(transfer))
                    recommendations.append({
                        "Medicine": medicine,
                        "From Facility": donor["Facility"],
                        "To Facility": receiver["Facility"],
                        "Suggested Units": units,
                        "Approx. Distance (km)": round(
                            float(donor["Distance_KM"]) + float(receiver["Distance_KM"]), 1
                        ),
                        "Approval": "Requires authorised review",
                    })
                    donor_available[donor_idx] -= units
                    required -= units
                if required < 1:
                    break
    return pd.DataFrame(recommendations)


# ---------- Session state ----------
if "inventory" not in st.session_state:
    try:
        st.session_state.inventory, st.session_state.data_source = load_initial_data()
        st.session_state.data_load_error = None
    except Exception as exc:
        st.session_state.inventory = pd.DataFrame(columns=REQUIRED_COLUMNS)
        st.session_state.data_source = "Not loaded"
        st.session_state.data_load_error = str(exc)

df = st.session_state.inventory.copy()

# ---------- Sidebar ----------
st.sidebar.markdown("## 💊 MediStock AI")
st.sidebar.caption("Clinical inventory intelligence")
page = st.sidebar.radio(
    "WORKSPACE",
    [
        "Overview", "Inventory management", "Stockout risk",
        "Expiry intelligence", "Redistribution", "Procurement",
        "Import / export data",
    ],
)
st.sidebar.divider()
st.sidebar.markdown("**Data source**")
st.sidebar.caption(st.session_state.data_source)
st.sidebar.info(
    "Prototype only. Verify stock, consumption, expiry and all recommendations "
    "with authorised healthcare and supply-chain staff."
)

# ---------- Header ----------
st.markdown("""
<div class="hero">
  <div class="section-kicker" style="color:#C8E4F7;">MEDICINE SUPPLY INTELLIGENCE</div>
  <h1>💊 MediStock AI</h1>
  <p>Preventing essential medicine stockouts before they happen.</p>
</div>
""", unsafe_allow_html=True)

if st.session_state.data_load_error:
    st.error(f"Could not load inventory: {st.session_state.data_load_error}")
    st.stop()

st.warning(
    "Data provenance check: this prototype reads a CSV file. Confirm whether its "
    "records are simulated or verified operational data before presenting results as real."
)

if df.empty:
    st.info("No inventory records yet. Add a medicine record or import a CSV to begin.")

# ---------- Overview ----------
if page == "Overview":
    st.markdown('<div class="section-kicker">At a glance</div>', unsafe_allow_html=True)
    pred = calculate_predictions(df) if not df.empty else pd.DataFrame()
    exp = calculate_expiry(df) if not df.empty else pd.DataFrame()

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Total stock units", f"{int(df['Stock'].sum()):,}" if not df.empty else "0")
    c2.metric("Facilities", int(df["Facility"].nunique()) if not df.empty else 0)
    c3.metric("Medicines tracked", int(df["Medicine"].nunique()) if not df.empty else 0)
    critical = int((pred["Risk"] == "Critical").sum()) if not df.empty else 0
    c4.metric("Critical stock alerts", critical)

    st.divider()
    left, right = st.columns([1.35, 1])
    with left:
        st.subheader("Inventory risk distribution")
        if not df.empty:
            risk_order = ["Critical", "High", "Warning", "Safe", "Needs data"]
            counts = pred["Risk"].value_counts().reindex(risk_order, fill_value=0)
            chart_df = counts.rename_axis("Risk level").reset_index(name="Records")
            fig = px.bar(
                chart_df, x="Risk level", y="Records", color="Risk level",
                color_discrete_map={
                    "Critical": "#C53B43", "High": "#D97706",
                    "Warning": "#EAB308", "Safe": "#16835D",
                    "Needs data": "#64748B",
                },
            )
            fig.update_layout(
                plot_bgcolor="white", paper_bgcolor="white",
                margin=dict(l=10, r=10, t=20, b=10), showlegend=False,
                xaxis_title="", yaxis_title="Inventory records",
            )
            st.plotly_chart(fig, use_container_width=True)
        else:
            st.caption("Add or import inventory to see risk distribution.")
    with right:
        st.subheader("Expiry watch")
        if not df.empty:
            near = int((exp["Expiry_Status"] == "Near expiry").sum())
            units = int(exp["Estimated_Units_At_Risk"].sum())
            st.metric("Records within 30 days", near)
            st.metric("Units potentially affected", f"{units:,}")
            st.caption("Expiry is currently represented as days remaining per inventory row, not batch-level expiry dates.")
        else:
            st.caption("No expiry data available.")

    st.subheader("Items requiring attention")
    if not df.empty:
        attention = pred[pred["Risk"].isin(["Critical", "High", "Warning", "Needs data"])]
        if attention.empty:
            st.success("No stock-risk records require attention under the current rules.")
        else:
            show = attention.copy()
            show["Days_Remaining"] = show["Days_Remaining"].replace(np.inf, np.nan).round(1)
            st.dataframe(
                show[["Facility", "Medicine", "Stock", "Daily_Consumption",
                      "Days_Remaining", "Risk", "Recommended_Action"]],
                use_container_width=True, hide_index=True,
            )

# ---------- Inventory management ----------
elif page == "Inventory management":
    st.subheader("Inventory management")
    st.caption("Add stock records, receive deliveries, issue stock and review current quantities.")

    with st.expander("＋ Add a medicine record", expanded=False):
        with st.form("add_record_form", clear_on_submit=True):
            a, b = st.columns(2)
            facility = a.text_input("Facility name")
            medicine = b.text_input("Medicine name")
            c1, c2, c3, c4 = st.columns(4)
            stock = c1.number_input("Current stock (units)", min_value=0, step=1)
            consumption = c2.number_input("Average daily use", min_value=0.0, step=1.0)
            expiry = c3.number_input("Days to expiry", min_value=0, step=1)
            reorder = c4.number_input("Reorder level", min_value=0, step=1)
            c5, c6 = st.columns(2)
            lead = c5.number_input("Supplier lead time (days)", min_value=0, step=1)
            distance = c6.number_input("Distance value (km)", min_value=0.0, step=1.0)
            add = st.form_submit_button("Add medicine", type="primary")
            if add:
                if not facility.strip() or not medicine.strip():
                    st.error("Enter both a facility name and medicine name.")
                elif ((df["Facility"].str.casefold() == facility.strip().casefold()) &
                      (df["Medicine"].str.casefold() == medicine.strip().casefold())).any():
                    st.error("This medicine already has a record at that facility.")
                else:
                    new = pd.DataFrame([{
                        "Facility": facility.strip(), "Medicine": medicine.strip(),
                        "Stock": stock, "Daily_Consumption": consumption,
                        "Days_To_Expiry": expiry, "Reorder_Level": reorder,
                        "Lead_Time_Days": lead, "Distance_KM": distance,
                    }])
                    updated = pd.concat([df, new], ignore_index=True)
                    save_inventory(updated)
                    st.session_state.inventory = validate_inventory(updated)
                    st.success("Medicine record added.")
                    st.rerun()

    if not df.empty:
        st.markdown("#### Receive or issue stock")
        with st.form("stock_transaction_form"):
            facilities = sorted(df["Facility"].unique().tolist())
            selected_facility = st.selectbox("Facility", facilities)
            meds = sorted(df.loc[df["Facility"] == selected_facility, "Medicine"].tolist())
            selected_medicine = st.selectbox("Medicine", meds)
            operation = st.radio("Transaction type", ["Receive stock", "Issue stock"], horizontal=True)
            quantity = st.number_input("Quantity (units)", min_value=1, step=1)
            update = st.form_submit_button("Apply stock transaction", type="primary")
            if update:
                mask = (df["Facility"] == selected_facility) & (df["Medicine"] == selected_medicine)
                idx = df[mask].index[0]
                current = int(df.loc[idx, "Stock"])
                if operation == "Issue stock" and quantity > current:
                    st.error(f"Cannot issue {quantity} units; only {current} are available.")
                else:
                    updated = df.copy()
                    updated.loc[idx, "Stock"] = (
                        current + quantity if operation == "Receive stock" else current - quantity
                    )
                    save_inventory(updated)
                    st.session_state.inventory = validate_inventory(updated)
                    st.success("Stock transaction saved.")
                    st.rerun()

        st.markdown("#### Edit inventory details")
        with st.form("edit_record_form"):
            options = {
                f"{row.Facility} — {row.Medicine}": idx
                for idx, row in df.iterrows()
            }
            chosen = st.selectbox("Select record", list(options.keys()))
            edit_idx = options[chosen]
            row = df.loc[edit_idx]
            e1, e2, e3, e4 = st.columns(4)
            edit_consumption = e1.number_input("Daily consumption", min_value=0.0, value=float(row["Daily_Consumption"]), step=1.0)
            edit_expiry = e2.number_input("Days to expiry", min_value=0, value=int(row["Days_To_Expiry"]), step=1)
            edit_reorder = e3.number_input("Reorder level", min_value=0, value=int(row["Reorder_Level"]), step=1)
            edit_lead = e4.number_input("Lead time (days)", min_value=0, value=int(row["Lead_Time_Days"]), step=1)
            save_edit = st.form_submit_button("Save record details")
            if save_edit:
                updated = df.copy()
                updated.loc[edit_idx, "Daily_Consumption"] = edit_consumption
                updated.loc[edit_idx, "Days_To_Expiry"] = edit_expiry
                updated.loc[edit_idx, "Reorder_Level"] = edit_reorder
                updated.loc[edit_idx, "Lead_Time_Days"] = edit_lead
                save_inventory(updated)
                st.session_state.inventory = validate_inventory(updated)
                st.success("Record details updated.")
                st.rerun()

        st.markdown("#### Current inventory")
        st.dataframe(df, use_container_width=True, hide_index=True)
        st.download_button(
            "Download current inventory CSV",
            df.to_csv(index=False).encode("utf-8"),
            "medistock_inventory.csv", "text/csv",
        )

# ---------- Stockout risk ----------
elif page == "Stockout risk":
    st.subheader("Stockout risk assessment")
    st.caption("Transparent baseline estimate from stock on hand, average daily consumption and supplier lead time. This is not a trained ML forecast.")
    if not df.empty:
        result = calculate_predictions(df)
        result["Days_Remaining"] = result["Days_Remaining"].replace(np.inf, np.nan).round(1)
        st.dataframe(
            result[["Facility", "Medicine", "Stock", "Daily_Consumption",
                    "Days_Remaining", "Lead_Time_Days", "Risk", "Recommended_Action"]],
            use_container_width=True, hide_index=True,
        )
        st.download_button(
            "Download stock risk report",
            result.to_csv(index=False).encode("utf-8"),
            "medistock_stock_risk.csv", "text/csv",
        )
        st.info("Formula: estimated days remaining = current stock ÷ average daily consumption. Risk compares this estimate with supplier lead time and reorder level.")

# ---------- Expiry intelligence ----------
elif page == "Expiry intelligence":
    st.subheader("Expiry intelligence")
    threshold = st.slider("Show records expiring within (days)", 7, 180, 30)
    if not df.empty:
        result = calculate_expiry(df, threshold)
        expiring = result[result["Expiry_Status"] == "Near expiry"].sort_values("Days_To_Expiry")
        if expiring.empty:
            st.success("No records meet the selected expiry threshold.")
        else:
            st.warning(f"{len(expiring)} records are within {threshold} days of expiry.")
            st.dataframe(
                expiring[["Facility", "Medicine", "Stock", "Days_To_Expiry",
                          "Estimated_Units_At_Risk"]],
                use_container_width=True, hide_index=True,
            )
        fig = px.bar(
            result, x="Medicine", y="Stock", color="Facility", barmode="group",
            title="Stock quantity by medicine and facility",
        )
        fig.update_layout(plot_bgcolor="white", paper_bgcolor="white")
        st.plotly_chart(fig, use_container_width=True)
        st.caption("Current prototype tracks days to expiry at record level. A production system should track batch numbers and actual expiry dates.")

# ---------- Redistribution ----------
elif page == "Redistribution":
    st.subheader("Inter-facility redistribution")
    st.caption("Identifies possible donor and receiver facilities for the same medicine.")
    if not df.empty:
        suggestions = calculate_redistribution(df)
        if suggestions.empty:
            st.info("No potential transfers identified under the current stock-protection rules.")
        else:
            st.dataframe(suggestions, use_container_width=True, hide_index=True)
            st.download_button(
                "Download redistribution suggestions",
                suggestions.to_csv(index=False).encode("utf-8"),
                "medistock_redistribution.csv", "text/csv",
            )
        st.warning("Suggestions are not transfer orders. Confirm batch expiry, storage and cold-chain conditions, local rules, transport feasibility and authorised approval before moving medicines.")

# ---------- Procurement ----------
elif page == "Procurement":
    st.subheader("Replenishment planning")
    safety_days = st.slider("Safety stock buffer (days)", 1, 30, 7)
    if not df.empty:
        result = calculate_procurement(df, safety_days)
        st.dataframe(
            result[["Facility", "Medicine", "Stock", "Daily_Consumption",
                    "Lead_Time_Days", "Target_Stock", "Suggested_Order",
                    "Procurement_Priority"]],
            use_container_width=True, hide_index=True,
        )
        st.download_button(
            "Download procurement plan",
            result.to_csv(index=False).encode("utf-8"),
            "medistock_procurement_plan.csv", "text/csv",
        )
        st.caption("Target stock = daily consumption × (supplier lead time + selected safety buffer). Validate quantities against budgets, supplier minimums and local procurement policy.")

# ---------- Import / export ----------
elif page == "Import / export data":
    st.subheader("Import and export inventory data")
    st.write("Upload a CSV containing the required inventory columns. The uploaded file replaces the current in-app inventory after validation.")
    st.code(", ".join(REQUIRED_COLUMNS), language="text")
    uploaded = st.file_uploader("Choose inventory CSV", type=["csv"])
    if uploaded is not None:
        try:
            incoming = validate_inventory(pd.read_csv(uploaded))
            st.success(f"Validated {len(incoming)} inventory records.")
            st.dataframe(incoming, use_container_width=True, hide_index=True)
            if st.button("Replace current inventory with uploaded CSV", type="primary"):
                save_inventory(incoming)
                st.session_state.inventory = incoming
                st.session_state.data_source = f"User-uploaded CSV ({len(incoming)} records)"
                st.success("Inventory replaced for this app instance.")
                st.rerun()
        except Exception as exc:
            st.error(f"CSV validation failed: {exc}")

    if not df.empty:
        st.download_button(
            "Export current inventory",
            df.to_csv(index=False).encode("utf-8"),
            "medistock_inventory_export.csv", "text/csv",
        )

# ---------- Footer ----------
st.divider()
st.caption(
    "MediStock AI • Educational prototype • Not a clinical decision-support system. "
    "Do not upload patient-identifiable information. Local CSV writes on hosted "
    "Streamlit deployments are not a reliable permanent database."
)

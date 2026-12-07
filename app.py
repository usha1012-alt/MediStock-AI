import streamlit as st
import pandas as pd
import numpy as np
from pathlib import Path
from datetime import date, timedelta
import plotly.express as px

# ============================================================
# MEDISTOCK AI - DEMONSTRATION WEB APPLICATION
# ============================================================

st.set_page_config(
    page_title="MediStock AI",
    page_icon="💊",
    layout="wide",
    initial_sidebar_state="expanded"
)

DATA_DIR = Path("data")
DATA_DIR.mkdir(exist_ok=True)
DATA_FILE = DATA_DIR / "inventory.csv"

REQUIRED_COLUMNS = [
    "Facility", "Medicine", "Stock", "Daily_Consumption",
    "Days_To_Expiry", "Reorder_Level", "Lead_Time_Days", "Distance_KM"
]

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

def create_sample_data():
    if not DATA_FILE.exists():
        pd.DataFrame(SAMPLE_DATA, columns=REQUIRED_COLUMNS).to_csv(DATA_FILE, index=False)

def load_data():
    create_sample_data()
    df = pd.read_csv(DATA_FILE)
    missing = [c for c in REQUIRED_COLUMNS if c not in df.columns]
    if missing:
        st.error(f"Inventory file is missing columns: {', '.join(missing)}")
        st.stop()
    for col in REQUIRED_COLUMNS[2:]:
        df[col] = pd.to_numeric(df[col], errors="coerce")
    if df[REQUIRED_COLUMNS[2:]].isna().any().any():
        st.error("Some numeric inventory values are blank or invalid. Please correct data/inventory.csv.")
        st.stop()
    if (df[REQUIRED_COLUMNS[2:]] < 0).any().any():
        st.error("Inventory numbers cannot be negative.")
        st.stop()
    if df.duplicated(subset=["Facility", "Medicine"]).any():
        st.error("Each facility should have only one row per medicine. Please remove duplicate rows.")
        st.stop()
    return df

def save_data(df):
    df.to_csv(DATA_FILE, index=False)

def calculate_predictions(df):
    result = df.copy()
    result["Days_Remaining"] = np.where(
        result["Daily_Consumption"] > 0,
        result["Stock"] / result["Daily_Consumption"],
        np.inf
    )

    def risk(row):
        if row["Daily_Consumption"] == 0:
            return "No consumption data"
        if row["Days_Remaining"] <= row["Lead_Time_Days"]:
            return "Critical"
        if row["Stock"] <= row["Reorder_Level"]:
            return "High"
        if row["Days_Remaining"] <= row["Lead_Time_Days"] + 3:
            return "Warning"
        return "Safe"

    result["Risk"] = result.apply(risk, axis=1)
    result["Recommended_Action"] = result["Risk"].map({
        "Critical": "Urgent replenishment review",
        "High": "Prepare a purchase order",
        "Warning": "Monitor stock closely",
        "Safe": "No immediate action",
        "No consumption data": "Check consumption records"
    })
    return result

def calculate_expiry(df, threshold=30):
    result = df.copy()
    result["Expiry_Status"] = np.where(
        result["Days_To_Expiry"] <= threshold, "Near expiry", "Not near expiry"
    )
    result["Estimated_Units_At_Risk"] = np.where(
        result["Days_To_Expiry"] <= threshold, result["Stock"], 0
    )
    return result

def calculate_redistribution(df):
    predictions = calculate_predictions(df)
    recommendations = []
    for medicine in predictions["Medicine"].dropna().unique():
        group = predictions[predictions["Medicine"] == medicine].copy()
        donors = group[group["Days_Remaining"] > group["Lead_Time_Days"] + 3].copy()
        receivers = group[group["Risk"].isin(["Critical", "High", "Warning"])].copy()

        donors = donors.sort_values("Days_Remaining", ascending=False)
        receivers = receivers.sort_values("Days_Remaining", ascending=True)

        donor_stock = {idx: float(row["Stock"]) for idx, row in donors.iterrows()}
        for ridx, receiver in receivers.iterrows():
            needed = max(0.0, float(receiver["Reorder_Level"]) - float(receiver["Stock"]))
            if needed <= 0:
                needed = max(0.0, (float(receiver["Lead_Time_Days"]) + 3) *
                             float(receiver["Daily_Consumption"]) - float(receiver["Stock"]))
            for didx, donor in donors.iterrows():
                available = max(0.0, donor_stock[didx] -
                                max(float(donor["Reorder_Level"]),
                                    (float(donor["Lead_Time_Days"]) + 3) *
                                    float(donor["Daily_Consumption"])))
                transfer = min(needed, available)
                if transfer > 0:
                    recommendations.append({
                        "Medicine": medicine,
                        "From Facility": donor["Facility"],
                        "To Facility": receiver["Facility"],
                        "Suggested Units": int(transfer),
                        "Approx. Distance (km)": donor["Distance_KM"] + receiver["Distance_KM"],
                        "Note": "Verify expiry, storage conditions and authorisation before any transfer."
                    })
                    donor_stock[didx] -= transfer
                    needed -= transfer
                if needed <= 0:
                    break
    return pd.DataFrame(recommendations)

def calculate_procurement(df):
    result = calculate_predictions(df)
    # Target coverage: supplier lead time plus 7 days of safety stock.
    result["Target_Stock"] = (
        (result["Lead_Time_Days"] + 7) * result["Daily_Consumption"]
    )
    result["Suggested_Order"] = np.maximum(
        0, np.ceil(result["Target_Stock"] - result["Stock"])
    ).astype(int)
    result["Procurement_Priority"] = result["Risk"].map({
        "Critical": "Urgent", "High": "High", "Warning": "Medium",
        "Safe": "Low", "No consumption data": "Review data"
    })
    return result

# Load data on each rerun so changes persist in the CSV file.
if "inventory" not in st.session_state:
    st.session_state.inventory = load_data()

df = st.session_state.inventory

# Sidebar navigation
st.sidebar.title("💊 MediStock AI")
st.sidebar.caption("Medicine Supply Intelligence")
page = st.sidebar.radio(
    "Navigate",
    ["Dashboard", "Inventory Management", "Stockout Prediction",
     "Expiry Intelligence", "Smart Redistribution", "Smart Procurement"]
)
st.sidebar.divider()
st.sidebar.caption("Prototype uses simulated data. Verify all recommendations with authorised healthcare and supply-chain staff.")

st.title("💊 MediStock AI")
st.caption("Preventing essential medicine stockouts before they happen")

if page == "Dashboard":
    predictions = calculate_predictions(df)
    expiry = calculate_expiry(df)
    critical_count = int((predictions["Risk"] == "Critical").sum())
    near_expiry_count = int((expiry["Expiry_Status"] == "Near expiry").sum())
    total_units = int(df["Stock"].sum())
    facility_count = int(df["Facility"].nunique())
    medicine_count = int(df["Medicine"].nunique())

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Total stock units", f"{total_units:,}")
    c2.metric("Facilities", facility_count)
    c3.metric("Medicines tracked", medicine_count)
    c4.metric("Critical stock alerts", critical_count, delta_color="inverse")

    st.subheader("Stock risk overview")
    risk_counts = predictions["Risk"].value_counts().rename_axis("Risk").reset_index(name="Medicines")
    fig = px.bar(risk_counts, x="Risk", y="Medicines", color="Risk",
                 title="Inventory records by stockout risk")
    st.plotly_chart(fig, use_container_width=True)

    st.subheader("Items requiring attention")
    attention = predictions[predictions["Risk"].isin(["Critical", "High", "Warning"])]
    if attention.empty:
        st.success("No stockout alerts in the current demonstration data.")
    else:
        st.dataframe(attention[["Facility", "Medicine", "Stock", "Daily_Consumption",
                                "Days_Remaining", "Risk", "Recommended_Action"]],
                     use_container_width=True, hide_index=True)
    st.info(f"{near_expiry_count} inventory records are within 30 days of expiry.")

elif page == "Inventory Management":
    st.subheader("Inventory Management")
    st.write("View, add, receive or issue medicine stock.")

    with st.expander("➕ Add a medicine record"):
        with st.form("add_medicine_form"):
            a, b = st.columns(2)
            facility = a.text_input("Facility name")
            medicine = b.text_input("Medicine name")
            c, d, e, f = st.columns(4)
            stock = c.number_input("Current stock", min_value=0, step=1)
            consumption = d.number_input("Daily consumption", min_value=0.0, step=1.0)
            expiry_days = e.number_input("Days to expiry", min_value=0, step=1)
            reorder = f.number_input("Reorder level", min_value=0, step=1)
            g, h = st.columns(2)
            lead = g.number_input("Supplier lead time (days)", min_value=0, step=1)
            distance = h.number_input("Distance value (km)", min_value=0.0, step=1.0)
            submitted = st.form_submit_button("Add record")
            if submitted:
                if not facility.strip() or not medicine.strip():
                    st.error("Enter both a facility name and medicine name.")
                elif ((df["Facility"].str.casefold() == facility.strip().casefold()) &
                      (df["Medicine"].str.casefold() == medicine.strip().casefold())).any():
                    st.error("This medicine already has a record at that facility.")
                else:
                    new_row = pd.DataFrame([{
                        "Facility": facility.strip(), "Medicine": medicine.strip(),
                        "Stock": stock, "Daily_Consumption": consumption,
                        "Days_To_Expiry": expiry_days, "Reorder_Level": reorder,
                        "Lead_Time_Days": lead, "Distance_KM": distance
                    }])
                    st.session_state.inventory = pd.concat([df, new_row], ignore_index=True)
                    save_data(st.session_state.inventory)
                    st.success("Medicine record added.")
                    st.rerun()

    st.markdown("#### Receive or issue stock")
    with st.form("stock_update_form"):
        facilities = sorted(df["Facility"].unique().tolist())
        selected_facility = st.selectbox("Facility", facilities)
        available_meds = sorted(df[df["Facility"] == selected_facility]["Medicine"].unique())
        selected_medicine = st.selectbox("Medicine", available_meds)
        operation = st.radio("Transaction", ["Receive stock", "Issue stock"], horizontal=True)
        quantity = st.number_input("Quantity", min_value=1, step=1)
        update = st.form_submit_button("Update inventory")
        if update:
            mask = ((df["Facility"] == selected_facility) &
                    (df["Medicine"] == selected_medicine))
            idx = df[mask].index[0]
            current = int(df.loc[idx, "Stock"])
            if operation == "Issue stock" and quantity > current:
                st.error(f"Cannot issue {quantity}; only {current} units are available.")
            else:
                df.loc[idx, "Stock"] = current + quantity if operation == "Receive stock" else current - quantity
                st.session_state.inventory = df
                save_data(df)
                st.success("Inventory updated and saved.")
                st.rerun()

    st.markdown("#### Current inventory")
    st.dataframe(df, use_container_width=True, hide_index=True)
    csv = df.to_csv(index=False).encode("utf-8")
    st.download_button("Download inventory CSV", csv, "inventory.csv", "text/csv")

elif page == "Stockout Prediction":
    st.subheader("Stockout Prediction")
    st.write("A transparent baseline estimate based on current stock, average daily consumption and supplier lead time.")
    result = calculate_predictions(df)
    view = result.copy()
    view["Days_Remaining"] = view["Days_Remaining"].replace(np.inf, np.nan)
    st.dataframe(view[["Facility", "Medicine", "Stock", "Daily_Consumption",
                       "Days_Remaining", "Lead_Time_Days", "Risk", "Recommended_Action"]],
                 use_container_width=True, hide_index=True)
    st.caption("Days remaining = current stock ÷ average daily consumption. This is a simple estimate, not a trained machine-learning forecast.")
    st.download_button("Download prediction results",
                       result.to_csv(index=False).encode("utf-8"),
                       "stockout_predictions.csv", "text/csv")

elif page == "Expiry Intelligence":
    st.subheader("Expiry Intelligence")
    threshold = st.slider("Show medicines expiring within how many days?", 7, 180, 30)
    result = calculate_expiry(df, threshold)
    expiring = result[result["Expiry_Status"] == "Near expiry"].sort_values("Days_To_Expiry")
    if expiring.empty:
        st.success("No records meet this expiry threshold.")
    else:
        st.warning(f"{len(expiring)} inventory records are within {threshold} days of expiry.")
        st.dataframe(expiring[["Facility", "Medicine", "Stock", "Days_To_Expiry",
                               "Estimated_Units_At_Risk"]],
                     use_container_width=True, hide_index=True)
    fig = px.bar(result, x="Medicine", y="Stock", color="Facility",
                 title="Stock quantities by medicine and facility")
    st.plotly_chart(fig, use_container_width=True)
    st.caption("Expiry is represented as days remaining for each inventory record in this simulated dataset. Real systems should track batch-level expiry dates.")

elif page == "Smart Redistribution":
    st.subheader("Smart Redistribution")
    st.write("Suggests possible transfers where one facility may have surplus stock and another may face a shortage.")
    recommendations = calculate_redistribution(df)
    if recommendations.empty:
        st.info("No suitable transfer recommendations were identified in the current data.")
    else:
        st.dataframe(recommendations, use_container_width=True, hide_index=True)
        st.download_button("Download transfer suggestions",
                           recommendations.to_csv(index=False).encode("utf-8"),
                           "redistribution_suggestions.csv", "text/csv")
    st.warning("These are simulated suggestions only. Confirm batch expiry, cold-chain/storage requirements, local rules, transport feasibility and authorised approval before transferring any medicine.")

elif page == "Smart Procurement":
    st.subheader("Smart Procurement")
    st.write("Estimates replenishment quantities using supplier lead time plus a 7-day demonstration safety buffer.")
    result = calculate_procurement(df)
    st.dataframe(result[["Facility", "Medicine", "Stock", "Daily_Consumption",
                         "Lead_Time_Days", "Target_Stock", "Suggested_Order",
                         "Procurement_Priority"]],
                 use_container_width=True, hide_index=True)
    st.caption("Target stock = daily consumption × (supplier lead time + 7 safety days). Suggested order = target stock − current stock, with a minimum of zero.")
    st.download_button("Download procurement plan",
                       result.to_csv(index=False).encode("utf-8"),
                       "procurement_plan.csv", "text/csv")

st.sidebar.divider()
st.sidebar.caption("MediStock AI • Educational prototype")

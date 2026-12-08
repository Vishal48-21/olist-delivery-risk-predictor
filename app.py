import streamlit as st
import pandas as pd
import numpy as np
import joblib

st.set_page_config(page_title="Olist Order Delay & Churn Risk Predictor", layout="wide")
st.title("E-Commerce Delivery Delay & Low-Review Risk Scorer")
st.caption("Two-Stage LightGBM Pipeline | Leak-Free Temporal Feature Engineering")

@st.cache_resource
def load_artifacts():
    return joblib.load("olist_risk_artifacts.joblib")

art = load_artifacts()

col1, col2, col3 = st.columns(3)

with col1:
    st.subheader("Order & Product")
    category = st.selectbox("Product Category", art['categories'])
    item_count = st.number_input("Item Count", 1, 20, 1)
    total_price = st.number_input("Order Price (BRL)", 5.0, 5000.0, 120.0)
    total_freight = st.number_input("Freight Cost (BRL)", 0.0, 500.0, 22.0)
    weight_g = st.number_input("Total Weight (g)", 50, 30000, 800)
    volume_cm3 = st.number_input("Total Volume (cm³)", 100, 200000, 4000)

with col2:
    st.subheader("Geography & SLA")
    seller_state = st.selectbox("Seller State", art['states'], index=art['states'].index('SP') if 'SP' in art['states'] else 0)
    customer_state = st.selectbox("Customer State", art['states'], index=art['states'].index('RJ') if 'RJ' in art['states'] else 0)
    distance_km = st.slider("Haversine Distance (km)", 5, 3500, 450)
    est_window_days = st.slider("Promised Delivery Window (days)", 3, 45, 14)
    dispatch_window_days = st.slider("Seller Dispatch SLA (days)", 1, 14, 4)

with col3:
    st.subheader("Seller Track Record")
    seller_orders = st.number_input("Seller Past Orders", 0, 2000, 45)
    seller_late_rate = st.slider("Seller Historical Late Rate", 0.0, 1.0, 0.08, 0.01)
    seller_handover = st.slider("Seller Avg Carrier Handover (days)", 0.5, 15.0, 2.5, 0.5)
    seller_rating = st.slider("Seller Past Avg Rating (1-5)", 1.0, 5.0, 4.2, 0.1)
    payment_type = st.selectbox("Payment Type", ["credit_card", "boleto", "voucher", "debit_card"])

if st.button("Predict Order Risk", type="primary"):
    row = pd.DataFrame([{
        'item_count': item_count,
        'total_price': total_price,
        'total_freight': total_freight,
        'total_weight_g': weight_g,
        'total_volume_cm3': volume_cm3,
        'total_payment': total_price + total_freight,
        'max_installments': 3,
        'distance_km': distance_km,
        'same_state': int(seller_state == customer_state),
        'purchase_hour': 14,
        'purchase_dayofweek': 2,
        'is_weekend': 0,
        'purchase_month': 6,
        'approval_hours': 0.5,
        'seller_dispatch_window_days': dispatch_window_days,
        'estimated_delivery_window_days': est_window_days,
        'freight_ratio': total_freight / (total_price + 1e-5),
        'freight_per_km': total_freight / (distance_km + 1.0),
        'weight_per_item': weight_g / item_count,
        'density_g_per_cm3': weight_g / (volume_cm3 + 1.0),
        'seller_past_order_count': seller_orders,
        'seller_past_late_rate': seller_late_rate,
        'seller_past_delay_days': (seller_late_rate - 0.08) * 10.0,
        'route_past_late_rate': seller_late_rate,
        'seller_recent_late_rate': seller_late_rate,
        'seller_past_handover_days': seller_handover,
        'main_category': category,
        'payment_type': payment_type,
        'customer_state': customer_state,
        'seller_state': seller_state
    }])

    for c in art['cat_cols']:
        row[c] = row[c].astype('category')

    late_prob = float(art['model_delay'].predict_proba(row[art['feature_cols_v2']])[:, 1][0])
    row['pred_late_prob'] = late_prob
    row['seller_past_review_score'] = seller_rating
    low_rev_prob = float(art['model_review'].predict_proba(row[art['feature_cols_stage2']])[:, 1][0])

    st.divider()
    m1, m2, m3 = st.columns(3)
    m1.metric("Late Delivery Risk", f"{late_prob:.1%}")
    m2.metric("1–2 Star Review Risk", f"{low_rev_prob:.1%}")
    action = "Intervene: Priority Carrier / Proactive Alert" if (late_prob > 0.15 or low_rev_prob > 0.22) else "Standard Fulfillment"
    m3.metric("Recommended Action", action)

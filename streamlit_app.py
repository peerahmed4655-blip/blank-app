import streamlit as st
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.metrics import accuracy_score

# Page Configuration
st.set_page_config(page_title="Mobile Price Range Predictor", page_icon="📱", layout="wide")

st.title("📱 Mobile Price Range Predictor (SVM - 98.25% Accuracy)")
st.markdown("Enter mobile specifications below to predict its **Price Category**, **Estimated Market Cost (PKR & USD)**, and **Recommended Mobile Models** using our tuned **Linear SVM** model.")

# Load Dataset & Train Exact Model from Notebook (Cached for instant speed)
@st.cache_resource
def load_and_train_model():
    df = pd.read_csv("train.csv")
    X = df.drop("price_range", axis=1)
    y = df["price_range"]

    # Exact split & scaling from Colab notebook
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=0, stratify=y
    )

    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)

    # Exact best hyperparameters from GridSearchCV: C=50, kernel='linear'
    svm_model = SVC(C=50, kernel="linear", probability=True, random_state=0)
    svm_model.fit(X_train_scaled, y_train)

    acc = accuracy_score(y_test, svm_model.predict(X_test_scaled))
    return scaler, svm_model, acc

try:
    scaler, model, test_acc = load_and_train_model()
    st.sidebar.success(f"✅ Model Ready! Test Accuracy: **{test_acc*100:.2f}%**")
except FileNotFoundError:
    st.error("⚠️ `train.csv` file nahi mili! Please `train.csv` ko isi folder/repository mein rakhein.")
    st.stop()

# User Input Form (All 20 Features in exact column order)
st.subheader("🔧 Enter Mobile Specifications")

col1, col2, col3 = st.columns(3)

with col1:
    st.markdown("**Performance & Memory**")
    ram = st.slider("RAM (MB)", 256, 4000, 2048, step=64)
    int_memory = st.slider("Internal Memory (GB)", 2, 64, 32)
    clock_speed = st.slider("Processor Clock Speed (GHz)", 0.5, 3.0, 1.5, step=0.1)
    n_cores = st.slider("Processor Cores", 1, 8, 4)
    battery_power = st.slider("Battery Capacity (mAh)", 500, 2000, 1200, step=50)
    talk_time = st.slider("Talk Time (Hours)", 2, 20, 11)

with col2:
    st.markdown("**Display & Physical Design**")
    px_height = st.slider("Pixel Resolution Height", 10, 1960, 650)
    px_width = st.slider("Pixel Resolution Width", 500, 2000, 1250)
    sc_h = st.slider("Screen Height (cm)", 5, 19, 12)
    sc_w = st.slider("Screen Width (cm)", 2, 18, 6)
    mobile_wt = st.slider("Mobile Weight (g)", 80, 200, 140)
    m_dep = st.slider("Mobile Depth (cm)", 0.1, 1.0, 0.5, step=0.1)

with col3:
    st.markdown("**Camera & Connectivity**")
    pc = st.slider("Primary Camera (MP)", 0, 20, 10)
    fc = st.slider("Front Camera (MP)", 0, 19, 5)
    blue = st.selectbox("Bluetooth", [0, 1], format_func=lambda x: "Yes" if x == 1 else "No", index=1)
    dual_sim = st.selectbox("Dual SIM", [0, 1], format_func=lambda x: "Yes" if x == 1 else "No", index=1)
    four_g = st.selectbox("4G Support", [0, 1], format_func=lambda x: "Yes" if x == 1 else "No", index=1)
    three_g = st.selectbox("3G Support", [0, 1], format_func=lambda x: "Yes" if x == 1 else "No", index=1)
    touch_screen = st.selectbox("Touch Screen", [0, 1], format_func=lambda x: "Yes" if x == 1 else "No", index=1)
    wifi = st.selectbox("Wi-Fi", [0, 1], format_func=lambda x: "Yes" if x == 1 else "No", index=1)

# Predict Button
st.markdown("---")
if st.button("🚀 Predict Mobile Price Range", type="primary", use_container_width=True):
    # Exact feature order matching train.csv
    input_data = pd.DataFrame([{
        "battery_power": battery_power,
        "blue": blue,
        "clock_speed": clock_speed,
        "dual_sim": dual_sim,
        "fc": fc,
        "four_g": four_g,
        "int_memory": int_memory,
        "m_dep": m_dep,
        "mobile_wt": mobile_wt,
        "n_cores": n_cores,
        "pc": pc,
        "px_height": px_height,
        "px_width": px_width,
        "ram": ram,
        "sc_h": sc_h,
        "sc_w": sc_w,
        "talk_time": talk_time,
        "three_g": three_g,
        "touch_screen": touch_screen,
        "wifi": wifi
    }])

    input_scaled = scaler.transform(input_data)
    prediction = model.predict(input_scaled)[0]
    probabilities = model.predict_proba(input_scaled)[0]

    price_info = {
        0: {
            "label": "0 — Low Cost (Budget Tier)",
            "pkr": "PKR 15,000 – 35,000",
            "usd": "$50 – $125",
            "models": [
                "Xiaomi Redmi A3 / Redmi 13C",
                "Infinix Smart 8 / Hot 40i",
                "Tecno Spark Go 2024 / Spark 20",
                "Samsung Galaxy A05"
            ],
            "desc": "Entry-level specifications suitable for everyday calls, messaging, and basic apps."
        },
        1: {
            "label": "1 — Medium Cost (Mid-Range Tier)",
            "pkr": "PKR 35,000 – 75,000",
            "usd": "$125 – $270",
            "models": [
                "Xiaomi Redmi Note 13",
                "Samsung Galaxy A15 / A25",
                "Realme C67 / Realme 12",
                "Tecno Camon 30 / Infinix Note 40"
            ],
            "desc": "Balanced hardware, solid display resolution, and reliable performance for daily multitasking."
        },
        2: {
            "label": "2 — High Cost (Upper Mid-Range Tier)",
            "pkr": "PKR 75,000 – 150,000",
            "usd": "$270 – $540",
            "models": [
                "Samsung Galaxy A55 5G",
                "Xiaomi Poco X6 Pro / Redmi Note 13 Pro+",
                "Vivo V30 / Oppo Reno 11",
                "Google Pixel 7a / iPhone 13 (Used/Refurb)"
            ],
            "desc": "Strong RAM, high-resolution screen, and capable cameras built for gaming and heavy usage."
        },
        3: {
            "label": "3 — Very High Cost (Flagship Tier)",
            "pkr": "PKR 150,000+",
            "usd": "$540+",
            "models": [
                "Samsung Galaxy S24 Ultra / S24+",
                "Apple iPhone 15 Pro Max / iPhone 15",
                "Google Pixel 8 Pro / Pixel 9",
                "OnePlus 12 / Xiaomi 14 Ultra"
            ],
            "desc": "Top-tier flagship specifications with maximum RAM, display clarity, and processing speed."
        }
    }

    res = price_info[prediction]

    st.success(f"### 🎯 Predicted Category: **{res['label']}**")

    m1, m2, m3 = st.columns(3)
    m1.metric("Estimated Price (PKR)", res["pkr"])
    m2.metric("Estimated Price (USD)", res["usd"])
    m3.metric("Model Confidence", f"{probabilities[prediction]*100:.2f}%")

    st.info(f"**Summary:** {res['desc']}")

    st.markdown("#### 📱 Popular Mobile Models in This Price Range:")
    for phone in res["models"]:
        st.markdown(f"- **{phone}**")

    # Probability breakdown chart
    st.markdown("**Prediction Probability Across All 4 Price Ranges:**")
    prob_df = pd.DataFrame({
        "Price Range": ["0 (Low)", "1 (Medium)", "2 (High)", "3 (Very High)"],
        "Probability (%)": np.round(probabilities * 100, 2)
    })
    st.bar_chart(prob_df.set_index("Price Range"))

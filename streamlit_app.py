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
st.markdown("Enter mobile specifications below to predict its **Price Category** and **Estimated Market Price Range** using our tuned **Linear SVM** model.")

# Load Dataset & Train Exact Model from Notebook (Cached for instant speed)
@st.cache_resource
def load_and_train_model():
    df = pd.read_csv("train.csv")
    X = df.drop("price_range", axis=1)
    y = df["price_range"]
    
    # Exact split & scaling from your Colab notebook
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
    st.error("⚠️ `train.csv` file nahi mili! Please `train.csv` ko GitHub repository mein upload karein.")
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
    mobile_wt = st.slider("Mobile Weight (grams)", 80, 200, 140)
    m_dep = st.slider("Mobile Depth (cm)", 0.1, 1.0, 0.5, step=0.1)

with col3:
    st.markdown("**Camera & Connectivity**")
    pc = st.slider("Primary Camera (MP)", 0, 20, 12)
    fc = st.slider("Front Camera (MP)", 0, 19, 5)
    four_g = st.selectbox("4G Support", [1, 0], format_func=lambda x: "Yes" if x == 1 else "No")
    three_g = st.selectbox("3G Support", [1, 0], format_func=lambda x: "Yes" if x == 1 else "No")
    wifi = st.selectbox("Wi-Fi", [1, 0], format_func=lambda x: "Yes" if x == 1 else "No")
    blue = st.selectbox("Bluetooth", [1, 0], format_func=lambda x: "Yes" if x == 1 else "No")
    dual_sim = st.selectbox("Dual SIM", [1, 0], format_func=lambda x: "Yes" if x == 1 else "No")
    touch_screen = st.selectbox("Touch Screen", [1, 0], format_func=lambda x: "Yes" if x == 1 else "No")

# Arrange features in exact training column order
input_data = pd.DataFrame([[
    battery_power, blue, clock_speed, dual_sim, fc, four_g,
    int_memory, m_dep, mobile_wt, n_cores, pc, px_height,
    px_width, ram, sc_h, sc_w, talk_time, three_g, touch_screen, wifi
]], columns=[
    'battery_power', 'blue', 'clock_speed', 'dual_sim', 'fc', 'four_g',
    'int_memory', 'm_dep', 'mobile_wt', 'n_cores', 'pc', 'px_height',
    'px_width', 'ram', 'sc_h', 'sc_w', 'talk_time', 'three_g', 'touch_screen', 'wifi'
])

st.markdown("---")
if st.button("🚀 Predict Price Range", use_container_width=True):
    input_scaled = scaler.transform(input_data)
    prediction = model.predict(input_scaled)[0]
    probabilities = model.predict_proba(input_scaled)[0]

    labels = {
        0: ("Low Price (Class 0)", "Rs. 15,000 – Rs. 35,000", "🟢 Budget-friendly entry-level smartphone"),
        1: ("Medium Price (Class 1)", "Rs. 35,000 – Rs. 75,000", "🔵 Mid-range everyday smartphone"),
        2: ("High Price (Class 2)", "Rs. 75,000 – Rs. 150,000", "🟠 Upper mid-range / flagship-killer device"),
        3: ("Very High Price (Class 3)", "Rs. 150,000 – Rs. 300,000+", "🔴 Premium flagship smartphone")
    }

    title, price_bracket, desc = labels[prediction]
    st.success(f"### Predicted Category: {title} | Estimated Price: **{price_bracket}**")
    st.info(desc)

    # Show confidence bar chart
    prob_df = pd.DataFrame({
        "Price Category": ["0 - Low Price", "1 - Medium Price", "2 - High Price", "3 - Very High Price"],
        "Confidence (%)": np.round(probabilities * 100, 2)
    })
    st.bar_chart(prob_df.set_index("Price Category"))

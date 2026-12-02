
import streamlit as st
import numpy as np
import pickle
from tensorflow.keras.models import load_model

# ---------------- PAGE CONFIG ----------------

st.set_page_config(
    page_title="Smart Estate AI",
    page_icon="🏠",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ---------------- CUSTOM CSS ----------------

st.markdown("""
<style>

.stApp {
    background: #f4f7fb;
}

[data-testid="stSidebar"] {
    background: #14243b;
}

[data-testid="stSidebar"] * {
    color: white !important;
}

.main-title {
    font-size: 36px;
    font-weight: 800;
    color: #14243b;
}

.subtitle {
    color: #64748b;
    font-size: 16px;
}

.metric-card {
    background: white;
    padding: 22px;
    border-radius: 15px;
    border: 1px solid #e2e8f0;
    box-shadow: 0 4px 15px rgba(0,0,0,0.04);
}

.result-card {
    background: linear-gradient(120deg, #14243b, #2563eb);
    padding: 30px;
    border-radius: 18px;
    color: white;
    text-align: center;
}

.result-card h1 {
    color: white;
    font-size: 38px;
}

div.stButton > button {
    background: #2563eb;
    color: white;
    border-radius: 10px;
    border: none;
    padding: 12px;
    font-weight: bold;
    width: 100%;
}

div.stButton > button:hover {
    background: #14243b;
    color: white;
}

</style>
""", unsafe_allow_html=True)


# ---------------- LOAD MODEL ----------------

@st.cache_resource
def load_prediction_model():

    model = load_model("house_price_model.h5")

    with open("scaler.pkl", "rb") as file:
        scaler = pickle.load(file)

    return model, scaler


model, scaler = load_prediction_model()


# ---------------- SIDEBAR ----------------

with st.sidebar:

    st.title("🏠 Smart Estate AI")

    st.write("House Price Prediction")

    st.divider()

    page = st.radio(
        "Navigation",
        ["Dashboard", "About Project"]
    )

    st.divider()

    st.caption("Powered by Deep Learning ANN")


# ---------------- DASHBOARD ----------------

if page == "Dashboard":

    st.markdown(
        '<div class="main-title">Smart House Price Prediction</div>',
        unsafe_allow_html=True
    )

    st.markdown(
        '<div class="subtitle">AI-powered house price estimation system</div>',
        unsafe_allow_html=True
    )

    st.write("")

    # TOP CARDS

    col1, col2, col3 = st.columns(3)

    with col1:
        st.markdown("""
        <div class="metric-card">
        <h4>🏠 Property Type</h4>
        <h3>Residential</h3>
        </div>
        """, unsafe_allow_html=True)

    with col2:
        st.markdown("""
        <div class="metric-card">
        <h4>🧠 AI Technology</h4>
        <h3>ANN Model</h3>
        </div>
        """, unsafe_allow_html=True)

    with col3:
        st.markdown("""
        <div class="metric-card">
        <h4>📊 Prediction</h4>
        <h3>House Price</h3>
        </div>
        """, unsafe_allow_html=True)

    st.write("")

    st.markdown("### 📝 Enter Property Details")

    input_col, result_col = st.columns([1.2, 0.8])

    with input_col:

        with st.container(border=True):

            st.subheader("Property Information")

            area = st.number_input(
                "Area (Square Feet)",
                min_value=500.0,
                max_value=4000.0,
                value=1000.0,
                step=50.0
            )

            rooms = st.number_input(
                "Number of Rooms",
                min_value=1,
                max_value=8,
                value=2
            )

            location = st.slider(
                "Location Score",
                min_value=1,
                max_value=10,
                value=5
            )

            predict_button = st.button(
                "🔍 Predict House Price",
                use_container_width=True
            )

    with result_col:

        with st.container(border=True):

            st.subheader("Property Summary")

            st.write(f"📐 Area: **{area:.0f} sq.ft**")

            st.write(f"🛏️ Rooms: **{rooms}**")

            st.write(f"📍 Location Score: **{location}/10**")

            st.caption("Enter details and click Predict.")

    if predict_button:

        input_data = np.array(
            [[area, rooms, location]]
        )

        scaled_data = scaler.transform(input_data)

        prediction = model.predict(
            scaled_data,
            verbose=0
        )

        price = float(prediction[0][0])

        st.write("")

        if np.isfinite(price) and price > 0:

            st.markdown(f"""
            <div class="result-card">
                <p>ESTIMATED HOUSE PRICE</p>
                <h1>₹ {price:.2f} Lakhs</h1>
                <p>AI Based Price Prediction</p>
            </div>
            """, unsafe_allow_html=True)

        else:

            st.error("Unable to generate a valid price.")

    st.write("")

    st.info(
        "Note: This prediction is generated using a trained ANN model. "
        "It is an estimate and not an actual market valuation."
    )


# ---------------- ABOUT PROJECT ----------------

elif page == "About Project":

    st.markdown(
        '<div class="main-title">About This Project</div>',
        unsafe_allow_html=True
    )

    st.write("")

    st.markdown("""
    ### Smart House Price Prediction Using ANN

    This project predicts estimated house prices based on
    property details using Artificial Neural Networks.

    **Technologies Used**

    - Python
    - Streamlit
    - TensorFlow and Keras
    - Artificial Neural Network (ANN)
    - NumPy
    - Scikit-learn

    **Input Features**

    - Area in square feet
    - Number of rooms
    - Location score

    **Output**

    - Estimated house price in Indian Rupees (Lakhs)
    """)

    st.success("Smart Estate AI - Deep Learning Project")

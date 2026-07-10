import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import matplotlib.pyplot as plt
import seaborn as sns
import altair as alt
import time
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_squared_error, r2_score

# ==========================================
# 1. PAGE CONFIGURATION & CSS
# ==========================================
st.set_page_config(page_title="Smart Agricultural Decision System", page_icon="🌱", layout="wide")

st.markdown("""
<style>
/* Parrot Green Title with Shadow for Pop-out Wow Effect */
.main-title { 
    font-size: 55px !important; 
    font-weight: 900 !important; 
    color: #39FF14 !important; 
    text-shadow: 2px 3px 5px rgba(0,0,0,0.8); 
    text-align: center; 
    margin-bottom: 0px;
    letter-spacing: 1.5px;
}
.sub-title { 
    font-size: 22px !important; 
    color: #333333 !important; 
    text-align: center; 
    margin-bottom: 20px; 
    font-weight: 700;
}
.glass-card { 
    background: rgba(255, 255, 255, 0.90); 
    padding: 25px; 
    border-radius: 15px; 
    box-shadow: 0 8px 16px rgba(0,0,0,0.3); 
    border: 1px solid rgba(255,255,255,0.5);
}
</style>
""", unsafe_allow_html=True)

# ==========================================
# 2. DATA GENERATION
# ==========================================
@st.cache_data
def load_ml_data():
    np.random.seed(42)
    dates = pd.date_range(start="2025-01-01", periods=365)
    data = pd.DataFrame({
        "Date": dates,
        "NDVI_Index": np.random.uniform(0.1, 0.9, 365),
        "Soil_Moisture_pct": np.random.uniform(10, 50, 365),
        "Rainfall_mm": np.random.uniform(0, 120, 365),
        "Temperature_C": np.random.uniform(15, 45, 365)
    })
    data['Crop_Yield_tons'] = (data['NDVI_Index'] * 50) + (data['Soil_Moisture_pct'] * 1.5) - (data['Temperature_C'] * 0.5) + np.random.normal(0, 5, 365)
    return data

df_ml = load_ml_data()

# ==========================================
# 3. SIDEBAR NAVIGATION
# ==========================================
st.sidebar.title("🌱 Main Menu")
page = st.sidebar.radio("Select Module:", [
    "🏠 Home Overview", 
    "🌾 Crop Analysis", 
    "🟤 Soil Profiles", 
    "💧 Water Stress Monitoring", 
    "💊 Nutrients & Fertilizers",
    "📊 Viz Tools Comparative Study",
    "🤖 ML Yield Prediction"
])
st.sidebar.markdown("---")
st.sidebar.caption("System v5.1 | Status: Online 🟢")

# ==========================================
# 4. MODULES ROUTING
# ==========================================

if page == "🏠 Home Overview":
    
    st.markdown('<p class="main-title">Smart Agricultural Decision System</p>', unsafe_allow_html=True)
    st.markdown('<p class="sub-title">Advanced Satellite & IoT based Crop Monitoring Dashboard</p>', unsafe_allow_html=True)
    
    # Badi Agritech Image (Hero Banner)
    st.image("https://images.unsplash.com/photo-1625246333195-78d9c38ad449?q=80&w=1920&auto=format&fit=crop", 
             caption="AI-Driven Precision Agriculture & Drone Telemetry", use_container_width=True)
    
    with st.expander("ℹ️ About this Page: How to use it?"):
        st.write("""
        **What is it for?** This is the command center of the application. It gives you a visual bird's-eye view of the entire system.
        **How it works?** It tracks live active sensors, visualizes telemetry data, and provides an engine to ingest custom datasets.
        **How to use?** Analyze the interactive diagrams below for system health, and use the 'Data Insights Engine' at the bottom to upload external CSV datasets.
        """)
    
    st.write("<br>", unsafe_allow_html=True)
    col_chart1, col_chart2 = st.columns(2)
    
    with col_chart1:
        sensor_data = pd.DataFrame({
            "Agricultural Zone": ["Northern Plains", "Deccan Plateau", "Coastal Region", "Eastern Belt"], 
            "Active Nodes": [450, 320, 210, 224]
        })
        fig_donut = px.pie(sensor_data, names="Agricultural Zone", values="Active Nodes", hole=0.55, 
                           title="🛰️ Live Sensor Node Distribution", 
                           color_discrete_sequence=px.colors.sequential.Greens_r)
        st.plotly_chart(fig_donut, use_container_width=True)

    with col_chart2:
        time_data = pd.DataFrame({
            "Time": pd.date_range(start="today", periods=12, freq="h"), 
            "Data Synced (MB)": np.random.randint(20, 100, 12)
        })
        fig_area = px.area(time_data, x="Time", y="Data Synced (MB)", 
                           title="📡 Real-time Telemetry Data Sync", 
                           color_discrete_sequence=['#39FF14'])
        st.plotly_chart(fig_area, use_container_width=True)
    
    st.write("<br>", unsafe_allow_html=True)
    
    c1, c2, c3, c4 = st.columns(4)
    with st.container():
        c1.metric("Active Sensor Nodes", "1,204", "Online")
        c2.metric("Total Area Monitored", "4.5M Hectares", "+2.4%")
        c3.metric("System Status", "Live", "Optimal")
        c4.metric("Data Refresh Rate", "Real-time", "")
    
    st.write("---")
    
    st.markdown("""
    <div style="background-color: #f0f2f6; padding: 20px; border-radius: 10px; border-left: 5px solid #39FF14;">
        <h3 style='color: #2E8B57; margin-top: 0px;'>📥 Custom Data Insights Engine</h3>
        <p style='color: #333;'>Upload your own Agricultural Dataset (CSV file) here to automatically generate visual insights and statistical summaries.</p>
    </div>
    <br>
    """, unsafe_allow_html=True)
    
    uploaded_file = st.file_uploader("Upload CSV Data", type=['csv'])
    if uploaded_file is not None:
        user_df = pd.read_csv(uploaded_file)
        st.success("✅ Data Loaded Successfully!")
        st.write("#### 1. Data Preview")
        st.dataframe(user_df.head(), use_container_width=True)
        st.write("#### 2. Statistical Summary")
        st.dataframe(user_df.describe(), use_container_width=True)

elif page == "🌾 Crop Analysis":
    st.title("🌾 Crop Health & Yield Analysis")
    with st.expander("ℹ️ About this Module"):
        st.write("Monitor the health and expected yield of different crops over a 30-day period. Select your desired crop from the dropdown menu to view its forecasting trend graph.")
        
    crop = st.selectbox("Select Crop Type for Analysis:", ["Wheat", "Rice", "Maize", "Sugarcane", "Cotton", "Pulses"])
    dates = pd.date_range(start="2026-06-01", periods=30)
    yield_data = np.random.uniform(20, 80, size=30) if crop != "Sugarcane" else np.random.uniform(300, 500, size=30)
    df = pd.DataFrame({"Date": dates, "Estimated Yield (Quintals/Hectare)": yield_data})
    
    fig = px.bar(df, x="Date", y="Estimated Yield (Quintals/Hectare)", title=f"30-Day {crop} Yield Forecast Trend", color="Estimated Yield (Quintals/Hectare)", color_continuous_scale="Viridis")
    st.plotly_chart(fig, use_container_width=True)

elif page == "🟤 Soil Profiles":
    st.title("🟤 Soil Mapping & Characteristics")
    with st.expander("ℹ️ About this Module"):
        st.write("Analyze the mineral composition of various Indian soil types. Click on any soil type radio button to see its composition chart, pH level, and the best crops suitable for it.")
        
    soil_type = st.radio("Select Soil Type:", ["Black Soil", "Red Soil", "Yellow Soil", "Alluvial Soil", "Laterite Soil"], horizontal=True)
    
    colA, colB = st.columns(2)
    with colA:
        comp_df = pd.DataFrame({
            "Component": ["Sand", "Silt", "Clay", "Organic Matter"],
            "Percentage": [np.random.randint(20,40), np.random.randint(20,40), np.random.randint(10,30), np.random.randint(2,8)]
        })
        fig2 = px.pie(comp_df, names="Component", values="Percentage", title=f"Mineral Composition of {soil_type}", hole=0.4)
        st.plotly_chart(fig2, use_container_width=True)
        
    with colB:
        st.write("#### Suitable Crops")
        if soil_type == "Black Soil":
            st.success("✅ Highly suitable for: **Cotton, Wheat, Soybean**")
        elif soil_type == "Red Soil":
            st.success("✅ Highly suitable for: **Pulses, Tobacco, Oilseeds**")
        elif soil_type == "Alluvial Soil":
            st.success("✅ Highly suitable for: **Rice, Wheat, Sugarcane**")
        else:
            st.success("✅ Suitable for mixed farming based on irrigation.")
            
        st.metric("Average Moisture Retention", f"{np.random.randint(30, 65)}%")
        st.metric("pH Level", f"{np.random.uniform(5.5, 7.5):.1f}")

elif page == "💧 Water Stress Monitoring":
    st.title("💧 Water Stress & Drought Prediction")
    with st.expander("ℹ️ About this Module"):
        st.write("Detect early signs of drought or extreme water scarcity. Observe the trend line; if it crosses the red dashed threshold (75%), the area is in critical drought risk.")
        
    weeks = [f"Week {i}" for i in range(1, 13)]
    stress_levels = np.random.uniform(20, 85, 12)
    df_water = pd.DataFrame({"Timeframe": weeks, "Stress Index (%)": stress_levels})
    
    fig3 = px.line(df_water, x="Timeframe", y="Stress Index (%)", markers=True, title="12-Week Water Stress Trend (Satellite Derived)")
    fig3.add_hline(y=75, line_dash="dash", line_color="red", annotation_text="Critical Stress Threshold")
    st.plotly_chart(fig3, use_container_width=True)

elif page == "💊 Nutrients & Fertilizers":
    st.title("💊 Nutrients & Agrochemicals Management")
    with st.expander("ℹ️ About this Module"):
        st.write("Track essential soil macronutrients (Nitrogen, Phosphorus, Potassium - NPK). Check the graph and read the Decision Support box for AI-driven recommendations.")
        
    col1, col2 = st.columns(2)
    with col1:
        npk_data = pd.DataFrame({
            "Nutrient": ["Nitrogen (N)", "Phosphorus (P)", "Potassium (K)"], 
            "Level (kg/ha)": [np.random.randint(80, 150), np.random.randint(30, 80), np.random.randint(40, 100)]
        })
        fig4 = px.bar(npk_data, x="Nutrient", y="Level (kg/ha)", color="Nutrient", color_discrete_sequence=['#4CAF50', '#FF9800', '#F44336'], title="Current NPK Levels")
        st.plotly_chart(fig4, use_container_width=True)
        
    with col2:
        st.subheader("Decision Support")
        st.warning("⚠️ Nitrogen levels are dropping.")
        st.success("✅ Potassium is optimal.")
        st.info("💡 **Action:** Apply 20kg/ha of Urea within 48 hours.")
        st.metric("Recommended Pesticide Dose", "1.5 Liters/Acre", "-0.2L")

elif page == "📊 Viz Tools Comparative Study":
    st.title("⚖️ Evaluation & Comparative Study")
    with st.expander("ℹ️ About this Module"):
        st.write("Evaluate different Python visualization libraries. Use the slider to increase data points and observe rendering times for Matplotlib, Altair, and Plotly.")
        
    sample_size = st.slider("Select Data Points for Stress Test", 50, 365, 150)
    test_df = df_ml.head(sample_size)
    
    colA, colB, colC = st.columns(3)
    
    with colA:
        st.subheader("1. Matplotlib")
        start_time = time.time()
        fig_mat, ax_mat = plt.subplots()
        sns.scatterplot(data=test_df, x="Temperature_C", y="Crop_Yield_tons", color="red", ax=ax_mat)
        st.pyplot(fig_mat)
        st.info(f"⏱️ Render Time: {time.time() - start_time:.4f} sec")

    with colB:
        st.subheader("2. Altair")
        start_time = time.time()
        chart = alt.Chart(test_df).mark_circle(size=60).encode(x='Temperature_C', y='Crop_Yield_tons', color=alt.value('blue'), tooltip=['Temperature_C']).interactive()
        st.altair_chart(chart, use_container_width=True)
        st.info(f"⏱️ Render Time: {time.time() - start_time:.4f} sec")

    with colC:
        st.subheader("3. Plotly")
        start_time = time.time()
        fig_ply = px.scatter(test_df, x="Temperature_C", y="Crop_Yield_tons", color_discrete_sequence=['green'])
        st.plotly_chart(fig_ply, use_container_width=True)
        st.info(f"⏱️ Render Time: {time.time() - start_time:.4f} sec")

elif page == "🤖 ML Yield Prediction":
    st.title("🤖 Predictive Analytics Engine")
    with st.expander("ℹ️ About this Module"):
        st.write("Predict future crop yield using a Random Forest Regressor trained on historical telemetry data. Adjust the environmental sliders below to see live predictions.")
        
    features = ['NDVI_Index', 'Soil_Moisture_pct', 'Rainfall_mm', 'Temperature_C']
    X = df_ml[features]
    y = df_ml['Crop_Yield_tons']
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    
    rf_model = RandomForestRegressor(n_estimators=100, random_state=42)
    rf_model.fit(X_train, y_train)
    
    m1, m2 = st.columns(2)
    m1.metric("Model R² Score (Accuracy)", f"{r2_score(y_test, rf_model.predict(X_test)):.3f}")
    m2.metric("Mean Squared Error (MSE)", f"{mean_squared_error(y_test, rf_model.predict(X_test)):.2f}")
    
    st.markdown("---")
    col_in, col_out = st.columns([2, 1])
    with col_in:
        in_ndvi = st.slider("NDVI (Vegetation Health)", 0.0, 1.0, 0.6)
        in_soil = st.slider("Soil Moisture (%)", 0.0, 100.0, 35.0)
        in_rain = st.number_input("Rainfall (mm)", 0.0, 200.0, 60.0)
        in_temp = st.number_input("Temperature (°C)", 0.0, 50.0, 28.0)
        
    with col_out:
        st.write("### Predicted Outcome")
        input_data = np.array([[in_ndvi, in_soil, in_rain, in_temp]])
        prediction = rf_model.predict(input_data)[0]
        
        st.success(f"🌾 **Predicted Yield:** \n\n ### {prediction:.2f} Tons/Ha")
        if prediction > 60:
            st.info("Status: Excellent ✅")
        elif prediction > 40:
            st.warning("Status: Moderate ⚠️")
        else:
            st.error("Status: Critical Risk 🛑")
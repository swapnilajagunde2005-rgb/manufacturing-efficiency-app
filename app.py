import streamlit as st
import pandas as pd
import numpy as np
import joblib
import plotly.express as px
import plotly.graph_objects as go

# Page Configuration
st.set_page_config(
    page_title="6G Manufacturing Efficiency Classification Engine",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Load Processed Data & Artifacts
@st.cache_data
def load_data():
    return pd.read_csv('data/processed_edupro.csv')

@st.cache_resource
def load_artifacts():
    model = joblib.load('model.pkl')
    scaler = joblib.load('scaler.pkl')
    encoder = joblib.load('encoder.pkl')
    return model, scaler, encoder

try:
    df = load_data()
    model, scaler, encoder = load_artifacts()
except Exception as e:
    st.error("Please run `python process_data.py` first to generate data and model artifacts.")
    st.stop()

# --- SIDEBAR FILTERS ---
st.sidebar.title("🛠️ Global Controls & Filters")

selected_machine = st.sidebar.selectbox("Select Machine ID", sorted(df['Machine_ID'].unique()))
selected_modes = st.sidebar.multiselect("Operation Mode", df['Operation_Mode'].unique(), default=df['Operation_Mode'].unique())
network_thresh = st.sidebar.slider("Max Network Latency Threshold (ms)", float(df['Network_Latency_ms'].min()), float(df['Network_Latency_ms'].max()), float(df['Network_Latency_ms'].max()))

# Filter Data Based on Sidebar
filtered_df = df[
    (df['Machine_ID'] == selected_machine) & 
    (df['Operation_Mode'].isin(selected_modes)) & 
    (df['Network_Latency_ms'] <= network_thresh)
]

# Dashboard Title
st.title("🏭 AI-Based Manufacturing Efficiency Engine")
st.caption("Real-Time Predictive Efficiency Classification Enabled by 6G Telemetry & Sensor Dynamics")

# Top KPI Metric Row
kpi1, kpi2, kpi3, kpi4 = st.columns(4)
kpi1.metric("Filtered Records", f"{len(filtered_df):,}")
kpi2.metric("Machine Avg Speed", f"{filtered_df['Production_Speed_units_per_hr'].mean():.1f} u/hr")
kpi3.metric("Machine Avg Error Rate", f"{filtered_df['Error_Rate_%'].mean():.2f}%")
kpi4.metric("Avg 6G Latency", f"{filtered_df['Network_Latency_ms'].mean():.2f} ms")

st.markdown("---")

# Navigation Tabs
tab1, tab2, tab3, tab4 = st.tabs([
    "⚡ Efficiency Prediction Dashboard", 
    "📈 Machine-Level Insights", 
    "🔍 Explainability Panel", 
    "📡 Operational & Network Monitoring"
])

# ==============================================================================
# MODULE 1: EFFICIENCY PREDICTION DASHBOARD
# ==============================================================================
with tab1:
    st.subheader("Real-Time Predictive Classification")
    st.write("Adjust live sensor and network telemetry inputs to generate an immediate efficiency prediction with attached model confidence.")
    
    col_input, col_result = st.columns([1, 1])
    
    with col_input:
        st.markdown("**Sensor & Production Inputs**")
        prod_speed = st.number_input("Production Speed (units/hr)", 0.0, 1000.0, 420.0)
        err_rate = st.number_input("Error Rate (%)", 0.0, 50.0, 1.2)
        power_kw = st.number_input("Power Consumption (kW)", 0.0, 20.0, 5.7)
        temp = st.number_input("Temperature (°C)", 0.0, 120.0, 60.0)
        vibration = st.number_input("Vibration (Hz)", 0.0, 10.0, 2.5)
        qc_defect = st.number_input("QC Defect Rate (%)", 0.0, 20.0, 2.0)
        maint_score = st.number_input("Predictive Maintenance Score", 0.0, 1.0, 0.75)
        op_mode = st.selectbox("Operation Mode", encoder.classes_)

        st.markdown("**6G Network Connectivity Inputs**")
        net_latency = st.number_input("Network Latency (ms)", 0.0, 100.0, 18.0)
        pkt_loss = st.number_input("Packet Loss (%)", 0.0, 10.0, 0.4)

    with col_result:
        # Preprocessing input
        op_mode_enc = encoder.transform([op_mode])[0]
        energy_eff = prod_speed / (power_kw + 1e-5)
        err_output = err_rate / (prod_speed + 1e-5)
        net_rel = 100 - (net_latency * 0.5 + pkt_loss * 10)
        sensor_stab = 100 - (temp * 0.4 + vibration * 5)
        
        raw_features = np.array([[
            temp, vibration, power_kw, net_latency, pkt_loss, qc_defect, 
            prod_speed, maint_score, err_rate, op_mode_enc,
            energy_eff, err_output, net_rel, sensor_stab
        ]])
        
        scaled_features = scaler.transform(raw_features)
        prediction = model.predict(scaled_features)[0]
        probabilities = model.predict_proba(scaled_features)[0]
        confidence = np.max(probabilities) * 100
        
        st.markdown("### Real-Time AI Output")
        
        if prediction == "High":
            st.success(f"### Status: HIGH EFFICIENCY ({confidence:.1f}% Confidence)")
        elif prediction == "Medium":
            st.warning(f"### Status: MEDIUM EFFICIENCY ({confidence:.1f}% Confidence)")
        else:
            st.error(f"### Status: LOW EFFICIENCY ({confidence:.1f}% Confidence)")
            
        prob_df = pd.DataFrame({
            'Efficiency State': model.classes_,
            'Probability (%)': probabilities * 100
        })
        
        fig_prob = px.bar(
            prob_df, x='Efficiency State', y='Probability (%)', 
            color='Efficiency State', text_auto='.1f',
            color_discrete_map={'High': '#2ecc71', 'Medium': '#f1c40f', 'Low': '#e74c3c'},
            title="Model Prediction Certainty Distribution"
        )
        st.plotly_chart(fig_prob, use_container_width=True)

# ==============================================================================
# MODULE 2: MACHINE-LEVEL INSIGHTS
# ==============================================================================
with tab2:
    st.subheader(f"Historical Efficiency Profile — Machine #{selected_machine}")
    
    col_hist1, col_hist2 = st.columns([2, 1])
    
    with col_hist1:
        fig_time = px.line(
            filtered_df.tail(150), x='Timestamp', y=['Production_Speed_units_per_hr', 'Error_Rate_%'],
            title="Recent Telemetry Trend: Production Speed vs. Error Rate",
            labels={'value': 'Measurement', 'variable': 'Metric'}
        )
        st.plotly_chart(fig_time, use_container_width=True)
        
    with col_hist2:
        dist_df = filtered_df['Efficiency_Status'].value_counts().reset_index()
        dist_df.columns = ['Efficiency State', 'Count']
        fig_pie = px.pie(
            dist_df, names='Efficiency State', values='Count',
            color='Efficiency State',
            color_discrete_map={'High': '#2ecc71', 'Medium': '#f1c40f', 'Low': '#e74c3c'},
            title="Machine Classification Breakdown"
        )
        st.plotly_chart(fig_pie, use_container_width=True)

# ==============================================================================
# MODULE 3: EXPLAINABILITY PANEL
# ==============================================================================
with tab3:
    st.subheader("Global Model Feature Importance & Key Drivers")
    st.write("Explains which physical and network telemetry metrics drive efficiency classifications.")
    
    feature_names = [
        'Temperature', 'Vibration', 'Power Consumption', 'Network Latency', 'Packet Loss', 
        'QC Defect Rate', 'Production Speed', 'Maintenance Score', 'Error Rate',
        'Operation Mode', 'Energy Efficiency Ratio', 'Error/Output Ratio',
        'Network Reliability Score', 'Sensor Stability Index'
    ]
    
    fi_df = pd.DataFrame({
        'Feature': feature_names,
        'Importance': model.feature_importances_
    }).sort_values('Importance', ascending=True)
    
    fig_fi = px.bar(
        fi_df, x='Importance', y='Feature', orientation='h',
        title="Random Forest Feature Importance Scores",
        color='Importance', color_continuous_scale='Blues'
    )
    st.plotly_chart(fig_fi, use_container_width=True)
    
    st.info("**Key Finding:** Production Speed and Error Rate serve as the primary deterministic drivers, while Network Latency and Sensor Stability act as secondary triggers that influence boundary transitions.")

# ==============================================================================
# MODULE 4: OPERATIONAL MONITORING VIEW
# ==============================================================================
with tab4:
    st.subheader("Operational & Network Impact Comparison")
    
    col_op1, col_op2 = st.columns(2)
    
    with col_op1:
        fig_mode = px.box(
            filtered_df, x='Operation_Mode', y='Production_Speed_units_per_hr', 
            color='Efficiency_Status',
            color_discrete_map={'High': '#2ecc71', 'Medium': '#f1c40f', 'Low': '#e74c3c'},
            title="Production Speed Distribution across Operation Modes"
        )
        st.plotly_chart(fig_mode, use_container_width=True)
        
    with col_op2:
        fig_scat = px.scatter(
            filtered_df, x='Network_Latency_ms', y='Production_Speed_units_per_hr',
            color='Efficiency_Status', opacity=0.7,
            color_discrete_map={'High': '#2ecc71', 'Medium': '#f1c40f', 'Low': '#e74c3c'},
            title="6G Network Latency vs Production Throughput"
        )
        st.plotly_chart(fig_scat, use_container_width=True)
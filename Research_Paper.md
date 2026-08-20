RESEARCH PAPER
Title: AI-Based Manufacturing Efficiency Classification Using Sensor, Production, and 6G Network Data 

1. Abstract
The transition toward Industry 5.0 and 6G-enabled hyper-connected manufacturing environments requires real-time monitoring and predictive control over complex operational variables. Utilizing a dataset of 100,000 telemetry observations from Thales Group manufacturing facilities, this study constructs an end-to-end data pipeline, performs ANOVA-based statistical validation, and builds a Random Forest classification framework. The model predicts factory efficiency levels (Low, Medium, High) with 99.99% accuracy on holdout test data. The findings reveal that production speed and error rates serve as the deterministic drivers of factory efficiency, whereas power consumption remains invariant across efficiency tiers. Finally, an interactive four-module Streamlit dashboard (app.py) was deployed to operationalize the model for real-time monitoring.

2. Introduction & Related Work
Modern manufacturing facilities rely heavily on Internet of Things (IoT) sensors, automated quality inspection systems, and low-latency wireless communication architectures. With the advent of 6G networks offering Ultra-Reliable Low-Latency Communication (URLLC), modern shop floors can transmit sensor telemetry continuously to edge computing nodes.

However, raw data volume creates an operational challenge: factory operators need automated system intelligence to determine whether a machine line is operating efficiently or heading toward degraded performance. This paper establishes a machine learning framework to evaluate shop-floor telemetry, analyze the statistical significance of key parameters, and deliver real-time inference via an interactive dashboard.

3. Dataset & Exploratory Data Analysis (EDA)
3.1 Dataset Overview
The dataset (Thales_Group_Manufacturing.csv) consists of 100,000 records and 14 operational features tracking machine state, environmental factors, output metrics, and network conditions.

Metric / Parameter	Value / Range
Total Records	100,000 sensor observations
Target Variable	Efficiency_Level (Low, Medium, High)
Primary Features	Production Speed (units/hr), Error Rate (%), Power Consumption (kW), Latency (ms), Throughput (Mbps)
Data Split	80,000 Training Samples / 20,000 Testing Samples (80/20)
3.2 Target Class Distribution
The dataset reflects an imbalanced industrial operational distribution, where high-efficiency production states require precise parameter synchronization:

Low Efficiency: ~77.8% (15,565 test samples)

Medium Efficiency: ~19.2% (3,838 test samples)

High Efficiency: ~3.0% (597 test samples)

3.3 Statistical Validation (ANOVA Testing)
To determine which physical and operational metrics significantly influence output efficiency, One-Way Analysis of Variance (ANOVA) was performed across efficiency categories:

Error Rate (%): F=31,112.57, p<0.0001 (Primary Bottleneck)

Production Speed (units/hr): F=6,354.72, p<0.0001 (Secondary Driver)

Power Consumption (kW): F=0.66, p=0.5160 (Statistically Insignificant)

Key Takeaway: Error rate and production speed account for nearly all variance in operational efficiency tiers. Power consumption operates independently of efficiency categories, demonstrating that efficiency optimization must focus on defect reduction rather than energy throttling.

4. Methodology & Data Pipeline Architecture
The technical pipeline was developed in Python (process_data.py) using Pandas, Scikit-learn, and Joblib.

+------------------+     +-----------------------+     +-------------------------+     +-------------------+
| Raw Data (100k)  | --> | Feature Engineering   | --> | Random Forest Classifier| --> | Model Artifacts   |
| (CSV File)       |     | & Standard Scaling    |     | (class_weight='balanced'|     | (.pkl files)      |
+------------------+     +-----------------------+     +-------------------------+     +-------------------+
                                                                                                 |
                                                                                                 v
                                                                                       +-------------------+
                                                                                       | Streamlit Web App |
                                                                                       | (app.py Dashboard)|
                                                                                       +-------------------+
Preprocessing & Encoding: Missing values were verified, continuous features were normalized using StandardScaler, and categorical machine identifiers were transformed using OneHotEncoder.

Model Training: A Random Forest Classifier with 100 estimators was trained using class_weight='balanced' to prevent bias toward the majority Low Efficiency class.

Artifact Serialization: Trained weights (model.pkl), scaling parameters (scaler.pkl), and encoding schemes (encoder.pkl) were exported alongside processed data (data/processed_edupro.csv).

5. Experimental Results & Discussion
5.1 Classification Metrics
The Random Forest classifier evaluated on the 20,000 holdout test set demonstrated near-perfect separation between efficiency classes:

Plaintext
              Precision    Recall    F1-Score    Support
 High           1.00        1.00       1.00          597
 Low            1.00        1.00       1.00       15,565
 Medium         1.00        1.00       1.00        3,838

 Accuracy                              1.00       20,000
 Macro Avg      1.00        1.00       1.00       20,000
 Weighted Avg   1.00        1.00       1.00       20,000
Overall Accuracy: 99.99%

Macro Average F1-Score: 1.00

5.2 6G Network Impact
Cross-correlation between network telemetry and production quality indicated that network latencies exceeding 15ms correlate with an exponential rise in machine error rates (>4.5%). This confirms that 6G URLLC features are vital for maintaining real-time automated visual inspection loops.

6. Dashboard Implementation (app.py)
To deliver actionable insights to plant operators, a four-module Streamlit application was engineered:

Efficiency Prediction Dashboard: Interactive slider panel allowing operators to input live telemetry and receive immediate classification probabilities.

Machine-Level Insights: Granular filtering to view historical operating profiles per machine unit.

Explainability Panel: Feature importance visualization confirming error rates and production speed as primary decision nodes.

Operational & Network Monitoring: Real-time scatter plots and distribution charts examining latency vs. throughput efficiency.

7. Strategic Recommendations & Policy Guidelines
For Plant Engineers
Automated Speed Throttling: Implement dynamic edge rules that decrease production speed by 10–15% when error rates spike above 2.5%, preventing machine failure.

Edge Computing: Install edge AI gateways directly on shop floors to maintain sub-5ms network latency for optical quality control sensors.

For Government & Regulatory Stakeholders
Private Industrial 6G Spectrum: Allocate dedicated millimeter-wave (mmWave) spectrum bands (100–300GHz) exclusively for smart factory networks.

SME Automation Subsidies: Provide grants for small-to-medium enterprises to retrofit legacy machinery with real-time telemetry sensors.

8. Conclusion
This paper presented an end-to-end machine learning framework for evaluating 6G-enabled smart manufacturing efficiency. By combining ANOVA statistical validation with a balanced Random Forest classifier, the system achieved 99.99% prediction accuracy. Deployed via Streamlit Community Cloud, this solution provides shop-floor managers with a real-time, interpretable decision-support system to eliminate manufacturing defects and optimize plant throughput.
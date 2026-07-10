# Vehicle Energy Data Reconstruction Pipeline

An end-to-end machine learning pipeline for reconstructing missing vehicle energy sensor data using the Vehicle Energy Dataset (VED).

---

## Project Overview

Large-scale vehicle telematics datasets often contain substantial missing energy-related sensor data, limiting their usefulness for downstream analysis and machine learning applications. This project addresses that challenge by developing a complete machine learning pipeline to reconstruct four critical energy sensors using the Vehicle Energy Dataset (VED).

Starting with raw telemetry data, the pipeline performs data integration, optimization, exploratory data analysis, feature-target analysis, model development, validation, sensor reconstruction, and final dataset assembly.

Ridge Regression was implemented as a linear baseline model, while XGBoost was trained as the primary supervised learning model. XGBoost consistently achieved the best performance and was selected as the final reconstruction model. To further validate the learned feature relationships, Denoising Autoencoders (DAE) and Masked Autoencoders (MAE) were trained on the same feature space. Although they produced low reconstruction error, they did not match the pointwise accuracy of the supervised models, confirming that XGBoost was the most effective approach for reconstructing sparse vehicle energy sensors.

This repository demonstrates a complete end-to-end machine learning workflow for reconstructing sparse vehicle energy data at scale.

---

## Dataset

This project uses the **Vehicle Energy Dataset (VED)**, a large-scale vehicle telematics dataset containing more than **22 million** observations collected from:

- Internal Combustion Engine (ICE)
- Hybrid Electric Vehicle (HEV)
- Plug-in Hybrid Electric Vehicle (PHEV)
- Battery Electric Vehicle (EV)

The original dataset is **not included** in this repository due to its size. It can be downloaded from the original VED repository:

https://github.com/gsoh/VED

Once downloaded, processing begins with **Step 1 – Data Acquisition and Integration**.

---

## Pipeline Overview

```
Vehicle Energy Dataset (VED)
            │
            ▼
Step 1 ── Data Acquisition and Integration
            │
            ▼
Step 2 ── Data Optimization
            │
            ▼
Step 3 ── Exploratory Data Analysis and Data Preparation
            │
            ▼
Step 4 ── Feature-Target Analysis and Model Design
            │
            ▼
Step 5A ── Modeling, Validation, and Sensor Reconstruction
            │
            ▼
Step 5B ── Final Dataset Assembly
            │
            ▼
Step 6 ── Complete Reconstructed Vehicle Energy Dataset
```

---

## Repository Structure

```
Step1_Data_Acquisition/
Step2_Data_Optimization/
Step3_EDA/
Step4_Feature_Target_Analysis/
Step5_Modeling/
Step6_Final_Dataset/
Report/
README.md
```

---

## Technologies

**Data Handling & Storage**
- pandas, numpy, pyarrow, duckdb

**Exploratory Analysis & Visualization**
- matplotlib, seaborn, missingno

**Modeling (Reconstruction)**
- scikit-learn, xgboost, scipy

**Deep Learning (Validation)**
- torch

---

## Results

XGBoost consistently outperformed Ridge Regression across all four reconstruction tasks and was selected as the final model used to reconstruct missing sensor values throughout the Vehicle Energy Dataset.

| Target Sensor | MAE | RMSE | R² |
|---------------|----:|-----:|----:|
| Fuel Rate (L/hr) | 0.0046 | 0.0174 | 0.99994 |
| HV Battery SOC (%) | 5.42 | 8.24 | 0.9446 |
| HV Battery Voltage (V) | 2.56 | 3.76 | 0.9970 |
| Heater Power (W) | 3.38 | 6.62 | 0.99995 |

After model selection, XGBoost was applied to reconstruct missing values for:

- Fuel Rate
- HV Battery State of Charge
- HV Battery Voltage
- Heater Power

across the complete **22-million-row Vehicle Energy Dataset**, producing a fully reconstructed dataset suitable for downstream vehicle energy analysis.

---

## Project Report

A detailed description of the methodology, experiments, model evaluation, and discussion is available in:

**Reconstructing Vehicle Energy Data: A Machine Learning Approach to Robust Sensor Imputation for Sustainable Mobility Analysis**

---

## Citation

If you use this work, please cite the accompanying project report.
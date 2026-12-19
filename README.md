# Vehicle Energy Data Reconstruction Pipeline

An end-to-end machine learning and data engineering pipeline for reconstructing missing vehicle energy sensor measurements across 22.4 million telemetry records using the Vehicle Energy Dataset (VED).

[Research Paper](Paper/Reconstructing_Vehicle_Eneregy_Data.pdf) · [Modeling Notebooks](Step%205B%20-%20Modeling%2C%20Validation%2C%20%26%20Imputation) · [Original Dataset](https://github.com/gsoh/VED)

Project Overview

Vehicle telematics datasets often contain incomplete energy-related sensor measurements because of inconsistent logging and differences in vehicle powertrain configurations. These gaps limit downstream energy consumption, battery behavior, and auxiliary power analysis.

This project addresses the problem as a sensor imputation task, rather than future-value forecasting. Supervised regression models learn relationships between recorded energy measurements and available telemetry features to estimate missing values for four target sensors:
- Fuel Rate (L/hr)
- High-Voltage (HV) Battery State of Charge (%)
- HV Battery Voltage (V)
- Heater Power (W)
Ridge Regression provides a linear baseline, while XGBoost captures nonlinear relationships. Denoising and Masked Autoencoders provide a complementary analysis of feature-space reconstruction.

Key Achievements
Metric	Result
Telemetry records processed	22,436,808
Final dataset dimensions	22,436,808 × 39
Combined in-memory footprint	8.82 GiB → 2.39 GiB
Memory reduction	~73%
Energy sensor targets reconstructed	4
XGBoost held-out test R²	0.9446–0.99995

---

## Dataset and Data Engineering

The pipeline integrates time-stamped dynamic telemetry with static vehicle characteristics from the Vehicle Energy Dataset (VED). Records span internal combustion engine (ICE), hybrid electric (HEV), plug-in hybrid electric (PHEV), and battery electric (EV) vehicles.

Available telemetry includes vehicle speed, engine RPM, mass airflow, engine load, outside air temperature, battery measurements, and fuel-trim measurements, alongside static vehicle descriptors.

### Memory Optimization

Numeric data types were downcast where appropriate, and static text
descriptors were converted to categorical data types. Intermediate
datasets were saved in Parquet format to improve storage efficiency
and support large-scale data processing.

| Powertrain Group | Records | Before | After | Reduction |
|---|---:|---:|---:|---:|
| ICE / HEV | 10,236,957 | 4.67 GiB | 1.33 GiB | ~72% |
| PHEV / EV | 12,199,851 | 4.15 GiB | 1.06 GiB | ~74% |
| **Combined** | **22,436,808** | **8.82 GiB** | **2.39 GiB** | **~73%** |

The original dataset is not included in this repository due to its size. It can be downloaded from the original VED repository linked above. Once downloaded, processing begins with **Step 1 – Data Acquisition and Integration**.

---

## Pipeline Architecture

```mermaid
flowchart TD
    A["Raw VED Telemetry and Static Vehicle Data"] --> B["Step 1: Data Acquisition & Integration"]
    B --> C["Step 2: Data Optimization"]
    C --> D["Step 3: Exploratory Data Analysis & Data Preparation"]
    D --> E["Step 4: Feature-Target Analysis & Model Design"]
    E --> F["Step 5A: Final Dataset Assembly"]
    F --> G["Step 5B: Modeling, Validation & Imputation"]
    G --> H["Ridge Regression"]
    G --> I["XGBoost"]
    G --> J["Denoising & Masked Autoencoders"]
    H --> K["Supervised Model Evaluation"]
    I --> K
    J --> L["Feature-Space Reconstruction Evaluation"]
    K --> M["XGBoost Sensor Imputation"]
    M --> N["Step 6: Final Dataset Construction"]
```

## Modeling and Evaluation

### Supervised Sensor Reconstruction

Each of the four target sensors was modeled independently using
the following methodology:

1. Separate records with observed target measurements from
   records with missing values.
2. Randomly sample up to two million observed records per
   target, depending on data availability.
3. Divide sampled observations into training (70%), validation
   (15%), and test (15%) sets using a fixed random seed.
4. Exclude the target sensor from the input features and fit
   preprocessing exclusively on training data.
5. Apply median imputation and standardization to numerical
   features, and most-frequent imputation and one-hot encoding
   to categorical features.
6. Train Ridge Regression and XGBoost using identical data
   splits and evaluate performance using MAE, RMSE, and R².
7. Apply the selected XGBoost models to missing target values
   in memory-efficient batches while preserving existing
   sensor measurements.

### Deep Learning: Feature-Space Reconstruction

Two PyTorch-based autoencoders were implemented to assess
feature-space structure, informational redundancy, and
reconstruction robustness:

- **Denoising Autoencoder (DAE):** Reconstructs input features
  from noise-corrupted inputs.
- **Masked Autoencoder (MAE):** Reconstructs input features
  from partially masked inputs.

The target sensor was excluded from the autoencoder inputs.
Training, validation, and test datasets were capped at
200,000, 50,000, and 50,000 observations, respectively.

Autoencoder performance was evaluated using MSE, MAE, and RMSE.
These experiments assessed feature-space reconstruction rather
than direct target-sensor imputation accuracy, providing a
complementary analysis of the underlying telemetry data.

---

## Results

### Supervised Model Performance

Ridge Regression and XGBoost were evaluated on identical held-out
test sets using Mean Absolute Error (MAE), Root Mean Squared Error
(RMSE), and the Coefficient of Determination (R²).

| Target Sensor | Ridge MAE | XGBoost MAE | Ridge RMSE | XGBoost RMSE | Ridge R² | XGBoost R² |
|---|---:|---:|---:|---:|---:|---:|
| Fuel Rate (L/hr) | 0.1767 | **0.00462** | 0.4086 | **0.01735** | 0.9673 | **0.99994** |
| HV Battery SOC (%) | 17.82 | **5.42** | 21.80 | **8.24** | 0.6125 | **0.9446** |
| HV Battery Voltage (V) | 16.01 | **2.5607** | 20.83 | **3.7596** | 0.9084 | **0.9970** |
| Heater Power (W) | 335.70 | **3.38** | 518.85 | **6.62** | 0.6957 | **0.99995** |

XGBoost consistently outperformed Ridge Regression across all
four reconstruction targets, achieving:

- Mean R² of 0.9854 across all four targets.
- Approximately 97% reduction in Fuel Rate MAE.
- Approximately 99% reduction in Heater Power MAE.
- Substantial improvements in battery state-of-charge and
  voltage estimation.

Based on these results, XGBoost was selected as the final
model for each sensor imputation task.

### Predicted vs. Actual Values

The following visualizations compare XGBoost estimates with
observed sensor measurements in the held-out test sets.

| Fuel Rate | Heater Power |
|:---:|:---:|
| ![Fuel Rate](Images/xgboost%20_predicted%20_vs_actual%20_fuel%20_rate.png) | ![Heater Power](Images/xgboost_predicted_vs_actual_heater_power.png) |
| **HV Battery SOC** | **HV Battery Voltage** |
| ![Battery SOC](Images/xgboost_predicted_vs_actual_hv_battery_soc.png) | ![Battery Voltage](Images/xgboost_predicted_vs_actual_hv_battery_v.png) |

### Autoencoder Reconstruction Performance

| Target-Specific Feature Set | DAE MSE | Masked AE MSE |
|---|---:|---:|
| Fuel Rate | 0.000448 | 0.008850 |
| HV Battery SOC | 0.001005 | 0.009584 |
| HV Battery Voltage | 0.001300 | 0.010274 |
| Heater Power | 0.000471 | 0.008881 |

The Denoising Autoencoder achieved lower feature reconstruction
MSE across all four feature sets.

These metrics reflect reconstruction of preprocessed input
features and are distinct from the supervised sensor imputation
performance metrics. Additional autoencoder evaluation metrics,
including MAE and RMSE, are available in the research paper.

## Final Dataset

The selected XGBoost models were applied to missing target
measurements in memory-efficient batches, preserving originally
recorded sensor values.

The four target-specific outputs were consolidated into a single
Parquet dataset.

| Dataset Property | Result |
|---|---|
| Total Records | 22,436,808 |
| Total Columns | 39 |
| Reconstructed Sensor Variables | 4 |
| File Format | Apache Parquet |
| Output File | `vehicle_energy_dataset_all_targets_imputed.parquet` |

The reconstructed dataset provides a foundation for downstream
research and analysis, including:

- Vehicle energy consumption and fuel efficiency
- High-voltage battery performance
- Auxiliary power consumption
- Energy behavior across vehicle powertrains
- Sustainable mobility research

Imputed values represent model-generated estimates rather than
directly observed sensor measurements.

---

## Repository Structure

| Stage | Purpose |
|---|---|
| [Step 1 — Data Acquisition & Integration](Step%201%20-%20Data%20Aquisition%20%26%20Integration) | Acquire and integrate static and dynamic vehicle data |
| [Step 2 — Data Optimization](Step%202%20-%20Data%20Optimization) | Optimize data types, memory usage, and storage |
| [Step 3 — Exploratory Data Analysis & Data Preparation](Step%203%20-%20Exploratory%20Data%20Analysis%20%26%20Data%20Preparation) | Analyze missingness, data distributions, and prepare data |
| [Step 4 — Feature-Target Analysis & Model Design](Step%204%20-%20Feature-Target%20Analysis%20%26%20Model%20Design) | Evaluate feature-target relationships and design modeling strategies |
| [Step 5A — Final Dataset Assembly](Step%205A%20-%20Final%20Dataset%20Assembly) | Assemble the final modeling dataset |
| [Step 5B — Modeling, Validation & Imputation](Step%205B%20-%20Modeling%2C%20Validation%2C%20%26%20Imputation) | Train and evaluate models and reconstruct missing sensor values |
| [Step 6 — Final Dataset Construction](Step%206%20-%20Final%20Dataset%20Construction) | Consolidate reconstructed sensor variables into the final dataset |
| [Images](Images) | Model evaluation visualizations |
| [Paper](Paper) | Research methodology, experimental results, and discussion |

### Target-Specific Modeling Notebooks

- [Fuel Rate](Step%205B%20-%20Modeling%2C%20Validation%2C%20%26%20Imputation/modeling_and_impute_final_FuelRate_step5B.ipynb)
- [HV Battery State of Charge](Step%205B%20-%20Modeling%2C%20Validation%2C%20%26%20Imputation/modeling_and_impute_final_HVbatterySOC_step5B.ipynb)
- [HV Battery Voltage](Step%205B%20-%20Modeling%2C%20Validation%2C%20%26%20Imputation/modeling_and_impute_final_HVbatteryVoltage_%20step5B.ipynb)
- [Heater Power](Step%205B%20-%20Modeling%2C%20Validation%2C%20%26%20Imputation/modeling_and_impute_final_HeaterPowerWatts_step5B.ipynb)

---

## Technologies

| Category | Technologies |
|---|---|
| Programming | Python |
| Development Environment | Google Colab, Jupyter Notebook |
| Data Engineering & Storage | pandas, NumPy, PyArrow, DuckDB, Apache Parquet |
| Statistical & Machine Learning | scikit-learn, SciPy, XGBoost |
| Deep Learning | PyTorch |
| Exploratory Data Analysis & Visualization | Matplotlib, Seaborn, missingno |
| Version Control | Git, GitHub |

---

## Reproducing the Pipeline

### Setup

The original dataset and generated Parquet files are not distributed here due to their size.
1. Obtain the raw static and dynamic data from the original VED repository.
2. Clone this repository and install its dependencies:

   ```bash
   git clone https://github.com/leahmw2000/vehicle-energy-ml-pipeline.git
   cd vehicle-energy-ml-pipeline
   pip install -r requirements.txt

3. Open the notebooks in Google Colab or an appropriate Jupyter environment. Update the project and data paths in each notebook to match your storage layout. The original implementation uses Google Drive paths.
4. Execute Steps 1 through 5A in order, ensuring intermediate files are written to the locations expected by subsequent notebooks.
5. Run each of the four Step 5B target-specific notebooks.
6. Execute the [final dataset construction notebook](Step%206%20-%20Final%20Dataset%20Construction/merge_all_imputed_step6.ipynb) to combine the reconstructed targets.
Full-scale execution requires sufficient RAM, storage, and training time; GPU acceleration is useful for the autoencoders. Dependency versions are not currently pinned.
   
Limitations and Future Work
- The reported test results use a random row-level split, not an independent vehicle-level or trip-level holdout. Related observations may appear in different splits, so the results do not establish generalization to unseen vehicles or trips.
- Evaluation uses observed sensor measurements. Accuracy on genuinely missing values cannot be measured directly without independent ground truth.
- Some missing measurements are structural: a particular sensor may not be applicable to a particular powertrain. Downstream analyses should distinguish applicable measurements from model-generated estimates where a sensor is not physically meaningful.
- Future evaluation could use vehicle- or trip-grouped splits, realistic missingness masks, and feature leakage audits. Temporal models and additional sensor targets are also potential research extensions.

---

## Research Paper

[**Reconstructing Vehicle Energy Data: A Machine Learning Approach to Robust Sensor Imputation for Sustainable Mobility Analysis**](Paper/Reconstructing_Vehicle_Eneregy_Data.pdf)

Leah Dotson and Bhargav Amin — University of Texas at Arlington.

The accompanying academic project report provides detailed methods, experimental evaluation, model comparisons, visualizations, and discussion.

---

## Dataset Citation and License

Oh, G., LeBlanc, D. J., & Peng, H. (2020). *Vehicle Energy Dataset (VED): A Large-Scale Dataset for Vehicle Energy Consumption Research*. IEEE Transactions on Intelligent Transportation Systems. [DOI: 10.1109/TITS.2020.3035596](https://doi.org/10.1109/TITS.2020.3035596).

The original dataset is available under its [Apache 2.0 license](https://github.com/gsoh/VED/blob/master/LICENSE). This project's source code is distributed under the [MIT License](LICENSE).

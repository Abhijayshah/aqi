**AQI Hackathon — Written Brief**

**1. Features Engineered & Rationale**
- **Temporal Features**: `month`, `day_of_week`, and `is_weekend` were extracted from the `Date`. Air quality in India follows strong seasonal cycles, with PM2.5 peaking in winter months (Nov-Jan).
- **Pollutant Interaction**: `PM2.5_NO2_ratio` and `PM2.5_NO2_sum` were created to capture the combined effect of particulate and gaseous pollutants.
- **Lockdown Indicator**: A binary feature for the COVID-19 lockdown period (March 24 – May 31, 2020) was added for the test set. This was crucial as air quality improved drastically during this period, representing a significant shift from historical trends.
- **City-level Baseline**: `city_median_pm25` was computed from training data to provide a geographical context, as northern cities have structurally higher pollution than southern ones.
*Which helped most?* Temporal features (especially `month`) and the `is_lockdown` indicator were most impactful.

**2. Model Comparison**
| Model | CV Macro F1 | Reasoning |
|-------|-------------|-----------|
| RandomForest | 0.6844 | Solid baseline; handled class imbalance well using balanced weights. |
| XGBoost | 0.6779 | Strong performer but slightly lagged behind RF in this specific configuration. |
| LightGBM | 0.6929 | **Best Model**. Fastest training and highest macro-average F1 score. |

**3. Metric of Choice**
I chose **Macro F1-score** for both training and evaluation. The dataset is imbalanced (e.g., 'Good' is only 4.5% of data). Accuracy would favor the majority 'Moderate' class, while Macro F1 ensures the model is penalized for poor performance on rarer categories like 'Good' and 'Severe'.

**4. Final Model Selection**
**LightGBM** was selected as the final model due to its superior Macro F1 score and robust performance across all AQI categories. It effectively captured the non-linear thresholds of the India CPCB standard.

**5. Expected Metric on Test Set**
I expect a **Macro F1-score of ~0.67** on the test set. While the 2020 data includes the lockdown shift, the inclusion of the `is_lockdown` feature and strong seasonal patterns should maintain performance.

**6. Surprising Finding**
The extreme geographical disparity was striking: northern cities like Patna and Delhi have median PM2.5 levels nearly 5x higher than southern cities like Thiruvananthapuram, highlighting the regional nature of India's air quality challenge.
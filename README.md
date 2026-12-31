## Model Performance

Logistic Regression was selected after comparing seven machine learning models using stratified five-fold cross-validation.

| Metric | Default Threshold | Optimized Threshold |
|---|---:|---:|
| Threshold | 0.50 | 0.32 |
| Accuracy | 80.41% | 76.01% |
| Precision | 66.23% | 53.56% |
| Recall | 53.48% | 72.46% |
| F1-score | 59.17% | 61.59% |
| ROC-AUC | 84.24% | 84.24% |

### Key Achievements

- Best cross-validation ROC-AUC: 84.77%.
- Held-out test ROC-AUC: 84.24%.
- Improved churn recall by 18.98 percentage points through threshold optimization.
- Improved F1-score by 2.42 percentage points.
- Successfully deployed an interactive dashboard using Streamlit Community Cloud.

Threshold optimization prioritizes churn detection at the expense of precision and accuracy. Revenue exposure estimates are illustrative and do not represent validated financial losses.

## Live Application

[Launch Customer Churn Intelligence Dashboard](https://customer-churn-intelligence-swetha.streamlit.app/)

## Dashboard Screenshots

### Executive Dashboard
![Executive Dashboard](dashboard/executive_dashboard.png)

### Customer Analytics
![Customer Analytics](dashboard/customer_analytics.png)

### Individual Churn Prediction
![Churn Prediction](dashboard/churn_prediction.png)

### Batch Prediction
![Batch Prediction](dashboard/batch_prediction.png)

### Model Performance
![Model Performance](dashboard/model_performance.png)
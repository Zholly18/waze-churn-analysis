# Waze User Churn Analysis & Prediction

An independent, end-to-end product analytics and machine learning portfolio project inspired by the Waze case study from the **Google Advanced Data Analytics Professional Certificate**.

Rather than presenting six separate course projects, I consolidated and extended the original coursework into a single analytical workflow. Building on the course dataset and exercises, I expanded the data-quality assessment, statistical analysis, feature engineering and model evaluation. A particular focus of my work was exploring three distinct classification threshold optimization techniques and evaluating their implications for business decisions.

To communicate the findings to both technical and business audiences, I also prepared a comprehensive data dictionary, a PACE strategy document and an executive presentation.

**Start here:** [Jupyter notebook](waze_churn_analysis.ipynb) · [Executive summary (PDF)](executive_summary.pdf) · [PACE strategy document (PDF)](pace_strategy_document.pdf)

## 1. Business problem

How can user behavior help identify users who are at risk of churn?

The business objective is to support user retention by identifying behavioral patterns associated with churn, testing relevant hypotheses and developing a binary classifier that could inform low-risk retention initiatives. The model prioritizes recall, while precision and intervention costs remain important constraints.

## 2. Dataset

The educational dataset contains **14,999 user records and 13 original variables**, covering monthly app usage, driving activity, account history, device type and churn status.

- **14,299** labeled users, after excluding 700 records with unknown churn status from supervised learning.
- **2,536 churned users (17.7%)** and **11,763 retained users (82.3%)**.
- Eight engineered features capture aspects of driving intensity, session frequency and engagement.

Detailed field definitions, feature engineering and preprocessing are documented in the [data dictionary](data_dictionary.md).

## 3. Analytical methodology

The project follows the **PACE framework** (Plan, Analyze, Construct, Execute).

| Stage | Activities |
| --- | --- |
| Plan | Business problem, analytical objectives, stakeholder needs and success metrics |
| Analyze | Data-quality assessment, exploratory data analysis, visualization, hypothesis testing and confidence intervals |
| Construct | Feature engineering, Logistic Regression, Random Forest, XGBoost, randomized hyperparameter search, four-fold cross-validation and threshold optimization |
| Execute | Model comparison, test-set evaluation, confusion matrix, feature importance and business recommendations |

### Key analytical findings

- Churned users were active on a median of **8 days**, compared with **17 days** for retained users.
- Churned users completed slightly more drives (median: 50 versus 47) but concentrated their driving into fewer days.
- Among users with at least one driving day, the median distance per driving day was **523 km** for churned users versus **273 km** for retained users.
- Welch’s two-sample t-test (p = 0.143) and a two-proportion z-test (p = 0.684) found insufficient evidence of differences in mean drives or churn rates between device groups at the 5% significance level.

The findings suggest that regularity of engagement deserves further investigation. They do not establish causal relationships.

## 4. Machine learning and threshold optimization

Three classification models were evaluated using different threshold-selection techniques to demonstrate a range of approaches.

| Model | Threshold-selection method | Threshold | Evaluation set | Precision | Recall | F1 |
| --- | --- | ---: | --- | ---: | ---: | ---: |
| Logistic Regression | Training-set heuristic: recall–accuracy trade-off | 0.188 | Test | 0.329 | 0.712 | **0.450** |
| Random Forest | Maximize Youden’s J statistic | 0.495 | Validation | 0.326 | 0.682 | 0.442 |
| XGBoost | Maximize F2-score | 0.413 | Validation | 0.260 | **0.848** | 0.398 |

Random Forest and XGBoost used training-set out-of-fold predictions for threshold selection. Logistic Regression used an 80/20 train/test split, while the ensemble models used 60/20/20 train/validation/test splits. The results are an exploratory comparison rather than a controlled benchmark on a common validation set.

Logistic Regression remained a competitive, computationally efficient baseline. XGBoost was selected because its higher recall aligns with the recall-oriented business objective, accepting a precision trade-off.

### Final XGBoost test performance

| Metric | Score |
| --- | ---: |
| Recall | **0.858** |
| Precision | 0.260 |
| F1-score | 0.399 |
| ROC-AUC | 0.743 |
| Average precision | 0.380 |
| Accuracy | 0.542 |

At a threshold of 0.413, the model identified **435 of 507 churned users** but incorrectly flagged **1,238 retained users**. This highlights why business costs and campaign capacity matter alongside model metrics.

## 5. Business recommendations and limitations

- Investigate engagement frequency and the needs of high-intensity users, rather than targeting users by device type alone.
- Evaluate low-cost, non-intrusive retention actions through controlled experiments.
- Define the operating threshold according to intervention costs and capacity.
- Collect time-ordered behavioral data, confirm that features precede churn and compare models on a fresh common holdout.

Data-quality issues, missing labels, class imbalance and differing evaluation schemes limit generalization. The project demonstrates retrospective churn classification; it does not establish production readiness or a measured reduction in churn.

## 6. Tools and skills

**Python** · **pandas** · **NumPy** · **Matplotlib** · **Seaborn** · **SciPy** · **statsmodels** · **scikit-learn** · **XGBoost** · **Jupyter Notebook**

Product analytics · exploratory data analysis · data cleaning · data visualization · statistical hypothesis testing · feature engineering · classification · hyperparameter tuning · threshold optimization · model evaluation · stakeholder communication

## 7. Repository structure

```text
waze-churn-analysis/
├── README.md
├── waze_churn_analysis.ipynb
├── data/
│   └── waze_dataset.csv
├── data_dictionary.md
├── pace_strategy_document.pdf
└── executive_summary.pdf
```

## 8. Running the notebook

1. Install Python and the required libraries:

   ```bash
   pip install jupyter pandas numpy matplotlib seaborn scipy statsmodels scikit-learn xgboost
   ```

2. Place the dataset at `data/waze_dataset.csv` relative to the notebook.
3. From the repository root, open `waze_churn_analysis.ipynb` in Jupyter and run the cells in order.

The notebook was developed with Python 3.13.9 and includes saved outputs. Hyperparameter searches may take several minutes or longer, depending on hardware and library versions.

## 9. Acknowledgements

The original case study, dataset and course exercises originate from the Google Advanced Data Analytics Professional Certificate. This portfolio project consolidates and extends the coursework. It is an independent educational project and is not affiliated with Waze or an operational Waze analytics system.

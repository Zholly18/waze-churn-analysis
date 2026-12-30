# Data Dictionary | Waze User Churn Analysis & Prediction

**Version:** 2.1 · **Stage:** Final modeling (Course 6) · **Updated:** 2026-12-27

## 1. Dataset overview

| Attribute | Value |
| --- | --- |
| Source file | `data/waze_dataset.csv` |
| Origin | Waze educational case study, Google Advanced Data Analytics Professional Certificate |
| Granularity | One row per user record; all 14,999 IDs are unique |
| Original observations | 14,999 |
| Original columns | 13 (1 identifier, 1 target, 11 candidate predictors) |
| Derived variables | 8 engineered features and 2 encoded variables |
| Observation period | One month for monthly activity measures; cumulative history since onboarding for lifetime measures |
| Target variable | `label`; encoded as `label2` for modeling |
| Missing target values | 700 (4.67% of all observations) |
| Labeled observations | 14,299: 11,763 retained (82.26%), 2,536 churned (17.74%) |
| Duplicate IDs / exact duplicate rows | 0 / 0 |
| Final model inputs | 14 predictors for Logistic Regression; 19 predictors for Random Forest and XGBoost |

The data is used in an educational case study and should not be presented as verified operational Waze data. Original-column counts, dtypes, ID uniqueness and data-quality checks were verified against the supplied CSV. Feature definitions and modeling treatments follow the final consolidated notebook.

## 2. Original variables

| Variable | pandas dtype | Role | Definition | Unit / values | Time window | Missing |
| --- | --- | --- | --- | --- | --- | ---: |
| `ID` | `int64` | Identifier | Identifier assigned to a user record. | Integer ID | N/A | 0 |
| `label` | `object` | Target | Whether the user stopped using or uninstalled the app during the observed month. | `churned`, `retained`, missing | Observed month | 700 |
| `sessions` | `int64` | Candidate feature | Count of times the user opened the app. | Sessions | Observed month | 0 |
| `drives` | `int64` | Candidate feature | Count of driving events that meet a minimum distance of 1 km. | Drives | Observed month | 0 |
| `total_sessions` | `float64` | Candidate feature | Estimated cumulative session count from onboarding; a model-derived measure, not an exact event count. | Estimated sessions | Since onboarding | 0 |
| `n_days_after_onboarding` | `int64` | Candidate feature | Elapsed time since the user registered for the app. | Days | Since onboarding | 0 |
| `total_navigations_fav1` | `int64` | Candidate feature | Cumulative navigations to the user's first favorite location. | Navigations | Since onboarding | 0 |
| `total_navigations_fav2` | `int64` | Candidate feature | Cumulative navigations to the user's second favorite location. | Navigations | Since onboarding | 0 |
| `driven_km_drives` | `float64` | Candidate feature | Aggregate distance driven. | Kilometers (km) | Observed month | 0 |
| `duration_minutes_drives` | `float64` | Candidate feature | Aggregate driving time. | Minutes | Observed month | 0 |
| `activity_days` | `int64` | Candidate feature | Count of distinct days on which the app was opened. | Days | Observed month | 0 |
| `driving_days` | `int64` | Candidate feature | Count of distinct days with qualifying driving activity (at least 1 km). | Days | Observed month | 0 |
| `device` | `object` | Candidate feature | Device type associated with session initiation. | `Android`, `iPhone` | Session; exact aggregation rule unspecified | 0 |

`object` is the dtype observed when reading the CSV in the reviewed notebook. Both `label` and `device` are categorical variables in analytical terms.

## 3. Engineered variables

These eight features are calculated in the consolidated notebook and are not part of the original CSV. Missing-value counts refer to the 14,299 labeled observations before model-specific preprocessing; for the four EDA ratios, the original 14,999-row counts are also shown.

| Variable | pandas dtype | Definition | Formula / construction | Unit / values | Time window | Missing: raw / labeled |
| --- | --- | --- | --- | --- | --- | ---: |
| `km_per_drive` | `float64` | Average distance per recorded drive for a user. | `driven_km_drives / drives` | km/drive | Observed month | 106 / 102 |
| `km_per_driving_day` | `float64` | Average distance per driving day for a user. | `driven_km_drives / driving_days` | km/driving day | Observed month | 1,024 / 983 |
| `drives_per_driving_day` | `float64` | Average number of drives per driving day for a user. | `drives / driving_days` | drives/driving day | Observed month | 1,024 / 983 |
| `percent_sessions_in_last_month` | `float64` | Ratio of monthly sessions to estimated cumulative sessions. | `sessions / total_sessions` | Dimensionless ratio | Month / since onboarding | 0 / 0 |
| `professional_driver` | `int64` | Binary proxy for high driving activity; does not establish occupation. | 1 if `drives >= 60` and `driving_days >= 15`; otherwise 0 | 0, 1 | Observed month | Not created at raw stage / 0 |
| `total_sessions_per_day` | `float64` | Estimated average daily app usage since onboarding. | `total_sessions / n_days_after_onboarding` | Estimated sessions/day | Since onboarding | Not created at raw stage / 0 |
| `km_per_hour` | `float64` | Ratio of aggregate distance to aggregate driving duration, expressed in km/h. | `(driven_km_drives / duration_minutes_drives) * 60` | km/h (behavioral proxy) | Observed month | Not created at raw stage / 0 |
| `percent_of_drives_to_favorite` | `float64` | Ratio of cumulative navigations to both favorite locations to estimated cumulative sessions; proxy for favorite-location navigation intensity. | `(total_navigations_fav1 + total_navigations_fav2) / total_sessions` | Dimensionless ratio (not necessarily a valid percentage) | Since onboarding | Not created at raw stage / 0 |

### 3.1. Denominator and interpretation policy

- The first three ratios replace zero `drives` or `driving_days` with `NaN` before division. Undefined ratios must not automatically be interpreted as observed zero activity.
- The other ratios use direct division. In the supplied CSV, `total_sessions`, `n_days_after_onboarding` and `duration_minutes_drives` are strictly positive (observed minima approximately 0.2202, 4 and 18.28, respectively). Introduce denominator guards if future data can contain zeros.
- `percent_sessions_in_last_month` ranges from 0 to approximately 1.531 in the original data, with a median of 0.423. Values above 1 reflect monthly counts exceeding the estimated cumulative count; they cannot be interpreted as exact lifetime percentages.
- `professional_driver` is computed before any model-specific outlier capping. Among labeled users, 2,488 (17.40%) meet this activity rule. The feature must not be interpreted as a verified job classification.
- `km_per_hour` has a labeled-data median of approximately 122.1 km/h and a maximum of 23,642.9 km/h. Physically unrealistic values indicate data-definition or measurement issues; the feature is retained only as a behavioral proxy.
- `percent_of_drives_to_favorite` has a labeled-data median of approximately 0.654 and a maximum of 777.564. It exceeds 1 for 5,483 labeled observations. Because the denominator is estimated sessions rather than a verified count of all drives, this ratio is not a literal share of drives to favorite destinations.
- Ratios are stored as decimal values, not multiplied by 100. Values outside the expected range are documented rather than silently capped or corrected in the tree-based modeling dataset.

The formulas describe the engineered values before preprocessing. In the Logistic Regression branch, some original and engineered variables are clipped independently, so their processed values should not be interpreted as exact ratios of the corresponding clipped inputs.

## 4. Encoded variables

| Variable | pandas dtype | Role | Construction | Missing: labeled |
| --- | --- | --- | --- | ---: |
| `label2` | `int64` | Binary target | `churned = 1`, `retained = 0` | 0 |
| `device_num` | `int64` | Binary predictor | `Android = 0`, `iPhone = 1` | 0 |

The 700 rows with missing `label` are removed before encoding. Unknown churn status is never interpreted as retention.

The original `label` and `device` remain in descriptive data but are excluded from model inputs to prevent target leakage and redundant categorical representations.

## 5. Model-specific feature usage and preprocessing

| Variable | Logistic Regression | Random Forest / XGBoost |
| --- | --- | --- |
| `ID` | Excluded | Excluded |
| `label` | Excluded | Excluded |
| `label2` | Target (y) | Target (y) |
| `device` | Excluded; use encoded variable | Excluded; use encoded variable |
| `device_num` | Yes | Yes |
| `sessions` | Excluded due to high correlation with `drives` | Yes |
| `drives` | Yes | Yes |
| `total_sessions` | Yes | Yes |
| `n_days_after_onboarding` | Yes | Yes |
| `total_navigations_fav1` | Yes | Yes |
| `total_navigations_fav2` | Yes | Yes |
| `driven_km_drives` | Yes | Yes |
| `duration_minutes_drives` | Yes | Yes |
| `activity_days` | Yes | Yes |
| `driving_days` | Excluded due to high correlation with `activity_days` | Yes |
| `km_per_drive` | Yes | Yes |
| `km_per_driving_day` | Yes | Yes |
| `drives_per_driving_day` | Yes | Yes |
| `percent_sessions_in_last_month` | Yes | Yes |
| `professional_driver` | Yes | Yes |
| `total_sessions_per_day` | Not yet engineered at this stage | Yes |
| `km_per_hour` | Not yet engineered at this stage | Yes |
| `percent_of_drives_to_favorite` | Not yet engineered at this stage | Yes |
| **Number of predictors** | **14** | **19** |

### 5.1. Logistic Regression (Course 5)

- The labeled data is copied into `waze_ols` for exploratory Logistic Regression modeling.
- Upper-tail clipping at the 95th percentile is applied to `sessions`, `drives`, `total_sessions`, `total_navigations_fav1`, `total_navigations_fav2`, `driven_km_drives`, `duration_minutes_drives`, `km_per_drive`, `km_per_driving_day`, `drives_per_driving_day` and `percent_sessions_in_last_month`.
- The three undefined driving ratios are set to zero where the corresponding count of drives or driving days is zero. This is a simplifying imputation assumption, not a measured value. No missing predictor values remain in this branch.
- Predictors are not standardized. Raw coefficient magnitudes are therefore not directly comparable across variables.
- Clipping thresholds are calculated before the stratified 80/20 split (11,439 training and 2,860 test observations). This exploratory preprocessing limitation is documented in the notebook; a stricter evaluation would estimate preprocessing thresholds using training data only.

### 5.2. Random Forest and XGBoost (Course 6)

- The labeled dataset is copied into `waze_rf`; the three additional features from Course 6 are included.
- No outlier capping is applied to this branch. The original engineered driving ratios retain their `NaN` values, handled by the tree-based estimators used in the notebook.
- A stratified 60/20/20 train-validation-test split is used: 8,579 training, 2,860 validation and 2,860 test observations.
- The Logistic Regression results are an exploratory baseline rather than a strictly comparable validation benchmark. The test observations had already been examined in the earlier Logistic Regression stage.
- No feature representing the target itself or the user's ID is supplied to either classifier.

## 6. Data quality and modeling limitations

### 6.1. Logical consistency checks

The following counts were reproduced from the supplied original CSV and the labeled modeling population.

| Validation rule | Affected records: raw (14,999) | Affected records: labeled (14,299) | Interpretation |
| --- | ---: | ---: | --- |
| `driving_days > activity_days` | 0 | 0 | No violation of this rule was observed. |
| `(driving_days == 0) & (driven_km_drives > 0)` | 1,024 | 983 | Positive distance with no recorded driving days; possible metric or data inconsistency. |
| `(drives == 0) & (driven_km_drives > 0)` | 106 | 102 | Positive distance with no recorded qualifying drives; possible metric or data inconsistency. |
| `sessions > total_sessions` | 19 | 18 | Monthly sessions exceed estimated cumulative sessions; may reflect estimation limitations. |
| `percent_of_drives_to_favorite > 1` | Not created at raw stage | 5,483 | Proxy ratio exceeds the expected range of a literal proportion. |

The raw-data counts in the first four rows correspond to 0.00%, 6.83%, 0.71% and 0.13% of the original dataset, respectively. Checks can overlap and must not be summed to estimate distinct affected users. Root causes are not established, and the flagged observations are retained rather than automatically deleted.

### 6.2. Additional considerations

- **Missing target:** the missingness mechanism is not established; labeled-only training may introduce selection bias.
- **Class imbalance:** churn is the minority class (17.74% of labeled records). Recall is prioritized for the case study, while precision, F1, ROC-AUC and Average Precision help assess the trade-off.
- **Exploratory clipping:** the EDA notebook now uses a separate `waze_capped` copy to illustrate clipping at the 95th percentile, preserving the main data for subsequent analysis.
- **Temporal scope:** the exact calendar dates, detailed churn labeling rule and feature cutoff are not available in the reviewed materials. Verify that predictors precede churn before using the model for prospective prediction; otherwise describe the results as retrospective churn classification.
- **Unknown aggregation rules:** the device selection rule for users starting sessions on multiple devices is unspecified. The meaning and collection of unusually high distances, speeds and favorite-navigation ratios require further clarification.
- **Publication:** verify permission to redistribute the original educational dataset before including the CSV in a public repository.

## 7. Data provenance and maintenance

This dictionary documents the educational Waze user churn dataset and the consolidated analysis accompanying this project. The dataset originates from the Google Advanced Data Analytics Professional Certificate case study. Field definitions, derived-variable formulas, preprocessing and model-specific inputs follow the project implementation.

Update this document if the dataset, feature definitions or preprocessing change.

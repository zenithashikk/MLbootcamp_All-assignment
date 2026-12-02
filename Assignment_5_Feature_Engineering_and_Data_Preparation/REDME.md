# Assignment 5: Feature Engineering & Data Preparation

**Machine Learning & AI BootCamp | MLB-2**  
**Instructor:** Fahd  
**Student:** Ashik Mahmud  
**Date:** December 2, 2026

## Overview

This assignment focuses on practical Feature Engineering and Data Preparation techniques using Python, Pandas, and Scikit-learn.

The assignment uses a music streaming platform dataset called **SoundWave Music Platform**, which contains user listening behavior, subscription information, device preferences, and churn risk.

The main objective is to transform raw user data into meaningful features and prepare it for machine learning while preventing data leakage.

##  Learning Objectives

- Perform dataset loading and exploratory inspection.
- Extract meaningful datetime-based features.
- Create domain-specific behavioral features.
- Apply ordinal and one-hot encoding.
- Perform numerical discretization and binning.
- Implement stratified train-test splitting.
- Apply feature scaling without data leakage.
- Build an end-to-end Scikit-learn preprocessing pipeline.

## 🛠️ Technologies & Libraries

- Python
- NumPy
- Pandas
- Matplotlib
- Seaborn
- Scikit-learn
- Jupyter Notebook

## Assignment Exercises

### Exercise 1: Loading & Inspecting the Dataset
- Load the SoundWave dataset.
- Inspect dataset shape and first five rows.
- Check target class distribution using `value_counts()`.
- Examine column information and data types.

### Exercise 2: Datetime Feature Engineering
- Convert `signup_date` into datetime format.
- Extract `signup_month`.
- Extract `signup_day_name`.
- Calculate `tenure_days`.

### Exercise 3: Domain-Specific Feature Creation
Created meaningful behavioral features:

- `songs_listened`: Estimated daily songs listened to.
- `skip_rate`: Ratio of skipped songs to estimated songs listened to.
- `is_curator`: Binary indicator based on playlists created.

### Exercise 4: Categorical Encoding
- Ordinal Encoding for `subscription_tier`.
- One-Hot Encoding for `device_type`.
- Used `pd.get_dummies()` with `drop_first=True`.

### Exercise 5: Discretization & Binning
Applied `pd.cut()` to divide users into three age groups:

- Young (18–25)
- Adult (26–40)
- Mature (41+)

### Exercise 6: Stratified Train-Test Split
- Separated features and target.
- Applied an 80/20 train-test split.
- Used `random_state=42`.
- Used stratification to preserve target class proportions.

### Exercise 7: Leakage-Free Feature Scaling
- Implemented `StandardScaler()`.
- Fitted the scaler only on training data.
- Transformed test data using training-set parameters.
- Verified scaled training data mean and standard deviation.

### Exercise 8: Scikit-Learn Preprocessing Pipeline
Built an end-to-end machine learning pipeline using:

- `ColumnTransformer`
- `StandardScaler`
- `OneHotEncoder`
- `LogisticRegression`
- `Pipeline`

The pipeline combines numerical scaling, categorical encoding, and classification into a single workflow.

## 📊 Dataset Information

| Attribute | Value |
|---|---|
| Dataset | SoundWave Music Users |
| Target Variable | `churn_risk` |
| Training Data | 80% |
| Testing Data | 20% |

### Target Distribution

- No Churn Risk (0): 30 users
- Churn Risk (1): 10 users

## 📈 Results

### Stratified Split Verification

| Dataset | Churn Risk Percentage |
|---|---:|
| Training Set | 25% |
| Testing Set | 25% |

### Feature Scaling Verification

- Training feature means approximately equal to 0.
- Training feature standard deviations approximately equal to 1.

### Model Performance

| Metric | Result |
|---|---:|
| Model | Logistic Regression |
| Test Accuracy | 100% |

**Note:** The dataset contains only 40 records. Therefore, the 100% test accuracy should be interpreted cautiously and does not establish real-world generalization. Further validation on a larger independent dataset is necessary.

## 🔐 Key Learning: Data Leakage Prevention

One of the most important concepts in this assignment was preventing data leakage.

The scaler was fitted exclusively on the training dataset:

```python
scaler.fit_transform(X_train)
scaler.transform(X_test)
```

Similarly, the Scikit-learn Pipeline ensures that preprocessing steps are fitted on training data when the model is trained.

##  Key Takeaways

Through this assignment, I gained practical experience in:

- Transforming raw data into meaningful machine learning features.
- Handling categorical and numerical variables.
- Extracting useful information from datetime columns.
- Understanding stratified sampling.
- Preventing data leakage during preprocessing.
- Building reproducible machine learning workflows.

##  Repository Structure

```text
Assignment-05/
│
├── Assignment_5_Feature_Engineering_and_Data_Preparation.ipynb
├── README.md
└── soundwave_music_users.csv
```

##  Learning Journey

This assignment is part of my ongoing **Machine Learning & AI BootCamp (MLB-2)** journey.


---

⭐ If you find this repository helpful, feel free to explore and connect with me.

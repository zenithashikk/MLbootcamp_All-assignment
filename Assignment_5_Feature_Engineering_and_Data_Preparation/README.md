# Assignment 5: Feature Engineering & Data Preparation

A Machine Learning & AI BootCamp assignment exploring feature engineering, categorical encoding, scaling, train-test splitting, and data leakage prevention using the **SoundWave Music Platform** case study.

## Overview

The notebook analyzes `soundwave_music_users.csv`, a 40-row dataset containing demographic, subscription, listening, and device behavior for music users. The target variable is `churn_risk`, where `0` indicates low churn risk and `1` indicates high churn risk.

The assignment demonstrates how to transform raw data into machine-learning-ready features and build a leakage-safe preprocessing pipeline.

## Dataset

The dataset contains 10 original columns:

| Column | Description |
|---|---|
| `user_id` | Unique SoundWave user identifier |
| `signup_date` | Date the user joined SoundWave |
| `age` | User age |
| `subscription_tier` | Free, Bronze, Silver, or Gold |
| `primary_genre` | User's primary music genre |
| `daily_listen_mins` | Daily listening time in minutes |
| `songs_skipped_per_day` | Number of songs skipped each day |
| `playlists_created` | Number of playlists created |
| `device_type` | Desktop, Mobile, or Smart Speaker |
| `churn_risk` | Target variable: 0 or 1 |

## What the Notebook Covers

1. Loading and inspecting the dataset
2. Creating datetime features from `signup_date`
3. Creating domain-specific features such as skip rate and curator status
4. Applying ordinal and one-hot encoding
5. Selecting features and splitting data into training and test sets
6. Preventing data leakage by fitting transformers on training data only
7. Scaling numeric features and training a logistic regression model
8. Combining preprocessing and modeling with a scikit-learn `Pipeline`

## Engineered Features

- `signup_month` — integer month extracted from the signup date
- `signup_day_name` — weekday name extracted from the signup date
- `tenure_days` — days since signup relative to 2024-01-01
- `songs_listened` — estimated songs listened to per day
- `skip_rate` — skipped songs divided by estimated songs listened
- `is_curator` — 1 when the user created at least five playlists
- `tier_code` — ordinal encoding of subscription tier
- One-hot encoded device type columns

## Technologies Used

- Python
- pandas
- NumPy
- Matplotlib
- Seaborn
- scikit-learn
- Jupyter Notebook / Google Colab

## Getting Started

### 1. Open the notebook

Open `Assignment_5_Feature_Engineering_and_Data_Preparation_.ipynb` in Jupyter Notebook or Google Colab.

### 2. Add the dataset

Place `soundwave_music_users.csv` (or the available `soundwave_music_users (1).csv` version) in the notebook's working directory.

### 3. Install dependencies

```bash
pip install numpy pandas matplotlib seaborn scikit-learn jupyter
```

### 4. Run the notebook

```bash
jupyter notebook Assignment_5_Feature_Engineering_and_Data_Preparation_.ipynb
```

Run the cells sequentially. The notebook specifically emphasizes fitting encoders and scalers only on training data to avoid data leakage.

## Key Concept: Data Leakage Prevention

A transformer such as `StandardScaler`, `OrdinalEncoder`, or `OneHotEncoder` must learn parameters only from the training set. Fit preprocessing objects on `X_train`, then transform both `X_train` and `X_test` using those learned parameters.

The notebook applies this practice in exercises involving train-test splitting, feature scaling, and scikit-learn pipelines.

## Notebook

- [Assignment 5 Jupyter Notebook](./Assignment_5_Feature_Engineering_and_Data_Preparation_.ipynb)

## Student Information

- **Student:** Ashik Mahmud
- **Batch:** MLB-2
- **Date:** 02-12-26

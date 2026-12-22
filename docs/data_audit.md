
# Data Audit Report

## 1. Dataset Overview

The raw orders dataset contains 4,080 rows and 21 columns.
The raw tickets dataset contains 900 rows and 4 columns.

## 2. Data Quality Findings

- Exact duplicate order rows: 80
- Missing restaurant ratings: 169
- Missing customer ages: 195
- Unique orders after cleaning: 4,000
- Missing values after cleaning: 0

## 3. Cleaning Operations

- Removed exact duplicate records while keeping the first occurrence.
- Converted order_date using DD-MM-YYYY format.
- Filled missing restaurant ratings using the median.
- Filled missing customer ages using the median.
- Flagged high-value orders using the IQR upper fence.
- Preserved flagged records rather than deleting them.

## 4. Feature Engineering

Created:
- order_month
- order_dayofweek
- is_weekend
- delay_min
- delay_ratio
- value_per_item
- distance_band
- membership_level_encoded

One-hot encoding was applied to city_tier, cuisine_category,
payment_mode and weather.

## 5. Encoding Decisions

Membership level is ordinal, so Basic, Silver and Gold
were encoded as 0, 1 and 2.

Alphabetical encoding would incorrectly imply an
alphabetical relationship instead of membership ranking.

## 6. Scaling and Data Leakage

Scaling will be performed during model training.
The scaler will be fitted only on training data and
then applied to validation and test data.

This prevents information from the test set from
influencing the training process.

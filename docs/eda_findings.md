# Exploratory Data Analysis Findings

## Five-number summaries

|     |   order_value_inr |   delivery_distance_km |   actual_delivery_min |   restaurant_rating |
|:----|------------------:|-----------------------:|----------------------:|--------------------:|
| min |                95 |                    0.4 |                    13 |                 2.5 |
| 25% |               245 |                    2.4 |                    39 |                 3.8 |
| 50% |               311 |                    3.7 |                    49 |                 4.1 |
| 75% |               429 |                    5.4 |                    59 |                 4.4 |
| max |              8874 |                   14   |                   290 |                 5   |

## Skewness

|                      |   Skewness |
|:---------------------|-----------:|
| order_value_inr      |  12.5939   |
| actual_delivery_min  |   2.59917  |
| delivery_distance_km |   1.06488  |
| restaurant_rating    |  -0.143823 |

## IQR outlier counts

- order_value_inr: 410
- delivery_distance_km: 105
- actual_delivery_min: 105
- restaurant_rating: 23

## Correlation with refund_requested

|                      |   Correlation |
|:---------------------|--------------:|
| actual_delivery_min  |    0.332252   |
| restaurant_rating    |   -0.11998    |
| order_hour           |    0.0783685  |
| items_count          |    0.0503297  |
| avg_order_value_inr  |    0.0366162  |
| orders_last_90d      |   -0.0364091  |
| customer_tenure_days |   -0.0175184  |
| delivery_distance_km |    0.0160576  |
| promised_eta_min     |    0.0143241  |
| customer_age         |   -0.00721043 |
| order_value_inr      |    0.0031691  |

## Refund rate by city_tier

| city_tier   |   Refund rate |
|:------------|--------------:|
| Metro       |      0.100534 |
| Tier-2      |      0.130967 |

## Refund rate by payment_mode

| payment_mode     |   Refund rate |
|:-----------------|--------------:|
| Card             |      0.107672 |
| Cash on Delivery |      0.121037 |
| UPI              |      0.100603 |
| Wallet           |      0.1133   |

## Refund rate by weather

| weather   |   Refund rate |
|:----------|--------------:|
| Clear     |     0.0972136 |
| Rain      |     0.146753  |
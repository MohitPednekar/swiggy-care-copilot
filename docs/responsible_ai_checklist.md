# Responsible AI Checklist

## 1. Fairness

- [x] Evaluated model performance across Metro and Tier-2 city groups.
- [x] Compared precision and recall across the evaluated groups.
- [ ] Conduct broader fairness evaluation using representative real-world data.

## 2. Transparency

- [x] Documented model algorithm and input features.
- [x] Documented model evaluation metrics.
- [x] Included prediction probability and decision threshold in API responses.
- [x] Documented model limitations.

## 3. Privacy

- [x] Used synthetic project data.
- [x] Avoided connecting to actual customer accounts.
- [ ] Add production-grade access controls and data retention policies before real deployment.

## 4. Human Oversight

- [x] Designed refund-risk predictions as decision-support information.
- [x] Documented that a model score must not independently determine refund rejection.
- [ ] Require authorized human review for real customer-impacting decisions.

## 5. Reliability

- [x] Used a fixed random seed for reproducibility.
- [x] Evaluated models using cross-validation.
- [x] Tested API input validation.
- [x] Created automated API tests.
- [ ] Validate using representative real-world data before deployment.

## 6. Limitations

- The training dataset is synthetic.
- Model predictions may contain false positives and false negatives.
- High prediction confidence does not guarantee correctness.
- Fairness evaluation is limited by the available synthetic sample.
- The project is a prototype and is not approved for production decisions.

## 7. Overall Assessment

The project demonstrates responsible AI practices through documentation, evaluation, transparency, validation and human-oversight recommendations.

Further validation is required before real-world deployment.
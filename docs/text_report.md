# Part C — Text Ticket Classification Report

## 1. Objective

The objective of Part C was to build a text-classification pipeline that automatically identifies the category of a customer support ticket.

Two approaches were implemented and compared:

1. TF-IDF with Logistic Regression.
2. Sentence embeddings using MiniLM with a PyTorch Multilayer Perceptron (MLP).

The selected model is used by the Swiggy Care Copilot to support automated ticket triage.

## 2. Dataset Overview

The ticket dataset contains 900 synthetic customer support tickets distributed across six categories.

| Category | Number of tickets |
|---|---:|
| late_delivery | 150 |
| wrong_or_missing_item | 150 |
| payment_failure | 150 |
| refund_status | 150 |
| food_quality | 150 |
| app_or_account | 150 |
| **Total** | **900** |

The dataset is balanced, with 150 examples in each category.

## 3. Text Preprocessing

The following preprocessing operations were implemented:

- Converted text to lowercase.
- Removed URLs, mentions and hashtags.
- Removed order references.
- Removed punctuation and digits.
- Tokenized text using NLTK.
- Removed English stopwords.
- Applied Porter stemming.

### Stemming and Lemmatization

Stemming removes word endings using simple rules, whereas lemmatization converts words into their dictionary base form.

Examples:

| Original word | Stemming | Lemmatization |
|---|---|---|
| studies | studi | study |
| running | run | run |
| better | better | good (with suitable POS information) |

Stemming was selected because it is lightweight and suitable for this classification pipeline.

## 4. Bag of Words and TF-IDF

Both Bag of Words and TF-IDF were explored for text representation.

The resulting vocabulary contained 193 unique terms.

- Total documents: 900
- Vocabulary size: 193
- Matrix dimensions: 900 × 193
- Matrix sparsity: 96.04%

TF-IDF gives higher importance to terms that are informative in a document and lower importance to terms that appear frequently across the document collection.

### Manual TF-IDF Implementation

A separate implementation was developed in `src/manual_tfidf.py` to verify the TF-IDF calculation.

The implementation uses:

- Term Frequency (TF): number of occurrences of a term in a document.
- Document Frequency (DF): number of documents containing the term.
- Smoothed Inverse Document Frequency (IDF):

\[
IDF(t)=\log\left(\frac{1+N}{1+DF(t)}\right)+1
\]

- Raw TF-IDF:

\[
TFIDF(t,d)=TF(t,d)\times IDF(t)
\]

- L2 normalization to normalize the document vector.

The manual implementation was compared against scikit-learn's `TfidfVectorizer`.

**Verification results:**

| Measurement | Result |
|---|---:|
| Training documents | 720 |
| Vocabulary size | 193 |
| Maximum absolute difference | 0.000000000000 |
| Numerical match | True |

Example calculation from the verification run:

| Parameter | Value |
|---|---:|
| Selected term | mani |
| Term Frequency | 1 |
| Document Frequency | 20 |
| Total documents | 720 |
| IDF | 4.536117 |
| Raw TF-IDF | 4.536117 |
| L2 norm | 9.070276 |
| Normalized TF-IDF | 0.500108 |
| Scikit-learn TF-IDF | 0.500108 |

The identical numerical result verifies that the manual calculation matches the scikit-learn implementation for the tested document.

## 5. Training and Testing Strategy

The dataset was divided using an 80:20 stratified split with `random_state=42`.

| Dataset | Samples |
|---|---:|
| Training | 720 |
| Testing | 180 |
| Total | 900 |

Stratification maintains the class distribution across the training and testing sets.

## 6. Model 1 — TF-IDF with Logistic Regression

The first model uses TF-IDF vectors as input to a Logistic Regression classifier.

The model was trained using the training portion of the dataset. The TF-IDF vectorizer was fitted on training data only to avoid information leakage from the test set.

### Results

| Metric | Result |
|---|---:|
| Accuracy | 93.89% |
| Macro-F1 | 0.9388 |
| Incorrect predictions | 11 |
| Correct predictions | 169 |

### Classification Report

| Category | Precision | Recall | F1-score | Support |
|---|---:|---:|---:|---:|
| app_or_account | 0.90 | 0.93 | 0.92 | 30 |
| food_quality | 1.00 | 0.90 | 0.95 | 30 |
| late_delivery | 0.94 | 0.97 | 0.95 | 30 |
| payment_failure | 0.94 | 1.00 | 0.97 | 30 |
| refund_status | 0.93 | 0.90 | 0.92 | 30 |
| wrong_or_missing_item | 0.93 | 0.93 | 0.93 | 30 |

### Confusion Matrix

Class order: app_or_account, food_quality, late_delivery, payment_failure, refund_status, wrong_or_missing_item.

Rows represent actual categories and columns represent predicted categories.

\[
\begin{bmatrix}
28&0&1&1&0&0\\
1&27&0&0&1&1\\
1&0&29&0&0&0\\
0&0&0&30&0&0\\
1&0&0&1&27&1\\
0&0&1&0&1&28
\end{bmatrix}
\]

The model performed well overall, although some tickets containing multiple complaints were assigned to a secondary category.

## 7. Model 2 — MiniLM Embeddings with PyTorch MLP

The second approach uses the `all-MiniLM-L6-v2` sentence-transformer model to convert ticket text into 384-dimensional sentence embeddings.

These embeddings are passed to a PyTorch Multilayer Perceptron.

### Architecture

| Layer | Configuration |
|---|---|
| Input | 384 neurons |
| Hidden layer 1 | 128 neurons |
| Activation | ReLU |
| Dropout | 0.3 |
| Hidden layer 2 | 64 neurons |
| Activation | ReLU |
| Dropout | 0.2 |
| Output | 6 neurons |

### Training Configuration

| Parameter | Value |
|---|---|
| Loss function | CrossEntropyLoss |
| Optimizer | Adam |
| Learning rate | 0.001 |
| Weight decay | 0.0001 |
| Epochs | 100 |
| Batch size | 32 |
| Embedding dimensions | 384 |

### Training Loss

Training loss was recorded after each epoch in `docs/mlp_training_loss.csv`.

The loss decreased substantially during training, from approximately 1.75 in the first epoch to 0.00438 in the final epoch.

The loss does not decrease perfectly at every individual epoch, which can occur with mini-batch training and dropout. The overall downward trend indicates that the model learned the training patterns.

### Test Results

| Metric | Result |
|---|---:|
| Accuracy | 98.33% |
| Macro-F1 | 0.9833 |
| Incorrect predictions | 3 |
| Correct predictions | 177 |

### Classification Report

| Category | Precision | Recall | F1-score | Support |
|---|---:|---:|---:|---:|
| app_or_account | 0.97 | 0.97 | 0.97 | 30 |
| food_quality | 1.00 | 0.97 | 0.98 | 30 |
| late_delivery | 1.00 | 0.97 | 0.98 | 30 |
| payment_failure | 0.97 | 1.00 | 0.98 | 30 |
| refund_status | 0.97 | 1.00 | 0.98 | 30 |
| wrong_or_missing_item | 1.00 | 1.00 | 1.00 | 30 |

### Confusion Matrix

Using the same class order as the TF-IDF model:

\[
\begin{bmatrix}
29&0&0&1&0&0\\
0&29&0&0&1&0\\
1&0&29&0&0&0\\
0&0&0&30&0&0\\
0&0&0&0&30&0\\
0&0&0&0&0&30
\end{bmatrix}
\]

## 8. Model Comparison

| Metric | TF-IDF + Logistic Regression | MiniLM + MLP |
|---|---:|---:|
| Accuracy | 93.89% | 98.33% |
| Macro-F1 | 0.9388 | 0.9833 |
| Correct predictions | 169 | 177 |
| Incorrect predictions | 11 | 3 |

The MiniLM + MLP model achieved a higher accuracy and macro-F1 score on the same test split.

It was therefore selected as the ticket-classification model for the prototype.

## 9. Error Analysis

The error analysis examined the 11 test examples misclassified by the TF-IDF model.

Many examples contained two separate complaints. The dataset assigns one primary category to each ticket, but the presence of a second complaint can introduce competing keywords.

Five examples demonstrate this issue:

| Ticket ID | Actual category | TF-IDF prediction | MLP prediction | Explanation |
|---|---|---|---|---|
| T0596 | refund_status | wrong_or_missing_item | refund_status | The ticket mentions a wrong item, but the primary complaint concerns a missing refund. |
| T0273 | wrong_or_missing_item | refund_status | wrong_or_missing_item | Refund-related words distracted TF-IDF from the missing food item. |
| T0547 | refund_status | payment_failure | refund_status | A declined transaction is mentioned alongside an unreceived refund. |
| T0514 | refund_status | app_or_account | refund_status | An application crash is included as a secondary complaint. |
| T0177 | wrong_or_missing_item | late_delivery | wrong_or_missing_item | Delivery delay language competes with the missing coffee complaint. |

The MLP correctly classified all five examples.

### Additional MLP Errors

The MLP also made three errors among the 180 test examples.

Examples from the error analysis include:

- **T0646:** The actual category is `food_quality`, but the MLP predicted `refund_status`. The ticket mentions cold and stale food as well as an unreceived refund.
- **T0091:** The actual category is `late_delivery`, but the MLP predicted `app_or_account`. The ticket also describes a broken promo-code field and blank screen.
- **T0756:** The actual category is `app_or_account`, but the MLP predicted `payment_failure`. The ticket combines an address-update problem with a failed wallet payment.

These examples show that sentence embeddings do not eliminate ambiguity in multi-complaint tickets.

A possible future improvement is multi-label classification, where a ticket can receive more than one category.

## 10. Prediction Function and Acceptance Test

The function `classify_ticket(text)` was implemented to return:

- Predicted ticket category.
- Prediction confidence.

### Acceptance Test

Input:

`my order has not arrived and it is late`

Output:

| Field | Result |
|---|---|
| Predicted category | late_delivery |
| Confidence | 1.0 |

The acceptance test completed successfully.

## 11. Limitations

- The dataset contains synthetic tickets rather than real customer conversations.
- The dataset is relatively small, with 900 examples.
- Strong test performance does not guarantee the same performance on real-world data.
- Tickets containing multiple complaints can be ambiguous.
- Confidence scores should not be interpreted as guarantees of correctness.
- Human review is recommended for uncertain or sensitive customer complaints.
- Further testing on a larger and more diverse dataset is required.

## 12. Conclusion

Part C successfully implemented and evaluated two ticket-classification approaches.

The TF-IDF with Logistic Regression model achieved 93.89% accuracy and 0.9388 macro-F1. The MiniLM embedding and PyTorch MLP model achieved 98.33% accuracy and 0.9833 macro-F1.

The MiniLM + MLP model produced fewer test errors and performed better on the five inspected mixed-intent examples.

It was selected for the Swiggy Care Copilot prototype to support automatic ticket categorization and routing.

The results are promising for this synthetic dataset, but real-world validation remains necessary before operational deployment.
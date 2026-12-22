# Part C — Ticket Classification Report

## 1. Dataset Overview

The ticket classification dataset contains 900 synthetic customer support tickets across six categories, with 150 tickets per category.

The six categories are:
- late_delivery
- wrong_or_missing_item
- payment_failure
- refund_status
- food_quality
- app_or_account

## 2. Text Preprocessing

Text preprocessing included:
- Lowercase conversion.
- URL, mention and hashtag removal.
- Order reference removal.
- Punctuation and digit removal.
- Tokenization using NLTK.
- English stopword removal.
- Porter stemming.

Five examples were inspected during preprocessing to verify the transformation.

### Stemming vs Lemmatization

Stemming removes word endings using simple rules, while lemmatization converts words to their dictionary base form.

Examples:
- Studies: stemmed `studi`, lemmatized `study`.
- Running: stemmed `run`, lemmatized `run`.
- Better: stemming may leave `better`, while lemmatization may return `good` with suitable POS information.

Stemming was selected because it is lightweight and suitable for this baseline text-processing pipeline.

## 3. Bag of Words and TF-IDF

Both vectorization methods produced a vocabulary of 193 terms.

- Matrix dimensions: 900 × 193
- Sparsity: 96.04%

TF-IDF assigns greater importance to words that are informative within a document and less importance to words common across many documents.

## 4. TF-IDF Logistic Regression

The dataset was divided into 80% training and 20% testing using stratification and random_state=42.

Test results:
- Accuracy: 93.89%
- Macro-F1: 0.9388
- Training samples: 720
- Testing samples: 180

The model achieved strong results across all six categories.

## 5. MiniLM Embeddings and PyTorch MLP

The all-MiniLM-L6-v2 sentence transformer generated 384-dimensional embeddings.

A multilayer perceptron was trained with:
- Input layer: 384 neurons
- Hidden layers: 128 and 64 neurons
- ReLU activation
- Dropout: 0.3 and 0.2
- Output layer: six classes
- Loss: CrossEntropyLoss
- Optimizer: Adam
- Learning rate: 0.001
- Weight decay: 0.0001
- Epochs: 100
- Batch size: 32

Test results:
- Accuracy: 98.33%
- Macro-F1: 0.9833
- Incorrect predictions: 3 out of 180

## 6. Model Comparison

| Model | Accuracy | Macro-F1 | Errors |
|---|---:|---:|---:|
| TF-IDF + Logistic Regression | 93.89% | 0.9388 | 11 |
| MiniLM + MLP | 98.33% | 0.9833 | 3 |

The MiniLM + MLP model achieved the higher test macro-F1 and was selected as the ticket-routing model.

## 7. Error Analysis

Five TF-IDF misclassifications were inspected.

Most involved tickets containing multiple complaints, such as refunds combined with missing items, payment issues or application problems.

The TF-IDF model sometimes focused on secondary complaint terms. The MLP correctly classified all five inspected examples.

This suggests that contextual sentence embeddings can help with mixed-intent tickets. However, further testing on real customer tickets is necessary.

## 8. Prediction Function

The function `classify_ticket(text)` returns:
- Predicted ticket category.
- Model confidence.

The required acceptance test was successful:

Input: `my order has not arrived and it is late`

Output category: `late_delivery`

Confidence: 1.0

## 9. Limitations

- The dataset is synthetic and relatively small.
- High test scores do not guarantee real-world generalization.
- Mixed-intent tickets may require multi-label classification or additional routing rules.
- Model confidence is not a guarantee of correctness.
- Human review is recommended for uncertain or sensitive customer complaints.

## 10. Conclusion

Both models exceeded the target macro-F1 of 0.85. The MiniLM + MLP model achieved 0.9833 macro-F1 and was selected for ticket classification and routing in the Swiggy Care Copilot prototype.
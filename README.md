# Swiggy Care Copilot
### AI-Powered Customer Support, Refund Risk Prediction and Policy Assistance

## 1. Overview

Swiggy Care Copilot is an AI-powered customer support system designed to improve food-delivery customer service through machine learning, natural language processing, Retrieval-Augmented Generation (RAG), and an intelligent tool-using agent.

The system combines refund-risk prediction, customer segmentation, automated ticket classification, policy-based question answering, and conversational memory.

### Key Features

- **Refund Risk Prediction:** Predicts the probability of a customer requesting a refund using Logistic Regression, Random Forest, and XGBoost.
- **Customer Segmentation:** Groups customers into meaningful segments using K-Means clustering.
- **Ticket Classification:** Automatically classifies customer support tickets into six categories using TF-IDF and MiniLM-based neural classification.
- **Policy-Based RAG:** Retrieves relevant Swiggy policies using semantic and keyword similarity.
- **AI Customer Support Agent:** Uses tools to retrieve order details, calculate delivery compensation, predict refund risk, and search policies.
- **Conversational Memory:** Maintains recent conversation history, extracts important facts, and recalls relevant previous messages.
- **REST API:** Exposes the system through FastAPI endpoints.
- **Monitoring and Responsible AI:** Includes model documentation, monitoring strategy, fairness analysis, and human oversight recommendations.

## 2. Project Architecture

The project follows a modular architecture:

1. Data generation, auditing and preprocessing.
2. Exploratory data analysis and feature engineering.
3. Customer segmentation and refund-risk modelling.
4. Customer ticket preprocessing and classification.
5. Policy chunking, embeddings and hybrid retrieval.
6. Intelligent agent with tools and conversational memory.
7. FastAPI deployment and performance benchmarking.

## 3. Setup

### Prerequisites

- Python 3.15.2 (tested environment)
- Git
- Visual Studio Code (recommended)

### Installation

Clone the repository:

```bash
git clone https://github.com/MohitPednekar/swiggy-care-copilot.git
cd swiggy-care-copilot
```

Create and activate a virtual environment on Windows PowerShell:

```powershell
python -m venv venv
.\venv\Scripts\Activate.ps1
```

Install dependencies:

```powershell
python -m pip install --upgrade pip
pip install -r requirements.txt
```

## 4. How to Reproduce

Run the following scripts from the project root directory.

### Part A — Data Audit, Cleaning and EDA

```powershell
python src/generate_data.py
python src/data.py
python src/features.py
python src/eda.py
```

### Part B — Customer Segmentation and Refund Prediction

```powershell
python src/segments.py
python src/train_refund_model.py
python src/tune_refund_model.py
python src/model_analysis.py
python src/predict.py
python src/verify_predictions.py
```

### Part C — Ticket Classification

```powershell
python src/ticket_preprocessing.py
python src/ticket_vectorization.py
python src/train_ticket_model.py
python src/train_ticket_mlp.py
python src/evaluate_ticket_models.py
python src/ticket_classifier.py
```

### Part D — Policy Retrieval and RAG

```powershell
python src/policy_chunking.py
python src/policy_embeddings.py
python src/policy_similarity.py
python src/policy_retrieval.py
python src/evaluate_rag.py
```

### Part E — Intelligent Agent and Memory

```powershell
python -m src.test_agent_tools
python -m src.test_full_conversation
```

### Part F — API, Testing and Benchmarking

Start the API:

```powershell
python app.py
```

Open the interactive API documentation:

http://127.0.0.1:8000/docs

Run automated API tests in another terminal with the virtual environment activated:

```powershell
python -m unittest tests.test_api -v
```

Run the performance benchmark:

```powershell
python src/benchmark.py
```

**Note:** The scripts above reproduce the development pipeline. Some scripts regenerate intermediate files or model artifacts. The project also contains saved artifacts and evaluation documentation.

## 5. Repository Layout

```text
swiggy-care-copilot/
│
├── app.py
├── requirements.txt
├── README.md
│
├── data/
│   ├── raw/
│   └── processed/
│
├── models/
│
├── prompts/
│
├── src/
│   ├── generate_data.py
│   ├── data.py
│   ├── features.py
│   ├── eda.py
│   ├── segments.py
│   ├── train_refund_model.py
│   ├── tune_refund_model.py
│   ├── model_analysis.py
│   ├── predict.py
│   ├── ticket_preprocessing.py
│   ├── ticket_vectorization.py
│   ├── train_ticket_model.py
│   ├── train_ticket_mlp.py
│   ├── ticket_classifier.py
│   ├── policy_chunking.py
│   ├── policy_embeddings.py
│   ├── policy_retrieval.py
│   ├── rag.py
│   ├── agent.py
│   ├── agent_tools.py
│   ├── memory.py
│   └── benchmark.py
│
├── tests/
│   └── test_api.py
│
└── docs/
    ├── data_audit.md
    ├── eda_findings.md
    ├── segmentation_findings.md
    ├── model_registry.md
    ├── ticket_classification_report.md
    ├── agent_design.md
    ├── memory_design.md
    ├── agent_tool_validation.md
    ├── api_log.md
    ├── model_card.md
    ├── performance_benchmark.md
    ├── monitoring.md
    └── responsible_ai_checklist.md
```

## 6. Versions Used

Tested development environment:

| Component | Version |
|---|---|
| Python | 3.15.2 |
| NumPy | 2.5.5 |
| Pandas | 3.1.2 |
| Scikit-learn | 1.10.0 |
| XGBoost | 3.5.0 |
| PyTorch | 2.16.0+cpu |
| Sentence Transformers | 6.3.0 |
| FastAPI | 0.168.4 |
| Uvicorn | 0.58.0 |
| HTTPX | 0.29.0 |
| Pydantic | 2.14.4 |

## 7. Results Summary

### Refund Risk Prediction

The Logistic Regression model was selected as the champion model based on five-fold cross-validation ROC-AUC.

| Metric | Result |
|---|---:|
| Cross-validation ROC-AUC | 0.7729 |
| Test Accuracy | 0.7438 |
| Precision | 0.2479 |
| Recall | 0.6941 |
| F1-score | 0.3653 |
| Test ROC-AUC | 0.7994 |

### Customer Segmentation

K-Means clustering selected three customer segments using silhouette-score comparison.

- Segment 0: Occasional/new customers.
- Segment 1: Frequent customers.
- Segment 2: High-value customers.

Best silhouette score: **0.7000**.

### Ticket Classification

| Model | Accuracy | Macro F1 |
|---|---:|---:|
| TF-IDF + Logistic Regression | 0.9389 | 0.9388 |
| MiniLM Embeddings + MLP | 0.9833 | 0.9833 |

The MiniLM-based MLP performed better on the evaluated test split.

### Policy Retrieval and RAG

- Policy sections indexed: 12
- Hit@1: 83.33%
- Hit@3: 100%
- In-scope evaluation: 12/12 passed
- Out-of-scope refusal evaluation: 3/3 passed

These results represent a small evaluation set and should not be interpreted as guaranteed real-world performance.

### API and Performance

- API endpoints: `/health`, `/predict-risk`, `/triage`, `/ask`
- Automated API tests: 7/7 passed.
- Average individual prediction time: 0.003949 seconds.
- Batch records processed: 4,000.
- Total batch prediction time: 0.041361 seconds.

Benchmark timings are local measurements and exclude network overhead.

## 8. Model Card

The refund-risk model uses Logistic Regression trained on engineered order and customer features.

**Intended use:**
- Support refund-risk assessment.
- Help prioritize customer-support review.
- Provide decision-support information.

**Limitations:**
- The dataset is synthetic.
- The model may not generalize to real operational data.
- Precision is relatively low, so predictions should not independently determine refund decisions.
- Model outputs are probabilities, not proof of customer intent.

See `docs/model_card.md` for the detailed model card.

## 9. Monitoring and Retraining

The project documents a monitoring strategy covering:

- Prediction distribution and class balance.
- Data quality and missing values.
- Feature drift and population stability.
- Model performance and classification metrics.
- Fairness across city tiers.
- Retraining and rollback considerations.

See `docs/monitoring.md`.

Monitoring recommendations are documented; continuous production monitoring is not currently implemented.

## 10. Versioning

The project uses Git for source-code version control.

- Main development branch: `main`
- Model artifacts are versioned separately.
- The refund-risk model registry is documented in `docs/model_registry.md`.
- Meaningful changes are recorded through descriptive Git commits.

## 11. Responsible AI Checklist

The project considers:

- Fairness and subgroup performance.
- Transparency and explainability.
- Data privacy and minimization.
- Human oversight for refund decisions.
- Model limitations and uncertainty.
- Reliability and monitoring.

The system is intended as a customer-support decision-support prototype, not a fully autonomous refund approval or rejection system.

See `docs/responsible_ai_checklist.md` for the complete checklist.

## 12. Disclaimer

This is an educational prototype developed for the Masai AIML capstone project. It uses synthetic data and a deterministic mock response generator rather than a live Swiggy production system or paid external LLM API.

## 13. Final Validation Report

See [Final Project Validation](docs/final_validation.md) for API tests, agent tool validation, conversational memory checks, RAG evaluation, dependency validation, and known limitations.
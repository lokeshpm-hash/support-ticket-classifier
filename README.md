# Support Ticket Classification API

## 1. Project Overview

This project classifies customer support tickets into categories and priority levels using Machine Learning.

The project uses TF-IDF and Logistic Regression models to predict:
- Ticket Category
- Ticket Priority

A FastAPI application provides predictions through REST API endpoints.

## 2. Technologies Used

- Python
- Pandas
- Scikit-learn
- TF-IDF Vectorizer
- Logistic Regression
- FastAPI
- Pydantic
- Uvicorn
- Pytest
- Joblib

## 3. Project Structure

```text
deep_learning/
│
├── app.py
├── test_api.py
├── ticket_baseline_models.joblib
├── requirements.txt
└── README.md
```

## 4. Installation

Activate your Python environment and install dependencies:

```powershell
pip install -r requirements.txt
```

Ensure the trained model file is available at:

```text
C:\python\deep_learning\ticket_baseline_models.joblib
```

## 5. Run the API

Open PowerShell and execute:

```powershell
cd C:\python\deep_learning

python -m uvicorn app:app --reload
```

The API runs at:

http://127.0.0.1:8000

Interactive API documentation:

http://127.0.0.1:8000/docs

## 6. API Endpoints

### GET /health

Checks whether the API is running.

Example response:

```json
{
  "status": "healthy"
}
```

### POST /predict

Accepts ticket text and predicts its category and priority.

Example request:

```json
{
  "text": "I was charged twice for my subscription"
}
```

Example response (illustrative):

```json
{
  "category": "Billing",
  "priority": "Low",
  "confidence": 0.4446
}
```

The actual prediction depends on the trained models.

## 7. Run Automated Tests

Execute:

```powershell
python -m pytest test_api.py -v
```

The tests cover:
- Health endpoint
- Valid ticket prediction
- Empty text validation
- Whitespace-only text validation
- Missing text validation

## 8. Model Loading

The trained category and priority models are loaded once when the FastAPI application starts.

This avoids loading the models again for every prediction request.

## 9. Validation

The API uses Pydantic to validate incoming ticket text.

Empty or whitespace-only ticket text returns HTTP 422 validation errors.

## 10. Project Outcome

The project demonstrates how machine learning models can be deployed through a REST API using FastAPI, with input validation and automated testing.
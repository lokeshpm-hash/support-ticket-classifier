
from contextlib import asynccontextmanager
from pathlib import Path

import joblib
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field, field_validator


# -----------------------------------------
# 1. Model file location
# -----------------------------------------

MODEL_PATH = (
    Path(r"C:\python\deep_learning")
    / "ticket_baseline_models.joblib"
)


# -----------------------------------------
# 2. Load models once at application startup
# -----------------------------------------

@asynccontextmanager
async def lifespan(app: FastAPI):

    if not MODEL_PATH.exists():
        raise FileNotFoundError(
            f"Model file not found: {MODEL_PATH}"
        )

    models = joblib.load(MODEL_PATH)

    app.state.category_model = models["category"]
    app.state.priority_model = models["priority"]

    print("Ticket classification models loaded!")

    yield

    print("API application shutting down.")


app = FastAPI(
    title="Support Ticket Classification API",
    description="Predict support ticket category and priority.",
    version="1.0.0",
    lifespan=lifespan
)


# -----------------------------------------
# 3. Pydantic input validation
# -----------------------------------------

class TicketInput(BaseModel):

    text: str = Field(
        min_length=1,
        description="Support ticket text"
    )

    @field_validator("text")
    @classmethod
    def validate_text(cls, value):

        value = value.strip()

        if not value:
            raise ValueError("Ticket text cannot be empty.")

        return value


# -----------------------------------------
# 4. Response format
# -----------------------------------------

class TicketPrediction(BaseModel):

    category: str
    priority: str
    confidence: float


# -----------------------------------------
# 5. Health endpoint
# -----------------------------------------

@app.get("/health")
def health_check():

    return {
        "status": "healthy"
    }


# -----------------------------------------
# 6. Prediction endpoint
# -----------------------------------------

@app.post(
    "/predict",
    response_model=TicketPrediction
)
def predict_ticket(
    ticket: TicketInput
):

    try:

        category_model = app.state.category_model
        priority_model = app.state.priority_model

        text = [ticket.text]

        # Predict category
        category_prediction = category_model.predict(text)[0]

        # Predict priority
        priority_prediction = priority_model.predict(text)[0]

        # Get prediction probabilities
        category_probabilities = (
            category_model.predict_proba(text)[0]
        )

        priority_probabilities = (
            priority_model.predict_proba(text)[0]
        )

        category_confidence = float(
            max(category_probabilities)
        )

        priority_confidence = float(
            max(priority_probabilities)
        )

        # Average confidence of both predictions
        confidence = (
            category_confidence + priority_confidence
        ) / 2

        return {
            "category": str(category_prediction),
            "priority": str(priority_prediction),
            "confidence": round(confidence, 4)
        }

    except Exception as error:

        raise HTTPException(
            status_code=500,
            detail=f"Prediction failed: {str(error)}"
        )

"""Pydantic request and response schemas for the DiaPredict API."""
from __future__ import annotations

from typing import Literal
from pydantic import BaseModel, Field


class PatientInput(BaseModel):
    Pregnancies: int | float = Field(..., description="Number of times pregnant")
    Glucose: float | None = Field(None, description="Plasma glucose (mg/dL); null/0 = not measured")
    BloodPressure: float | None = Field(None, description="Diastolic blood pressure (mm Hg); null/0 = not measured")
    SkinThickness: float | None = Field(None, description="Triceps skin-fold thickness (mm); null/0 = not measured")
    Insulin: float | None = Field(None, description="2-hour serum insulin (mu U/ml); null/0 = not measured")
    BMI: float | None = Field(None, description="Body mass index (kg/m^2); null/0 = not measured")
    DiabetesPedigreeFunction: float = Field(..., description="Diabetes pedigree function score")
    Age: int | float = Field(..., description="Age in years")


class PredictRequest(BaseModel):
    patient: PatientInput
    model_name: str = Field("Random Forest", description="Model to use for primary prediction")
    threshold: float = Field(0.5, gt=0.0, lt=1.0, description="Classification threshold")


class LocalExplainRequest(BaseModel):
    patient: dict[str, float | int | None]
    model_name: str = Field("Random Forest")
    threshold: float = Field(0.5, gt=0.0, lt=1.0)
    what_if_feature: str | None = Field(None)
    n_points: int = Field(35, ge=10, le=80)

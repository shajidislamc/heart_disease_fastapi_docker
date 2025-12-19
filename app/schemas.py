"""
Pydantic schemas for Heart Disease Prediction API
"""

from pydantic import BaseModel, Field
from typing import List


class HeartDiseaseInput(BaseModel):
    """Input schema for heart disease prediction"""
    
    age: int = Field(..., ge=0, le=120, description="Age in years")
    sex: int = Field(..., ge=0, le=1, description="Sex (1 = male, 0 = female)")
    cp: int = Field(..., ge=0, le=3, description="Chest pain type (0-3)")
    trestbps: int = Field(..., ge=0, description="Resting blood pressure (mm Hg)")
    chol: int = Field(..., ge=0, description="Serum cholesterol (mg/dl)")
    fbs: int = Field(..., ge=0, le=1, description="Fasting blood sugar > 120 mg/dl (1 = true, 0 = false)")
    restecg: int = Field(..., ge=0, le=2, description="Resting ECG results (0-2)")
    thalach: int = Field(..., ge=0, description="Maximum heart rate achieved")
    exang: int = Field(..., ge=0, le=1, description="Exercise induced angina (1 = yes, 0 = no)")
    oldpeak: float = Field(..., ge=0, description="ST depression induced by exercise relative to rest")
    slope: int = Field(..., ge=0, le=2, description="Slope of peak exercise ST segment (0-2)")
    ca: int = Field(..., ge=0, le=4, description="Number of major vessels colored by fluoroscopy (0-4)")
    thal: int = Field(..., ge=0, le=3, description="Thalassemia (0 = normal, 1 = fixed defect, 2 = reversible defect, 3 = unknown)")

    model_config = {
        "json_schema_extra": {
            "examples": [
                {
                    "age": 52,
                    "sex": 1,
                    "cp": 0,
                    "trestbps": 125,
                    "chol": 212,
                    "fbs": 0,
                    "restecg": 1,
                    "thalach": 168,
                    "exang": 0,
                    "oldpeak": 1.0,
                    "slope": 2,
                    "ca": 2,
                    "thal": 3
                }
            ]
        }
    }


class PredictionResponse(BaseModel):
    """Response schema for heart disease prediction"""
    
    heart_disease: bool = Field(..., description="True if heart disease is predicted, False otherwise")
    probability: float = Field(..., ge=0, le=1, description="Probability of heart disease")
    message: str = Field(..., description="Human-readable prediction message")


class HealthResponse(BaseModel):
    """Response schema for health check endpoint"""
    
    status: str = Field(..., description="Service health status")
    model_loaded: bool = Field(..., description="Whether the ML model is loaded")


class ModelInfoResponse(BaseModel):
    """Response schema for model info endpoint"""
    
    model_type: str = Field(..., description="Type of ML model")
    feature_list: List[str] = Field(..., description="List of input features")
    feature_count: int = Field(..., description="Number of input features")
    description: str = Field(..., description="Model description")
    
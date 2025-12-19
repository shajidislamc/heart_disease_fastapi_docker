"""
Heart Disease Prediction API
FastAPI application for predicting heart disease using a Random Forest model
"""

from fastapi import FastAPI, HTTPException
import joblib
import numpy as np
import os
from contextlib import asynccontextmanager
import uvicorn
from .schemas import HeartDiseaseInput, PredictionResponse, HealthResponse, ModelInfoResponse


# Global variables for model and feature names
model = None
feature_names = None


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Load the ML model on startup"""
    global model, feature_names
    
    # Determine the model path
    model_path = os.path.join(os.path.dirname(__file__), '..', 'model', 'heart_model.joblib')
    features_path = os.path.join(os.path.dirname(__file__), '..', 'model', 'feature_names.joblib')
    
    try:
        model = joblib.load(model_path)
        feature_names = joblib.load(features_path)
        print(f"Model loaded successfully from {model_path}")
        print(f"Features: {feature_names}")
    except Exception as e:
        print(f"Warning: Could not load model: {e}")
        model = None
        feature_names = None
    
    yield
    
    # Cleanup on shutdown
    print("Shutting down...")


# Create FastAPI app
app = FastAPI(
    title="Heart Disease Prediction API",
    description="API for predicting heart disease using a Random Forest classifier trained on the UCI Heart Disease dataset",
    version="1.0.0",
    lifespan=lifespan
)


@app.get("/health", response_model=HealthResponse, tags=["Health"])
async def health_check():
    """
    Health check endpoint.
    Returns the health status of the service and whether the model is loaded.
    """
    return HealthResponse(
        status="healthy",
        model_loaded=model is not None
    )


@app.get("/info", response_model=ModelInfoResponse, tags=["Info"])
async def model_info():
    """
    Get information about the ML model.
    Returns model type, feature list, and description.
    """
    if model is None:
        raise HTTPException(status_code=503, detail="Model not loaded")
    
    return ModelInfoResponse(
        model_type="RandomForestClassifier",
        feature_list=feature_names,
        feature_count=len(feature_names),
        description="Random Forest classifier trained on the UCI Heart Disease dataset to predict the presence of heart disease"
    )


@app.post("/predict", response_model=PredictionResponse, tags=["Prediction"])
async def predict(input_data: HeartDiseaseInput):
    """
    Predict heart disease based on input features.
    
    Returns whether heart disease is predicted (true/false) along with the probability.
    """
    if model is None:
        raise HTTPException(status_code=503, detail="Model not loaded. Please ensure the model is trained and available.")
    
    try:
        # Convert input to numpy array in the correct feature order
        features = np.array([[
            input_data.age,
            input_data.sex,
            input_data.cp,
            input_data.trestbps,
            input_data.chol,
            input_data.fbs,
            input_data.restecg,
            input_data.thalach,
            input_data.exang,
            input_data.oldpeak,
            input_data.slope,
            input_data.ca,
            input_data.thal
        ]])
        
        # Make prediction
        prediction = model.predict(features)[0]
        probability = model.predict_proba(features)[0][1]  # Probability of class 1 (disease)
        
        # Create response
        has_disease = bool(prediction == 1)
        
        if has_disease:
            message = f"Heart disease predicted with {probability:.1%} probability. Please consult a healthcare professional."
        else:
            message = f"No heart disease predicted. Probability of disease: {probability:.1%}"
        
        return PredictionResponse(
            heart_disease=has_disease,
            probability=round(probability, 4),
            message=message
        )
        
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Prediction error: {str(e)}")


@app.get("/", tags=["Root"])
async def root():
    """Root endpoint with API information"""
    return {
        "message": "Welcome to the Heart Disease Prediction API",
        "docs": "/docs",
        "health": "/health",
        "info": "/info",
        "predict": "/predict (POST)"
    }


if __name__ == "__main__":
    uvicorn.run(app, host="0.0.0.0", port=8000)

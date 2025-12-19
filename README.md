# Heart Disease Prediction API

A FastAPI-based REST API for predicting heart disease using a Random Forest classifier trained on the UCI Heart Disease dataset.

## 🚀 Features

- **Machine Learning Model**: Random Forest classifier with ~98.5% accuracy
- **REST API**: FastAPI with automatic OpenAPI documentation
- **Docker Support**: Fully containerized with Docker Compose
- **Health Monitoring**: Built-in health check endpoint

## 📁 Project Structure

```
├── app/
│   ├── main.py          # FastAPI application
│   └── schemas.py       # Pydantic models
├── model/
│   ├── train_model.py   # Model training script
│   ├── heart_model.joblib      # Trained model
│   └── feature_names.joblib    # Feature names
├── heart.csv            # Training dataset
├── Dockerfile           # Docker configuration
├── docker-compose.yml   # Docker Compose configuration
├── requirements.txt     # Python dependencies
└── README.md
```

## 🛠️ Installation

### Option 1: Docker (Recommended)

1. **Build the application:**
   ```bash
   docker-compose build
   ```

2. **Run the application:**
   ```bash
   docker-compose up
   ```

3. **Access the API:**
   - Swagger UI: http://localhost:8000/docs
   - ReDoc: http://localhost:8000/redoc

### Option 2: Local Development

1. **Create virtual environment:**
   ```bash
   python -m venv env
   source env/bin/activate  # Linux/Mac
   env\Scripts\activate     # Windows
   ```

2. **Install dependencies:**
   ```bash
   pip install -r requirements.txt
   ```

3. **Train the model:**
   ```bash
   python model/train_model.py
   ```

4. **Run the API:**
   ```bash
   uvicorn app.main:app --reload
   ```

## 📡 API Endpoints

| Method | Endpoint   | Description                          |
|--------|------------|--------------------------------------|
| GET    | `/`        | Welcome message and API info         |
| GET    | `/health`  | Health check status                  |
| GET    | `/info`    | Model information and feature list   |
| POST   | `/predict` | Predict heart disease                |

## 📝 Example Request

### POST /predict

```json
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
```

### Response

```json
{
  "heart_disease": false,
  "probability": 0.12,
  "message": "No heart disease predicted. Probability of disease: 12.0%"
}
```

## 📊 Input Features

| Feature   | Description                                              | Range    |
|-----------|----------------------------------------------------------|----------|
| age       | Age in years                                             | 0-120    |
| sex       | Sex (1 = male, 0 = female)                               | 0-1      |
| cp        | Chest pain type                                          | 0-3      |
| trestbps  | Resting blood pressure (mm Hg)                           | 0+       |
| chol      | Serum cholesterol (mg/dl)                                | 0+       |
| fbs       | Fasting blood sugar > 120 mg/dl                          | 0-1      |
| restecg   | Resting ECG results                                      | 0-2      |
| thalach   | Maximum heart rate achieved                              | 0+       |
| exang     | Exercise induced angina                                  | 0-1      |
| oldpeak   | ST depression induced by exercise                        | 0+       |
| slope     | Slope of peak exercise ST segment                        | 0-2      |
| ca        | Number of major vessels colored by fluoroscopy           | 0-4      |
| thal      | Thalassemia                                              | 0-3      |

## 🧪 Testing

```bash
# Health check
curl http://localhost:8000/health

# Model info
curl http://localhost:8000/info

# Prediction
curl -X POST http://localhost:8000/predict \
  -H "Content-Type: application/json" \
  -d '{"age":52,"sex":1,"cp":0,"trestbps":125,"chol":212,"fbs":0,"restecg":1,"thalach":168,"exang":0,"oldpeak":1.0,"slope":2,"ca":2,"thal":3}'
```

## 📜 License

This project is provided as-is for educational purposes. Replace with a proper license if used in production.
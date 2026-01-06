import torch
import torch.nn as nn
from fastapi import FastAPI
from fastapi.responses import JSONResponse, HTMLResponse
from pydantic import BaseModel
import numpy as np

class MyModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.linear = nn.Linear(30, 1)

    def forward(self, x):
        return self.linear(x)

class CancerData(BaseModel):
    features: list[float] 

checkpoint = torch.load('breast_cancer_pipeline.pth', map_location='cpu', weights_only=False)
model = MyModel()
model.load_state_dict(checkpoint['model'])
model.eval()
scaler = checkpoint['scaler']

class Predictor:
    def __init__(self, model, scaler):
        self.model = model
        self.scaler = scaler

    def predict(self, x):
        x_scaled = self.scaler.transform(x)
        x_tensor = torch.tensor(x_scaled, dtype=torch.float32)
        with torch.no_grad():
            prob = torch.sigmoid(self.model(x_tensor))
            return (prob >= 0.5).int().item()

predictor = Predictor(model, scaler)

app = FastAPI(title="Breast Cancer Diagnostic API")

@app.get("/", response_class=HTMLResponse)
def home():
    try:
        with open('index.html', 'r') as f:
            return f.read()
    except FileNotFoundError:
        return "<h1>API is running</h1><p>Please provide an index.html file or use /docs</p>"

@app.post('/predict')
def predict_diagnosis(d: CancerData):
    input_data = [d.features]
    
    if len(d.features) != 30:
        return JSONResponse(
            status_code=400, 
            content={"error": f"Expected 30 features, got {len(d.features)}"}
        )

    result = predictor.predict(input_data)
    label = "Malignant" if result == 1 else "Benign"
    
    return JSONResponse(status_code=200, content={
        'prediction': result,
        'label': label
    })
import torch
import torch.nn as nn
from fastapi import FastAPI
from fastapi.responses import JSONResponse, HTMLResponse
from pydantic import BaseModel
from sklearn.preprocessing import StandardScaler
from fastapi.middleware.cors import CORSMiddleware 




class MyModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.linear = nn.Linear(30, 1)
    def forward(self, x):
        return self.linear(x)

# Load resources
checkpoint = torch.load('breast_cancer_pipeline.pth', map_location='cpu', weights_only=False)
model = MyModel()
model.load_state_dict(checkpoint['model'])
model.eval()
scaler = checkpoint['scaler']

app = FastAPI()
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)





@app.get("/", response_class=HTMLResponse)
def home():
    with open('index.html', 'r') as f:
        return f.read()

@app.post('/predict')
async def predict(data: dict):
    # Extract values in correct order
    features = [
        "radius_mean", "texture_mean", "perimeter_mean", "area_mean", "smoothness_mean",
        "compactness_mean", "concavity_mean", "concave points_mean", "symmetry_mean", "fractal_dimension_mean",
        "radius_se", "texture_se", "perimeter_se", "area_se", "smoothness_se",
        "compactness_se", "concavity_se", "concave points_se", "symmetry_se", "fractal_dimension_se",
        "radius_worst", "texture_worst", "perimeter_worst", "area_worst", "smoothness_worst",
        "compactness_worst", "concavity_worst", "concave points_worst", "symmetry_worst", "fractal_dimension_worst"
    ]
    
    input_list = [float(data[f]) for f in features]
    scaled_data = scaler.transform([input_list])
    input_tensor = torch.tensor(scaled_data, dtype=torch.float32)

    with torch.no_grad():
        logits = model(input_tensor)
        prob = torch.sigmoid(logits).item()
        prediction = 1 if prob >= 0.5 else 0

    return {
        "prediction": prediction,
        "label": "Malignant" if prediction == 1 else "Benign",
        "probability": f"{prob*100:.2f}%"
    }
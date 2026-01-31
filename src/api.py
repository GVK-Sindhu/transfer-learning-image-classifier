from fastapi import FastAPI, UploadFile, File, HTTPException
from fastapi.responses import JSONResponse
import torch
import torch.nn as nn
from torchvision import models, transforms
from PIL import Image
import io
import os
import json
try:
    from src.config import MODEL_PATH, API_PORT
except ImportError:
    from config import MODEL_PATH, API_PORT

app = FastAPI()

# Global variables
model = None
class_names = []
device = None

def load_model_and_classes():
    global model, class_names, device
    
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    print(f"Loading model on {device}...")
    
    # 1. Load Class Names
    model_dir = os.path.dirname(MODEL_PATH)
    class_names_path = os.path.join(model_dir, "class_names.json")
    
    if os.path.exists(class_names_path):
        with open(class_names_path, 'r') as f:
            class_names = json.load(f)
        print(f"Loaded {len(class_names)} classes from {class_names_path}")
    else:
        # Fallback: check data dir if mounted
        data_train = os.path.join("data", "train")
        if os.path.exists(data_train):
            class_names = sorted(os.listdir(data_train))
            print(f"Loaded {len(class_names)} classes from {data_train}")
        else:
            print("Warning: Could not determine class names. Predictions will suffer.")
            class_names = [f"Class_{i}" for i in range(1000)] # Placeholder

    num_classes = len(class_names) if class_names else 1000
    
    # 2. Load Model Architecture
    # Must match training script (MobileNetV2)
    model = models.mobilenet_v2(pretrained=False)
    num_ftrs = model.classifier[1].in_features
    model.classifier[1] = nn.Linear(num_ftrs, num_classes)
    
    # 3. Load Weights
    if os.path.exists(MODEL_PATH):
        try:
            model.load_state_dict(torch.load(MODEL_PATH, map_location=device))
            print(f"Model weights loaded from {MODEL_PATH}")
        except Exception as e:
            print(f"Error loading model weights: {e}")
    else:
        print(f"Model artifact not found at {MODEL_PATH}. Starting with random weights (Expect poor predictions).")
    
    model = model.to(device)
    model.eval()

@app.on_event("startup")
async def startup_event():
    load_model_and_classes()
    
@app.get("/health")
async def health():
    if model is None:
        return JSONResponse(status_code=503, content={"status": "initializing"})
    return {"status": "ok"}

@app.post("/predict")
async def predict(file: UploadFile = File(...)):
    # Check if a file was actually sent (UploadFile always has a filename, check size or content)
    if not file.filename:
        return JSONResponse(status_code=400, content={"error": "No file uploaded"})
        
    # Check mime type (basic check)
    if not file.content_type.startswith("image/"):
        return JSONResponse(status_code=400, content={"error": "File is not a valid image"})
    
    try:
        contents = await file.read()
        try:
            image = Image.open(io.BytesIO(contents)).convert("RGB")
        except Exception:
            return JSONResponse(status_code=400, content={"error": "Invalid image file"})
            
        # Transform
        transform = transforms.Compose([
            transforms.Resize(256),
            transforms.CenterCrop(224),
            transforms.ToTensor(),
            transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
        ])
        
        img_t = transform(image)
        batch_t = torch.unsqueeze(img_t, 0)
        batch_t = batch_t.to(device)
        
        with torch.no_grad():
            outputs = model(batch_t)
            probabilities = torch.nn.functional.softmax(outputs, dim=1)
            confidence, predicted = torch.max(probabilities, 1)
            
        predicted_index = predicted.item()
        if 0 <= predicted_index < len(class_names):
            predicted_class = class_names[predicted_index]
        else:
            predicted_class = f"Unknown ({predicted_index})"
            
        conf_score = confidence.item()
        
        return {
            "predicted_class": predicted_class,
            "confidence": conf_score
        }
        
    except Exception as e:
        import traceback
        traceback.print_exc()
        print(f"Prediction error: {e}")
        return JSONResponse(status_code=500, content={"error": str(e)})

# For direct execution testing
if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=API_PORT)

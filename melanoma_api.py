from fastapi import FastAPI, File, UploadFile
from fastapi.responses import JSONResponse, HTMLResponse
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates
from fastapi.middleware.cors import CORSMiddleware
import shutil
import os
from typing import Optional
import tensorflow as tf
from PIL import Image
import numpy as np

app = FastAPI()

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Updated model path to use the models directory
MODEL_PATH = "models/melanoma_skin_cancer_model.h5"
tf.config.threading.set_intra_op_parallelism_threads(1)
tf.config.threading.set_inter_op_parallelism_threads(1)
model = tf.keras.models.load_model(MODEL_PATH)
TEMP_DIR = "temp"
os.makedirs(TEMP_DIR, exist_ok=True)
templates = Jinja2Templates(directory="templates")

@app.get("/", response_class=HTMLResponse)
async def get_home():
    with open("templates/melanoma_predict.html", "r") as f:
        html_content = f.read()
    return HTMLResponse(content=html_content)

@app.post("/predict")
async def predict_melanoma(file: UploadFile = File(...)):
    try:
        temp_file_path = os.path.join(TEMP_DIR, file.filename)
        with open(temp_file_path, "wb") as buffer:
            shutil.copyfileobj(file.file, buffer)

        # Preprocess image
        img = Image.open(temp_file_path).convert("RGB")
        img = img.resize((224, 224))  # Adjust size based on your model's requirements
        img_array = np.array(img) / 255.0
        img_array = np.expand_dims(img_array, axis=0)

        # Predict
        prediction = model.predict(img_array)
        probability = float(prediction[0][0])
        result = "Melanoma" if probability > 0.5 else "Benign"

        os.remove(temp_file_path)

        return {
            "result": result,
            "probability": probability,
            "confidence": f"{probability * 100:.2f}%" if result == "Melanoma" else f"{(1 - probability) * 100:.2f}%"
        }
    except Exception as e:
        return JSONResponse(
            status_code=500,
            content={"error": f"An error occurred: {str(e)}"}
        )

from fastapi import FastAPI, File, UploadFile
from fastapi.responses import JSONResponse, HTMLResponse, FileResponse
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates
from fastapi.middleware.cors import CORSMiddleware
import shutil
import os
from disease_prediction import DiseasePredictor
from typing import Optional
import tensorflow as tf
import cv2
import numpy as np
from datetime import datetime
import matplotlib.pyplot as plt

# Configure TensorFlow memory growth
tf.config.threading.set_inter_op_parallelism_threads(2)
tf.config.threading.set_intra_op_parallelism_threads(2)

app = FastAPI()

# Add CORS middleware
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # Allows all origins
    allow_credentials=True,
    allow_methods=["*"],  # Allows all methods
    allow_headers=["*"],  # Allows all headers
)

# Initialize the predictor
MODEL_PATH = "models/disease_model_1.h5"
try:
    predictor = DiseasePredictor(MODEL_PATH)
except Exception as e:
    print(f"Error initializing predictor: {str(e)}")
    predictor = None

# Create temp directory if it doesn't exist
TEMP_DIR = "temp"
os.makedirs(TEMP_DIR, exist_ok=True)

# Create heatmap directory if it doesn't exist
HEATMAP_DIR = "heatmaps"
os.makedirs(HEATMAP_DIR, exist_ok=True)

# Mount static files
app.mount("/heatmaps", StaticFiles(directory="heatmaps"), name="heatmaps")

# Mount templates
templates = Jinja2Templates(directory="templates")

@app.get("/", response_class=HTMLResponse)
async def get_home():
    """
    Serve the brain tumor prediction interface
    """
    try:
        with open("templates/brain_tumor_predict.html", "r", encoding="utf-8") as f:
            html_content = f.read()
        return HTMLResponse(content=html_content)
    except Exception as e:
        return JSONResponse(
            status_code=500,
            content={"error": f"Error reading template file: {str(e)}"}
        )

@app.post("/predict")
async def predict_tumor(file: UploadFile = File(...)):
    """
    Endpoint to predict brain tumor from uploaded MRI image and generate heatmap
    """
    if predictor is None:
        return JSONResponse(
            status_code=500,
            content={"error": "Model not properly initialized"}
        )
        
    try:
        # Generate unique filename using timestamp
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        temp_file_path = os.path.join(TEMP_DIR, f"{timestamp}_{file.filename}")
        heatmap_path = os.path.join(HEATMAP_DIR, f"heatmap_{timestamp}_{file.filename}.png")
        
        # Save uploaded file temporarily
        with open(temp_file_path, "wb") as buffer:
            shutil.copyfileobj(file.file, buffer)
        
        # Make prediction
        result = predictor.predict(temp_file_path)
        
        if result is None:
            return JSONResponse(
                status_code=400,
                content={"error": "Failed to process the image"}
            )
        
        # Generate heatmap
        try:
            original_img, heatmap_img = predictor.generate_gradcam(temp_file_path, heatmap_path)
            if heatmap_img is not None:
                result["heatmap_path"] = f"/heatmaps/{os.path.basename(heatmap_path)}"
                result["heatmap_generated"] = True
            else:
                result["heatmap_generated"] = False
        except Exception as e:
            print(f"Error generating heatmap: {str(e)}")
            result["heatmap_generated"] = False
            result["heatmap_path"] = None
        
        # Clean up temporary file
        os.remove(temp_file_path)
        
        return result
        
    except Exception as e:
        return JSONResponse(
            status_code=500,
            content={"error": f"An error occurred: {str(e)}"}
        )

@app.get("/health")
async def health_check():
    """
    Health check endpoint
    """
    return {"status": "healthy" if predictor is not None else "model_not_loaded"}

def generate_gradcam(self, img_path, output_path=None):
    try:
        # ... your GradCAM code ...
        if output_path:
            plt.savefig(output_path, bbox_inches='tight', pad_inches=0)
            print(f"Saved heatmap to {output_path}")
        plt.close()
        return img_array, superimposed_img
    except Exception as e:
        print(f"Error generating GradCAM: {str(e)}")
        return None, None 
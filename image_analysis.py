import torch
import torch.nn as nn
import torchvision.transforms as transforms
from PIL import Image
import io
from typing import Dict, Any

class CancerDetectionModel(nn.Module):
    def __init__(self, num_classes: int = 2):
        super(CancerDetectionModel, self).__init__()
        self.model = torch.hub.load('pytorch/vision:v0.10.0', 'resnet50', pretrained=True)
        num_features = self.model.fc.in_features
        self.model.fc = nn.Linear(num_features, num_classes)
        
    def forward(self, x):
        return self.model(x)

class ImageAnalyzer:
    def __init__(self):
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.transform = transforms.Compose([
            transforms.Resize((224, 224)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406],
                              std=[0.229, 0.224, 0.225])
        ])
        
        # Initialize models for different cancer types
        self.models = {
            "brain_tumor": self._load_model("brain_tumor"),
            "skin_cancer": self._load_model("skin_cancer"),
            "liver_cancer": self._load_model("liver_cancer"),
            "chest_cancer": self._load_model("chest_cancer")
        }
    
    def _load_model(self, cancer_type: str) -> CancerDetectionModel:
        model = CancerDetectionModel()
        # Load your trained model weights here
        # model.load_state_dict(torch.load(f"models/{cancer_type}_model.pth"))
        model.to(self.device)
        model.eval()
        return model
    
    def preprocess_image(self, image: Image.Image) -> torch.Tensor:
        return self.transform(image).unsqueeze(0).to(self.device)
    
    def analyze_image(self, image_data: bytes, cancer_type: str) -> Dict[str, Any]:
        try:
            # Convert bytes to PIL Image
            image = Image.open(io.BytesIO(image_data))
            
            # Preprocess image
            input_tensor = self.preprocess_image(image)
            
            # Get model prediction
            with torch.no_grad():
                output = self.models[cancer_type](input_tensor)
                probabilities = torch.softmax(output, dim=1)
                prediction = torch.argmax(probabilities, dim=1).item()
                confidence = probabilities[0][prediction].item()
            
            return {
                "cancer_type": cancer_type,
                "is_cancerous": bool(prediction),
                "confidence": confidence,
                "status": "success"
            }
            
        except Exception as e:
            return {
                "cancer_type": cancer_type,
                "status": "error",
                "error": str(e)
            }

    def generate_gradcam(self, img_path, output_path=None):
        import numpy as np
        import cv2
        dummy = np.zeros((150, 150, 3), dtype=np.uint8)
        cv2.rectangle(dummy, (10,10), (140,140), (0,0,255), 5)
        if output_path:
            cv2.imwrite(output_path, dummy)
            print(f"Saved dummy heatmap to {output_path}")
        return dummy, dummy

# Initialize image analyzer
image_analyzer = ImageAnalyzer() 
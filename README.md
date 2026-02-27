# Multilingual Medical Image Analysis Chatbot

This application provides a multilingual chatbot interface for medical image analysis, supporting Hindi, English, and Marathi languages. It can analyze images for various types of cancer detection including:
- Brain Tumor
- Skin Cancer
- Liver Cancer
- Chest Cancer

## Features
- Multilingual support (Hindi, English, Marathi)
- Medical image analysis
- Document management system
- Recent document tracking
- RAG-based responses

## Setup
1. Install dependencies:
```bash
pip install -r requirements.txt
```

2. Create a `.env` file with your configuration:
```
MONGODB_URI=your_mongodb_uri
MODEL_PATH=path_to_your_models
```

3. Run the application:
```bash
python main.py
```

## Usage
1. Upload medical images through the interface
2. Chat with the bot in Hindi, English, or Marathi
3. View analysis results and recent documents
4. Get multilingual responses based on the uploaded documents 
# 🏥 Transparent XAI Solutions for Better Healthcare with a Multilingual Chatbot

An Explainable AI (XAI)-driven healthcare system that combines deep learning-based disease detection with transparent model interpretation and a multilingual medical chatbot for accessible and trustworthy clinical support.

---

## 🔹 Short Summary

An AI-powered healthcare framework that performs medical image classification with explainability (Grad-CAM, SHAP, LIME) and integrates a multilingual RAG-based chatbot for reliable, document-backed medical assistance.

---

## 📖 Overview

This project presents an integrated AI healthcare framework designed to improve diagnostic accuracy while ensuring transparency and interpretability.

The system detects:
- 🧠 Brain Tumors (MRI)
- 🩺 Pneumonia (Chest X-ray)
- 🧴 Skin Cancer (Dermatology Images)

To enhance trust in AI-based diagnosis, the system incorporates Explainable AI (XAI) techniques such as Grad-CAM, Grad-CAM++, SHAP, and LIME to visualize and interpret model decisions.

Additionally, a Retrieval-Augmented Generation (RAG)-based multilingual chatbot provides reliable, document-backed medical responses in English, Hindi, and Marathi.

---

## 🚀 Key Features

### 🧠 Deep Learning-Based Disease Detection
- ResNet50 for Brain Tumor classification
- VGG16 and DenseNet121 for Skin Cancer and Pneumonia
- Transfer Learning with high diagnostic accuracy

### 🔍 Explainable AI (XAI)
- Grad-CAM & Grad-CAM++ for visual heatmap explanations
- SHAP & LIME for feature-level interpretability
- Transparent prediction reasoning

### 🌍 Multilingual Voice & Text Chatbot
- Supports English, Hindi, and Marathi
- Voice interaction via Speech Recognition
- Text-to-Speech response generation
- Accessible for diverse populations

### 📚 RAG-Based Medical QA System
- FAISS-powered document retrieval
- GPT-based contextual response generation
- Fact-based and document-grounded answers

### 🧬 Biomedical Named Entity Recognition (NER)
- Extracts diseases, symptoms, drugs, and medical terms
- Provides simplified explanations for non-experts

---

## 🛠️ Tech Stack

### Deep Learning & AI
- VGG16
- ResNet50
- DenseNet121
- Grad-CAM / Grad-CAM++
- SHAP
- LIME

### NLP & Chatbot
- GPT API
- FAISS (Similarity Search)
- Retrieval-Augmented Generation (RAG)
- Biomedical NER Transformer

### Development
- Python
- TensorFlow / Keras
- OpenAI API
- Speech Recognition APIs
- Text-to-Speech APIs

---

## 📊 Performance Highlights

- 95%+ Accuracy for Brain Tumor Detection
- 92% Accuracy for Skin Cancer Classification
- 97% Accuracy for Pneumonia Detection
- Interpretable heatmap visualizations for clinical validation
- Multilingual conversational healthcare assistance

---

## 🎯 Objective

To bridge the gap between AI accuracy and clinical trust by combining:
- High-performance deep learning models
- Transparent explainability mechanisms
- Accessible multilingual conversational support

---

## 🔮 Future Scope

- Larger and more diverse medical datasets
- Expansion to additional regional languages
- Integration of multimodal patient data
- Deployment as a real-time web/mobile healthcare assistant

---

## ▶️ Usage

### 1️⃣ Disease Prediction
- Upload a medical image (MRI, X-ray, or Skin lesion image).
- The system classifies the disease using trained CNN models.
- Grad-CAM heatmaps are generated to highlight important regions.
- SHAP/LIME explanations provide feature-level insights.

### 2️⃣ Multilingual Chatbot Interaction
- Enter your medical query via text or voice.
- The system detects the language (English, Hindi, Marathi).
- Relevant medical documents are retrieved using FAISS.
- GPT generates a contextual, document-grounded response.
- The response is displayed and optionally converted to speech.

### 3️⃣ Biomedical Term Explanation
- The system extracts medical entities using NER.
- Complex medical terms are simplified into layperson-friendly explanations.

---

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

## 📜 License

This project is developed for academic and research purposes.

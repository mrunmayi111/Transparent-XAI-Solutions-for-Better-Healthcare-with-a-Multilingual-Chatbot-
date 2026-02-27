from fastapi import FastAPI, UploadFile, File, HTTPException, Body
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from fastapi.responses import FileResponse, StreamingResponse
from pymongo import MongoClient
from datetime import datetime
import os
from dotenv import load_dotenv
from typing import List, Dict
import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer
from PIL import Image
import io
import json
import openai
from deep_translator import GoogleTranslator
from langdetect import detect
from pydantic import BaseModel
from gtts import gTTS
import tempfile
import base64

# Load environment variables
load_dotenv()

# Create required directories
os.makedirs("templates", exist_ok=True)
os.makedirs("static", exist_ok=True)

app = FastAPI(title="Multilingual Medical Image Analysis Chatbot")

# CORS middleware
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Mount static files
app.mount("/static", StaticFiles(directory="static"), name="static")

# Serve the main HTML file
@app.get("/")
async def read_root():
    return FileResponse('templates/index.html')

# Language codes for speech recognition
LANGUAGE_CODES = {
    "en": "en-US",
    "hi": "hi-IN",
    "mr": "mr-IN"
}

# Chat message model
class ChatMessage(BaseModel):
    message: str
    language: str = "en"
    is_speech: bool = False

# Store conversation history
conversation_history = []

@app.post("/chat")
async def chat(chat_message: ChatMessage):
    try:
        # Check if OpenAI API key is configured
        api_key = os.getenv("OPENAI_API_KEY")
        if not api_key:
            raise ValueError("OpenAI API key is not configured")

        # Detect input language
        detected_lang = detect_language(chat_message.message)

        # Add user message to conversation history
        conversation_history.append({"role": "user", "content": chat_message.message})

        # Prepare messages for OpenAI
        messages = [
            {"role": "system", "content": """You are a helpful medical assistant specializing in cancer detection and analysis. 
            You can discuss brain tumors, skin cancer, liver cancer, and chest cancer. 
            Provide accurate, informative responses while being empathetic and clear.
            Always respond in a conversational and friendly manner."""}
        ]
        messages.extend(conversation_history[-5:])  # Keep last 5 messages for context

        # Set OpenAI API key
        openai.api_key = api_key
        
        # Call OpenAI API
        completion = openai.ChatCompletion.create(
            model="gpt-3.5-turbo",
            messages=messages,
            temperature=0.7,
            max_tokens=500
        )
        response = completion.choices[0].message['content']

        # Add assistant response to conversation history
        conversation_history.append({"role": "assistant", "content": response})

        # Translate response if needed
        if chat_message.language != "en":
            response = translate_text(response, chat_message.language)

        # Generate speech if requested
        if chat_message.is_speech:
            try:
                # Create a unique temporary file
                temp_file = tempfile.NamedTemporaryFile(delete=False, suffix='.mp3')
                temp_file.close()  # Close the file before using it

                # Generate speech
                tts = gTTS(text=response, lang=chat_message.language)
                tts.save(temp_file.name)
                
                # Read the audio file
                with open(temp_file.name, 'rb') as audio_file:
                    audio_data = base64.b64encode(audio_file.read()).decode('utf-8')
                
                # Delete the temporary file
                try:
                    os.unlink(temp_file.name)
                except Exception as e:
                    print(f"Warning: Could not delete temporary file: {str(e)}")
                
                return {
                    "response": response,
                    "audio": audio_data,
                    "is_speech": True
                }
            except Exception as e:
                print(f"Error generating speech: {str(e)}")
                # If speech generation fails, return text-only response
                return {"response": response, "is_speech": False}
            
        return {"response": response, "is_speech": False}
    except ValueError as ve:
        print(f"Configuration error: {str(ve)}")
        return {"response": "Server configuration error. Please contact the administrator."}
    except Exception as e:
        print(f"Error in chat: {str(e)}")
        return {"response": f"An error occurred: {str(e)}"}

# MongoDB setup
client = MongoClient(os.getenv("MONGODB_URI"))
db = client.medical_chatbot
documents = db.documents
chat_history = db.chat_history

# Load models (you'll need to replace these with your actual model paths)
MODELS = {
    "brain_tumor": None,  # Replace with actual model
    "skin_cancer": None,  # Replace with actual model
    "liver_cancer": None,  # Replace with actual model
    "chest_cancer": None,  # Replace with actual model
}

# Language detection and translation setup
def detect_language(text: str) -> str:
    try:
        return detect(text)
    except:
        return "en"

def translate_text(text: str, target_lang: str) -> str:
    try:
        translator = GoogleTranslator(source='auto', target=target_lang)
        return translator.translate(text)
    except Exception as e:
        print(f"Translation error: {str(e)}")
        return text

@app.post("/upload")
async def upload_document(file: UploadFile = File(...)):
    try:
        contents = await file.read()
        image = Image.open(io.BytesIO(contents))
        
        # Save document metadata
        doc = {
            "filename": file.filename,
            "upload_date": datetime.utcnow(),
            "content_type": file.content_type,
            "size": len(contents)
        }
        
        document_id = documents.insert_one(doc).inserted_id
        
        return {"message": "Document uploaded successfully", "document_id": str(document_id)}
    except Exception as e:
        raise HTTPException(status_code=400, detail=str(e))

@app.get("/recent-documents")
async def get_recent_documents():
    recent_docs = list(documents.find().sort("upload_date", -1).limit(5))
    return [{"filename": doc["filename"], 
             "upload_date": doc["upload_date"],
             "content_type": doc["content_type"]} for doc in recent_docs]

@app.post("/analyze")
async def analyze_image(file: UploadFile = File(...), cancer_type: str = None):
    try:
        contents = await file.read()
        image = Image.open(io.BytesIO(contents))
        
        # Perform analysis based on cancer type
        if cancer_type not in MODELS:
            raise HTTPException(status_code=400, detail="Invalid cancer type")
            
        # Add your model inference code here
        result = {"status": "analyzed", "cancer_type": cancer_type}
        
        return result
    except Exception as e:
        raise HTTPException(status_code=400, detail=str(e))
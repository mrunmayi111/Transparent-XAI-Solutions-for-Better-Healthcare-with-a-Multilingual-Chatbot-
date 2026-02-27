import os
from transformers import AutoTokenizer, AutoModelForTokenClassification, pipeline
import openai
from dotenv import load_dotenv
import streamlit as st

# Load environment variables
load_dotenv()

# Initialize OpenAI client
openai.api_key = os.getenv("OPENAI_API_KEY")

def analyze_medical_terms(text):
    # Load biomedical NER model
    model_name = "kamalkraj/BioBERT-NER"
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    model = AutoModelForTokenClassification.from_pretrained(model_name)
    
    # Create NER pipeline
    ner_pipeline = pipeline("ner", model=model, tokenizer=tokenizer, aggregation_strategy="simple")
    
    # Get medical terms
    results = ner_pipeline(text)
    print("NER results:", results)
    
    # Process each medical term with OpenAI
    explanations = []
    for entity in results:
        # Create prompt for OpenAI
        prompt = f"Explain the medical term '{entity['word']}' ({entity['entity_group']}). Include: 1) What it means, 2) Common symptoms if it's a condition, 3) Possible causes if applicable. Keep it concise and medical but easy to understand."
        
        # Get explanation from OpenAI
        response = openai.ChatCompletion.create(
            model="gpt-3.5-turbo",
            messages=[
                {"role": "system", "content": "You are a helpful medical assistant that explains medical terms in simple language."},
                {"role": "user", "content": prompt}
            ],
            max_tokens=150
        )
        
        explanation = response.choices[0].message.content
        explanations.append({
            'term': entity['word'],
            'type': entity['entity_group'],
            'explanation': explanation
        })
    
    return explanations

def main():
    # Example usage
    text = "I feel like vomiting and cold and fever and cough."
    print("🔍 Analyzing medical terms...\n")
    
    if not text or not text.strip():
        st.info("No text found in PDF. Attempting OCR...")
        text = extract_text_with_ocr("temp_report.pdf")
        if not text:
            raise Exception("Could not extract text from the PDF using OCR")
    print("Extracted text:", text)
    
    results = analyze_medical_terms(text)
    
    print("📋 Analysis Results:")
    for result in results:
        print(f"\n🏥 Term: {result['term']} ({result['type']})")
        print(f"📝 Explanation: {result['explanation']}")
        print("-" * 50)

    result = qa_chain({"question": question, "context": context})
    print("QA chain result:", result)

if __name__ == "__main__":
    main() 
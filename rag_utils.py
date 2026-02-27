from transformers import AutoTokenizer, AutoModel
import torch
from typing import List, Dict
import numpy as np
from pymongo import MongoClient
import os
from dotenv import load_dotenv

load_dotenv()

class RAGSystem:
    def __init__(self):
        # Initialize the model and tokenizer
        self.tokenizer = AutoTokenizer.from_pretrained('sentence-transformers/all-MiniLM-L6-v2')
        self.model = AutoModel.from_pretrained('sentence-transformers/all-MiniLM-L6-v2')
        
        # MongoDB connection
        self.client = MongoClient(os.getenv("MONGODB_URI"))
        self.db = self.client.medical_chatbot
        self.documents = self.db.documents
        
    def get_embedding(self, text: str) -> np.ndarray:
        # Tokenize and get model output
        inputs = self.tokenizer(text, return_tensors="pt", padding=True, truncation=True)
        with torch.no_grad():
            outputs = self.model(**inputs)
        
        # Mean pooling
        token_embeddings = outputs.last_hidden_state
        mask = inputs['attention_mask'].unsqueeze(-1).expand(token_embeddings.size()).float()
        sum_embeddings = torch.sum(token_embeddings * mask, 1)
        sum_mask = torch.sum(mask, 1)
        mean_embeddings = sum_embeddings / sum_mask
        
        return mean_embeddings.numpy()
    
    def find_relevant_documents(self, query: str, k: int = 5) -> List[Dict]:
        # Get query embedding
        query_embedding = self.get_embedding(query)
        
        # Get all documents
        all_docs = list(self.documents.find())
        
        # Calculate similarities
        similarities = []
        for doc in all_docs:
            if 'embedding' in doc:
                doc_embedding = np.array(doc['embedding'])
                similarity = np.dot(query_embedding, doc_embedding) / (
                    np.linalg.norm(query_embedding) * np.linalg.norm(doc_embedding)
                )
                similarities.append((doc, similarity))
        
        # Sort by similarity and return top k
        similarities.sort(key=lambda x: x[1], reverse=True)
        return [doc for doc, _ in similarities[:k]]
    
    def generate_response(self, query: str, relevant_docs: List[Dict]) -> str:
        # Combine relevant document information
        context = "\n".join([doc.get('content', '') for doc in relevant_docs])
        
        # Generate response based on context and query
        # This is a simple implementation - you might want to use a more sophisticated
        # language model for better responses
        response = f"Based on the available information: {context}\n\nQuery: {query}"
        
        return response
    
    def process_query(self, query: str) -> str:
        # Find relevant documents
        relevant_docs = self.find_relevant_documents(query)
        
        # Generate response
        response = self.generate_response(query, relevant_docs)
        
        return response

# Initialize RAG system
rag_system = RAGSystem() 
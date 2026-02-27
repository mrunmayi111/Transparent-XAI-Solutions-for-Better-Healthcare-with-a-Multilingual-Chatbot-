import os
from typing import List
from dotenv import load_dotenv
from langchain.embeddings import OpenAIEmbeddings
from langchain.vectorstores import Chroma
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain.chains import ConversationalRetrievalChain
from langchain.memory import ConversationBufferMemory
from langchain.chat_models import ChatOpenAI
from langchain.prompts import PromptTemplate
import logging

load_dotenv()
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

class RAGSystem:
    def __init__(self):
        self.embeddings = OpenAIEmbeddings()
        self.vector_store = None
        self.qa_chain = None
        self.chat_history = []

    def process_document(self, text: str):
        """
        Process the document and create vector embeddings
        """
        if not text or not text.strip():
            raise Exception("No text content provided for processing")

        # Split text into chunks
        text_splitter = RecursiveCharacterTextSplitter(
            chunk_size=1000,
            chunk_overlap=200,
            length_function=len,
            separators=["\n\n", "\n", ".", "!", "?", ",", " ", ""]
        )
        chunks = text_splitter.split_text(text)
        
        if not chunks:
            raise Exception("No valid text chunks could be created")

        logger.info(f"Created {len(chunks)} text chunks for processing")

        # Create vector store
        try:
            self.vector_store = Chroma.from_texts(
                chunks,
                self.embeddings,
                persist_directory="./chroma_db"
            )
            logger.info("Successfully created vector store")
        except Exception as e:
            logger.error(f"Error creating vector store: {str(e)}")
            raise Exception(f"Failed to create vector store: {str(e)}")

        # Initialize QA chain
        self._initialize_qa_chain()

    def _initialize_qa_chain(self):
        """
        Initialize the question-answering chain
        """
        try:
            # Custom prompt template
            template = """You are a helpful medical assistant that helps patients understand their MRI brain reports. 
            Use the following pieces of context to answer the question at the end. 
            If you don't know the answer, just say that you don't know, don't try to make up an answer.
            
            Context: {context}
            
            Chat History: {chat_history}
            Human: {question}
            Assistant:"""

            QA_CHAIN_PROMPT = PromptTemplate(
                input_variables=["context", "chat_history", "question"],
                template=template
            )

            # Initialize memory
            memory = ConversationBufferMemory(
                memory_key="chat_history",
                return_messages=True
            )

            # Create QA chain
            self.qa_chain = ConversationalRetrievalChain.from_llm(
                llm=ChatOpenAI(temperature=0),
                retriever=self.vector_store.as_retriever(),
                memory=memory,
                combine_docs_chain_kwargs={"prompt": QA_CHAIN_PROMPT}
            )
            logger.info("Successfully initialized QA chain")
        except Exception as e:
            logger.error(f"Error initializing QA chain: {str(e)}")
            raise Exception(f"Failed to initialize QA chain: {str(e)}")

    def get_summary(self) -> str:
        """
        Generate a summary of the MRI report
        """
        if not self.qa_chain:
            raise Exception("QA chain not initialized")

        summary_prompt = """Please provide a clear and concise summary of this MRI brain report. 
        Focus on the key findings and their implications in simple terms that a patient can understand. 
        Include any important measurements or observations that were made."""

        try:
            response = self.qa_chain({"question": summary_prompt})
            return response["answer"]
        except Exception as e:
            logger.error(f"Error generating summary: {str(e)}")
            raise Exception(f"Failed to generate summary: {str(e)}")

    def ask_question(self, question: str) -> str:
        """
        Ask a question about the MRI report
        """
        if not self.qa_chain:
            raise Exception("QA chain not initialized")

        try:
            response = self.qa_chain({"question": question})
            return response["answer"]
        except Exception as e:
            logger.error(f"Error processing question: {str(e)}")
            raise Exception(f"Failed to process question: {str(e)}") 
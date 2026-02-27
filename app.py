import streamlit as st
import os
from pdf_processor import PDFProcessor
from rag_system import RAGSystem
from pdf2image import convert_from_path
import pytesseract
from PIL import Image
import tempfile
import sys

st.set_page_config(page_title="MRI Report Assistant", page_icon="🧠")

# Custom CSS for messenger-style chat with avatars
st.markdown(
    """
    <style>
    body, .stApp {
        background-color: #18181b !important;
        color: #f3f4f6 !important;
    }
    .block-container {
        background: #23232a !important;
        border-radius: 18px;
        padding: 2rem 2rem 2rem 2rem;
        box-shadow: 0 4px 32px rgba(0,0,0,0.25);
    }
    .chat-row {
        display: flex;
        align-items: flex-end;
        margin-bottom: 12px;
    }
    .chat-row.user {
        flex-direction: row-reverse;
        justify-content: flex-end;
    }
    .chat-row.bot {
        flex-direction: row;
        justify-content: flex-start;
    }
    .chat-avatar {
        width: 40px;
        height: 40px;
        border-radius: 50%;
        background: #e0e0e0;
        display: flex;
        align-items: center;
        justify-content: center;
        margin: 0 10px;
        font-size: 24px;
        box-shadow: 0 2px 8px rgba(0,0,0,0.10);
    }
    .chat-bubble {
        max-width: 70%;
        padding: 14px 18px;
        border-radius: 18px;
        box-shadow: 0 2px 8px rgba(0,0,0,0.10);
        font-size: 1rem;
        line-height: 1.5;
        word-break: break-word;
    }
    .chat-bubble.user {
        background: #2eccb6;
        color: #fff;
        border-bottom-right-radius: 4px;
        border-bottom-left-radius: 18px;
        margin-right: 8px;
        margin-left: 0;
    }
    .chat-bubble.bot {
        background: #e5e7eb;
        color: #23232a;
        border-bottom-left-radius: 4px;
        border-bottom-right-radius: 18px;
        margin-left: 8px;
        margin-right: 0;
    }
    .stFileUploader > label {
        color: #a259ff !important;
    }
    </style>
    """,
    unsafe_allow_html=True
)

# Configure Tesseract path based on OS
if sys.platform.startswith('win'):
    pytesseract.pytesseract.tesseract_cmd = r'C:\Program Files\Tesseract-OCR\tesseract.exe'  # Windows default path
elif sys.platform.startswith('linux'):
    pytesseract.pytesseract.tesseract_cmd = '/usr/bin/tesseract'  # Linux default path
elif sys.platform.startswith('darwin'):
    pytesseract.pytesseract.tesseract_cmd = '/usr/local/bin/tesseract'  # MacOS default path

st.title("🧠 MRI Report Assistant")
st.write("Upload your MRI brain report and get a clear explanation of the findings.")

# Initialize session state
if 'rag_system' not in st.session_state:
    st.session_state.rag_system = None
if 'report_processed' not in st.session_state:
    st.session_state.report_processed = False

# File uploader
uploaded_file = st.file_uploader("Upload your MRI report (PDF)", type=['pdf'])

if uploaded_file is not None:
    # Save the uploaded file temporarily
    with open("temp_report.pdf", "wb") as f:
        f.write(uploaded_file.getvalue())
    
    # Process the PDF
    if not st.session_state.report_processed:
        with st.spinner("Processing your report..."):
            try:
                # First try normal PDF text extraction
                pdf_processor = PDFProcessor("temp_report.pdf")
                text = pdf_processor.extract_text()
                
                # If no text is extracted, try OCR
                if not text or not text.strip():
                    st.info("No text found in PDF. Attempting OCR...")
                    text = extract_text_with_ocr("temp_report.pdf")
                    if not text:
                        raise Exception("Could not extract text from the PDF using OCR")
                
                # Initialize and process with RAG system
                st.session_state.rag_system = RAGSystem()
                st.session_state.rag_system.process_document(text)
                st.session_state.report_processed = True
                
                # Get and display summary
                summary = st.session_state.rag_system.get_summary()
                st.subheader("Report Summary")
                st.write(summary)
                
            except Exception as e:
                st.error(f"Error processing the report: {str(e)}")
                st.session_state.report_processed = False

    # Chat interface
    if st.session_state.report_processed:
        st.subheader("Ask questions about your report")
        
        # Initialize chat history
        if "messages" not in st.session_state:
            st.session_state.messages = []

        # Display chat history
        for message in st.session_state.messages:
            if message["role"] == "user":
                st.markdown(
                    f'''<div class="chat-row user">
                            <div class="chat-avatar" style="background:#2eccb6; color:#fff;">👤</div>
                            <div class="chat-bubble user">{message["content"]}</div>
                        </div>''',
                    unsafe_allow_html=True
                )
            else:
                st.markdown(
                    f'''<div class="chat-row bot">
                            <div class="chat-avatar" style="background:#e5e7eb; color:#23232a;">🤖</div>
                            <div class="chat-bubble bot">{message["content"]}</div>
                        </div>''',
                    unsafe_allow_html=True
                )

        # Chat input
        if prompt := st.chat_input("Ask a question about your MRI report"):
            # Add user message to chat history
            st.session_state.messages.append({"role": "user", "content": prompt})
            st.markdown(
                f'''<div class="chat-row user">
                        <div class="chat-avatar" style="background:#2eccb6; color:#fff;">👤</div>
                        <div class="chat-bubble user">{prompt}</div>
                    </div>''',
                unsafe_allow_html=True
            )

            # Get response from RAG system
            with st.spinner("Thinking..."):
                response = st.session_state.rag_system.ask_question(prompt)
                st.markdown(
                    f'''<div class="chat-row bot">
                            <div class="chat-avatar" style="background:#e5e7eb; color:#23232a;">🤖</div>
                            <div class="chat-bubble bot">{response}</div>
                        </div>''',
                    unsafe_allow_html=True
                )
                st.session_state.messages.append({"role": "assistant", "content": response})

# Clean up temporary file
if os.path.exists("temp_report.pdf"):
    os.remove("temp_report.pdf")

def extract_text_with_ocr(pdf_path):
    """
    Convert PDF to image and extract text using OCR
    """
    try:
        # Create a temporary directory for images
        with tempfile.TemporaryDirectory() as temp_dir:
            # Convert PDF to image with higher DPI for better OCR
            images = convert_from_path(
                pdf_path,
                dpi=300,
                output_folder=temp_dir,
                fmt='png'
            )
            
            if not images:
                st.error("No images could be extracted from the PDF")
                return None
            
            # Extract text from each page
            full_text = ""
            for i, image in enumerate(images):
                # Preprocess image for better OCR
                # Convert to grayscale
                image = image.convert('L')
                # Increase contrast
                image = Image.eval(image, lambda x: 0 if x < 128 else 255)
                
                # Extract text with custom configuration
                text = pytesseract.image_to_string(
                    image,
                    config='--psm 6 --oem 3'  # Page segmentation mode 6: Assume a single uniform block of text
                )
                
                if text.strip():
                    full_text += text + "\n"
            
            if not full_text.strip():
                st.error("OCR could not extract any text from the images")
                return None
                
            return full_text.strip()
            
    except Exception as e:
        st.error(f"OCR Error: {str(e)}")
        return None 
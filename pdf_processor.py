import PyPDF2
from typing import List
import logging
import pytesseract
from pdf2image import convert_from_path
from PIL import Image
import os

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

class PDFProcessor:
    def __init__(self, pdf_path: str):
        self.pdf_path = pdf_path

    def extract_text(self) -> str:
        """
        Extract text from the PDF file. Use OCR if no text is found.
        """
        text = ""
        try:
            with open(self.pdf_path, 'rb') as file:
                pdf_reader = PyPDF2.PdfReader(file)
                if len(pdf_reader.pages) == 0:
                    raise Exception("PDF file appears to be empty or corrupted")
                
                for page_num, page in enumerate(pdf_reader.pages):
                    page_text = page.extract_text()
                    if page_text:
                        text += page_text + "\n"
                
                if text.strip():
                    logger.info(f"Successfully extracted {len(text)} characters from PDF using PyPDF2")
                    return text
                else:
                    logger.warning("No text found with PyPDF2, attempting OCR...")
                    text = self.ocr_pdf()
                    if text.strip():
                        logger.info(f"Successfully extracted {len(text)} characters from PDF using OCR")
                        return text
                    else:
                        raise Exception("No text could be extracted from the PDF, even with OCR")
        except Exception as e:
            logger.error(f"Error processing PDF: {str(e)}")
            raise Exception(f"Error processing PDF: {str(e)}")

    def ocr_pdf(self) -> str:
        """
        Use OCR to extract text from each page image of the PDF.
        """
        text = ""
        try:
            images = convert_from_path(self.pdf_path)
            for i, image in enumerate(images):
                page_text = pytesseract.image_to_string(image)
                if page_text.strip():
                    text += page_text + "\n"
                else:
                    logger.warning(f"OCR found no text on page {i+1}")
            return text
        except Exception as e:
            logger.error(f"Error during OCR: {str(e)}")
            return ""

    def chunk_text(self, text: str, chunk_size: int = 1000, overlap: int = 200) -> List[str]:
        """
        Split text into overlapping chunks for better processing
        """
        if not text.strip():
            raise Exception("Cannot chunk empty text")
            
        chunks = []
        start = 0
        text_length = len(text)

        while start < text_length:
            end = start + chunk_size
            if end > text_length:
                end = text_length
            chunk = text[start:end].strip()
            if chunk:  # Only add non-empty chunks
                chunks.append(chunk)
            start = end - overlap

        if not chunks:
            raise Exception("No valid chunks could be created from the text")
            
        logger.info(f"Created {len(chunks)} text chunks")
        return chunks 
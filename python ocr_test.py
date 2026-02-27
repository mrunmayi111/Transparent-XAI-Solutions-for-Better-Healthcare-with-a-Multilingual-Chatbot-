from pdf2image import convert_from_path
images = convert_from_path('yourfile.pdf')
images[0].save('page1.png', 'PNG')


import pytesseract
from PIL import Image

def extract_text_from_image(image_path):
    """
    Extract text from an image using Tesseract OCR
    
    Args:
        image_path (str): Path to the image file
        
    Returns:
        str: Extracted text from the image
    """
    try:
        # Open the image using PIL
        image = Image.open(image_path)
        
        # Extract text from the image
        text = pytesseract.image_to_string(image)
        
        return text.strip()
    except Exception as e:
        return f"Error: {str(e)}"

if _name_ == "_main_":
    # Example usage
    image_path = "C:\Users\Saniya\Desktop\brain_report.webp"  # Replace with your image path
    extracted_text = extract_text_from_image(image_path)
    print("Extracted Text:")
    print(extracted_text)
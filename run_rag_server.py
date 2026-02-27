import subprocess
import sys
import os

def run_rag_server():
    try:
        # Get the directory of the current script
        current_dir = os.path.dirname(os.path.abspath(__file__))
        
        # Run the Streamlit app
        subprocess.run([sys.executable, "-m", "streamlit", "run", 
                       os.path.join(current_dir, "app.py"),
                       "--server.port", "8501",
                       "--server.address", "localhost"])
    except Exception as e:
        print(f"Error running RAG server: {str(e)}")
        sys.exit(1)

if __name__ == "__main__":
    run_rag_server() 
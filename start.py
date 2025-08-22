import os
import subprocess
import sys
import time
from threading import Thread

def run_backend():
    """Run the FastAPI backend server"""
    os.chdir(os.path.join(os.path.dirname(__file__), 'backend'))
    subprocess.run([sys.executable, "-m", "uvicorn", "app.main:app", "--reload", "--port", "8000"])

def run_frontend():
    """Run the React frontend development server"""
    os.chdir(os.path.join(os.path.dirname(__file__), 'frontend'))
    if os.name == 'nt':  # Windows
        subprocess.run(["npm.cmd", "start"])
    else:  # Unix/Linux/MacOS
        subprocess.run(["npm", "start"])

if __name__ == "__main__":
    print("Starting Cartoon Sketch Colorization application...")
    print("=" * 50)
    
    # Start backend in a separate thread
    backend_thread = Thread(target=run_backend)
    backend_thread.daemon = True
    backend_thread.start()
    
    print("Backend server starting at http://localhost:8000")
    print("API documentation available at http://localhost:8000/docs")
    print("=" * 50)
    
    # Give the backend some time to start
    time.sleep(3)
    
    # Start frontend
    print("Starting frontend server...")
    run_frontend()

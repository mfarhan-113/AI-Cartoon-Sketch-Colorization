from fastapi import FastAPI, UploadFile, File
import tensorflow as tf
import numpy as np
from PIL import Image
import io
import base64
import os
import sys

app = FastAPI()

# Print debug info
print("Current working directory:", os.getcwd())
print("Python path:", sys.path)

# Load model exactly like test.py
try:
    # Use absolute path to ensure we get the right file
    project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    model_path = os.path.join(project_root, 'pix2pix_generator.h5')
    print(f"Loading model from: {model_path}")
    generator = tf.keras.models.load_model(model_path, compile=False)
    print(f"Model loaded successfully! Type: {type(generator)}")
except Exception as e:
    print(f"Error loading model: {e}")
    generator = None

# Exact same function from test.py
def load_image_test(image_bytes):
    """Loads and preprocesses a single sketch image for testing (matches notebook)."""
    # Convert bytes to tensor
    image = tf.io.decode_png(image_bytes, channels=3)
    image = tf.image.resize(image, (256, 256))
    image = tf.cast(image, tf.float32) / 127.5 - 1  # Normalize to [-1, 1]
    return image  # No postprocessing, just return this

@app.post("/test-colorize")
async def test_colorize(file: UploadFile = File(...)):
    if not generator:
        return {"error": "Model not loaded"}
    
    try:
        # Read image bytes
        contents = await file.read()
        print(f"Processing image of size: {len(contents)} bytes")
        
        # EXACTLY match test.py processing
        sketch_image = load_image_test(contents)
        print(f"After load_image_test: shape={sketch_image.shape}, dtype={sketch_image.dtype}")
        
        # Add batch dimension
        sketch_image = tf.expand_dims(sketch_image, axis=0)
        print(f"After expand_dims: shape={sketch_image.shape}, dtype={sketch_image.dtype}")
        
        # Generate output with training=False
        generated_image = generator(sketch_image, training=False)
        print(f"Generated image: shape={generated_image.shape}, dtype={generated_image.dtype}")
        
        # Convert from [-1, 1] to [0, 1]
        generated_np = (generated_image[0].numpy() + 1) / 2.0
        
        # Convert to uint8 and create PIL Image
        generated_np = (generated_np * 255).astype(np.uint8)
        pil_image = Image.fromarray(generated_np)
        
        # Save to bytes
        img_byte_arr = io.BytesIO()
        pil_image.save(img_byte_arr, format='PNG')
        img_byte_arr.seek(0)
        colorized_bytes = img_byte_arr.getvalue()
        
        # Encode as base64 for JSON response
        base64_sketch = base64.b64encode(contents).decode('utf-8')
        base64_colorized = base64.b64encode(colorized_bytes).decode('utf-8')
        
        return {
            "input_image": f"data:image/png;base64,{base64_sketch}",
            "colorized_image": f"data:image/png;base64,{base64_colorized}"
        }
    
    except Exception as e:
        import traceback
        error_details = traceback.format_exc()
        print(f"Error in test_colorize: {str(e)}\n{error_details}")
        return {"error": str(e)}

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="127.0.0.1", port=8001)

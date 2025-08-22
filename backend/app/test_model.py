import tensorflow as tf
import os
import sys

print("Current working directory:", os.getcwd())
print("Python path:", sys.path)

# Try loading with relative path (like test.py)
try:
    print("\nTrying to load with relative path 'pix2pix_generator.h5'...")
    generator1 = tf.keras.models.load_model('D:\\farhan\\CS\\fyp\\pix2pix_generator.h5', compile=False)
    print("SUCCESS! Model loaded with relative path")
    print(f"Model type: {type(generator1)}")
except Exception as e:
    print(f"FAILED! Error loading with relative path: {e}")

# Try loading with absolute path
try:
    abs_path = os.path.abspath('pix2pix_generator.h5')
    print(f"\nTrying to load with absolute path '{abs_path}'...")
    generator2 = tf.keras.models.load_model(abs_path, compile=False)
    print("SUCCESS! Model loaded with absolute path")
    print(f"Model type: {type(generator2)}")
except Exception as e:
    print(f"FAILED! Error loading with absolute path: {e}")

# Try loading with project root path
try:
    project_root = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    model_path = os.path.join(project_root, 'pix2pix_generator.h5')
    print(f"\nTrying to load with project root path '{model_path}'...")
    generator3 = tf.keras.models.load_model(model_path, compile=False)
    print("SUCCESS! Model loaded with project root path")
    print(f"Model type: {type(generator3)}")
except Exception as e:
    print(f"FAILED! Error loading with project root path: {e}")

print("\nAll tests completed!")

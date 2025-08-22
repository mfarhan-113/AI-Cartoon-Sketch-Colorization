import tensorflow as tf
import matplotlib.pyplot as plt
import numpy as np

# NOTE: Only the generator is needed for inference/testing.
# The discriminator (pix2pix_discriminator.h5) is NOT required for generating images from sketches.
# It is only used during training.

generator = tf.keras.models.load_model('pix2pix_generator.h5', compile=False)

# --- Preprocessing function matching sketch2color.ipynb ---
def load_image_test(image_path):
    """Loads and preprocesses a single sketch image for testing (matches notebook)."""
    image = tf.io.read_file(image_path)
    image = tf.image.decode_png(image, channels=3)
    # If your test images are concatenated (sketch|color), split here as in the notebook.
    # For single sketch images, just resize and normalize:
    image = tf.image.resize(image, (256, 256))
    image = tf.cast(image, tf.float32) / 127.5 - 1  # Normalize to [-1, 1]
    return image

# Path to your test sketch image
# Replace with your actual test image path
TEST_IMAGE_PATH = 'C:\\Users\\farha\\Downloads\\2971046.png'

# Load and preprocess the sketch
sketch_image = load_image_test(TEST_IMAGE_PATH)
sketch_image = tf.expand_dims(sketch_image, axis=0)  # Add batch dimension

# Generate output (inference)
generated_image = generator(sketch_image, training=False)

# Display both sketch and output
plt.figure(figsize=(10, 5))

plt.subplot(1, 2, 1)
plt.title('Input Sketch')
plt.imshow((sketch_image[0] + 1) / 2)  # Convert back to [0, 1]
plt.axis('off')

plt.subplot(1, 2, 2)
plt.title('Generated Colored Image')
plt.imshow((generated_image[0] + 1) / 2)  # Convert back to [0, 1]
plt.axis('off')

plt.show()

# ---
# If you want to test with the discriminator, it is only useful for evaluating realism scores, not for generating images.
# For normal image generation, you do NOT need to load pix2pix_discriminator.h5.

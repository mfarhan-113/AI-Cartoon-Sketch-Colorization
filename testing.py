import os
import tensorflow as tf
import numpy as np
from skimage.metrics import structural_similarity as ssim
from skimage.metrics import peak_signal_noise_ratio as psnr
from sklearn.metrics import mean_absolute_error, mean_squared_error
import matplotlib.pyplot as plt

# Load the trained generator model
generator = tf.keras.models.load_model('pix2pix_generator.h5', compile=False)

# Function to load and preprocess image
def load_image(image_path):
    image = tf.io.read_file(image_path)
    image = tf.image.decode_png(image, channels=3)
    image = tf.image.resize(image, (256, 256))
    image = tf.cast(image, tf.float32) / 127.5 - 1  # Normalize to [-1, 1]
    return image

# Path to test images and ground truth folder
test_images_dir = r'D:\farhan\CS\fyp\text_sketch'  # Folder containing sketch images
ground_truth_dir = r'D:\farhan\CS\fyp\test_color'  # Folder containing ground truth images

# Evaluate all images in the test folder
results = []

for test_image_name in os.listdir(test_images_dir):
    # Load sketch image
    test_image_path = os.path.join(test_images_dir, test_image_name)
    sketch_image = load_image(test_image_path)
    sketch_image = tf.expand_dims(sketch_image, axis=0)  # Add batch dimension
    
    # Directly use the same name for ground truth image (without _gt suffix)
    ground_truth_path = os.path.join(ground_truth_dir, test_image_name)
    
    # Check if the ground truth image exists
    if os.path.exists(ground_truth_path):
        # Load ground truth image
        ground_truth_image = load_image(ground_truth_path)
        
        # Generate output image
        generated_image = generator(sketch_image, training=False)
        
        # Convert images from [-1, 1] to [0, 255] for metric calculation
        generated = ((generated_image[0].numpy() + 1) * 127.5).astype(np.uint8)
        ground_truth = ((ground_truth_image.numpy() + 1) * 127.5).astype(np.uint8)

        # Compute SSIM, PSNR, MAE, and MSE
        ssim_score = ssim(ground_truth, generated, channel_axis=-1)
        psnr_score = psnr(ground_truth, generated)
        mae_score = mean_absolute_error(ground_truth.flatten(), generated.flatten())
        mse_score = mean_squared_error(ground_truth.flatten(), generated.flatten())

        # Store results
        results.append({
            "image": test_image_name,
            "SSIM": ssim_score,
            "PSNR": psnr_score,
            "MAE": mae_score,
            "MSE": mse_score
        })
    else:
        print(f"Ground truth file not found for {test_image_name}. Skipping.")

# --- Plotting Metrics ---
# Extract data from results
image_names = [result['image'] for result in results]
ssim_scores = [result['SSIM'] for result in results]
psnr_scores = [result['PSNR'] for result in results]
mae_scores = [result['MAE'] for result in results]
mse_scores = [result['MSE'] for result in results]

# Create a bar plot
fig, ax = plt.subplots(figsize=(12, 6))

bar_width = 0.2
index = np.arange(len(image_names))

bar1 = ax.bar(index, ssim_scores, bar_width, label='SSIM')
bar2 = ax.bar(index + bar_width, psnr_scores, bar_width, label='PSNR')
bar3 = ax.bar(index + 2 * bar_width, mae_scores, bar_width, label='MAE')
bar4 = ax.bar(index + 3 * bar_width, mse_scores, bar_width, label='MSE')

# Labels and titles
ax.set_xlabel('Images')
ax.set_ylabel('Scores')
ax.set_title('Evaluation Metrics Comparison')
ax.set_xticks(index + 1.5 * bar_width)
ax.set_xticklabels(image_names, rotation=45, ha="right")
ax.legend()

plt.tight_layout()
plt.show()

# --- Display all results ---
for result in results:
    print(result)

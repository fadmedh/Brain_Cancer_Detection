"""
Helper script to generate synthetic brain MRI scans using Pillow.
This script creates two images:
1. sample_images/healthy_sample.jpg - A clean brain slice with no lesions.
2. sample_images/tumor_sample.jpg - A brain slice containing a simulated bright tumor lesion with swelling.
These images can be used to immediately test the Streamlit web application.
"""

import os
import math
import numpy as np
from PIL import Image, ImageDraw, ImageFilter

def generate_synthetic_mri():
    # Define folder path
    folder = "sample_images"
    if not os.path.exists(folder):
        os.makedirs(folder)
        print(f"Created directory: {folder}")
        
    size = 224
    center_x, center_y = size // 2, size // 2
    
    # 1. Generate HEALTHY sample
    healthy_img = Image.new("RGB", (size, size), "black")
    draw = ImageDraw.Draw(healthy_img)
    
    # Draw Skull (gray ellipse)
    rx, ry = 70, 85
    draw.ellipse(
        [center_x - rx, center_y - ry, center_x + rx, center_y + ry],
        fill=(40, 40, 40),
        outline=(180, 180, 180),
        width=3
    )
    
    # Draw Brain Matter (darker gray ellipse inside)
    draw.ellipse(
        [center_x - rx + 4, center_y - ry + 4, center_x + rx - 4, center_y + ry - 4],
        fill=(20, 20, 20)
    )
    
    # Draw ventricles (dark fluid-filled cavities in center)
    draw.ellipse(
        [center_x - 18, center_y - 20, center_x - 4, center_y + 10],
        fill=(5, 5, 5)
    )
    draw.ellipse(
        [center_x + 4, center_y - 20, center_x + 18, center_y + 10],
        fill=(5, 5, 5)
    )
    
    # Draw vertical hemisphere division line
    draw.line(
        [center_x, center_y - 75, center_x, center_y + 75],
        fill=(30, 30, 30),
        width=1
    )
    
    # Draw some random brain lobes/gyri features
    for angle in range(0, 360, 45):
        rad = math.radians(angle)
        gx = int(center_x + 45 * math.cos(rad))
        gy = int(center_y + 55 * math.sin(rad))
        draw.ellipse([gx - 8, gy - 8, gx + 8, gy + 8], fill=(32, 32, 32))
        
    # Save healthy sample
    healthy_path = os.path.join(folder, "healthy_sample.jpg")
    healthy_img.save(healthy_path, "JPEG")
    print(f"Saved healthy sample: {healthy_path}")
    
    # 2. Generate ABNORMAL (Tumor) sample
    tumor_img = healthy_img.copy()
    
    # We will create a separate transparent layer for the tumor to apply a soft blur effect
    # simulating swelling (edema) around the tumor.
    edema_layer = Image.new("RGBA", (size, size), (0, 0, 0, 0))
    edema_draw = ImageDraw.Draw(edema_layer)
    
    # Tumor location (in the right hemisphere)
    tx, ty = center_x + 25, center_y + 20
    
    # Draw swelling (edema) with transparency
    edema_draw.ellipse(
        [tx - 28, ty - 28, tx + 28, ty + 28],
        fill=(100, 100, 100, 80) # Semi-transparent gray
    )
    
    # Apply Gaussian blur to edema layer to make it look realistic and fuzzy
    edema_layer = edema_layer.filter(ImageFilter.GaussianBlur(8))
    
    # Composite the edema layer onto the brain base
    tumor_img.paste(edema_layer, (0, 0), edema_layer)
    
    # Draw the main solid tumor core
    tumor_draw = ImageDraw.Draw(tumor_img)
    tumor_draw.ellipse(
        [tx - 15, ty - 15, tx + 15, ty + 15],
        fill=(180, 180, 180),
        outline=(210, 210, 210),
        width=1
    )
    
    # Draw necrotic inner core of the tumor (slightly darker)
    tumor_draw.ellipse(
        [tx - 6, ty - 6, tx + 6, ty + 6],
        fill=(85, 85, 85)
    )
    
    # Save tumor sample
    tumor_path = os.path.join(folder, "tumor_sample.jpg")
    tumor_img.save(tumor_path, "JPEG")
    print(f"Saved tumor sample: {tumor_path}")

if __name__ == "__main__":
    generate_synthetic_mri()


import os
import cv2
from ultralytics import YOLO

# Current Python file location
BASE_DIR = os.path.dirname(os.path.abspath(__file__))

print("Current folder:", BASE_DIR)

# Find sample.jpg in same folder
image_path = os.path.join(BASE_DIR, "AA.webp")

print("Checking image:", image_path)

# Check image exists
if not os.path.exists(image_path):
    print("ERROR: AA.webp not found!")
    print("Files available:", os.listdir(BASE_DIR))
    exit()

# Load YOLO model
print("Loading YOLO model...")
model = YOLO("yolo26n.pt")

print("Model loaded successfully!")

# Read image
image = cv2.imread(image_path)

if image is None:
    print("Unable to read image!")
    exit()

# Object detection
results = model(image, conf=0.40)

# Draw boxes
annotated_image = results[0].plot()

# Save output
output_path = os.path.join(BASE_DIR, "output.jpg")
cv2.imwrite(output_path, annotated_image)

print("Detection completed!")
print("Output saved:", output_path)

# Show image
cv2.imshow("YOLO Detection", annotated_image)
cv2.waitKey(0)
cv2.destroyAllWindows()

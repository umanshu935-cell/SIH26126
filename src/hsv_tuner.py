import json
import os
from pathlib import Path

import cv2
import numpy as np

from src.config import DATASET_DIR, HSV_CONFIG_PATH

# Authentic RUGD dataset image (configurable via env)
IMAGE_PATH = Path(
    os.environ.get(
        "RUGD_SAMPLE_IMAGE",
        r"C:\Users\shnuv\OneDrive\Desktop\archive\RUGD\1.image\trail-11_01626.png",
    )
)

OUTPUT_PATH = HSV_CONFIG_PATH

# Load image
image = cv2.imread(str(IMAGE_PATH))

if image is None:
    raise FileNotFoundError(f"Image not found: {IMAGE_PATH}")

height, width = image.shape[:2]

# Convert image from BGR to HSV
hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)


def nothing(value):
    pass


# Create controls window
cv2.namedWindow("HSV Controls", cv2.WINDOW_NORMAL)
cv2.resizeWindow("HSV Controls", 500, 400)

controls = [
    ("H Min", 0, 179),
    ("H Max", 179, 179),
    ("S Min", 0, 255),
    ("S Max", 255, 255),
    ("V Min", 0, 255),
    ("V Max", 255, 255),
    ("ROI Top %", 50, 90)
]

for name, default, maximum in controls:
    cv2.createTrackbar(name, "HSV Controls", default, maximum, nothing)

print("HSV Tuner Started")
print("Adjust sliders to detect terrain.")
print("Press S to save settings.")
print("Press Q to quit.")

while True:

    lower = np.array([
        cv2.getTrackbarPos("H Min", "HSV Controls"),
        cv2.getTrackbarPos("S Min", "HSV Controls"),
        cv2.getTrackbarPos("V Min", "HSV Controls")
    ])

    upper = np.array([
        cv2.getTrackbarPos("H Max", "HSV Controls"),
        cv2.getTrackbarPos("S Max", "HSV Controls"),
        cv2.getTrackbarPos("V Max", "HSV Controls")
    ])

    roi_percent = cv2.getTrackbarPos(
        "ROI Top %", "HSV Controls"
    )

    # Detect pixels within the selected HSV range
    mask = cv2.inRange(hsv, lower, upper)

    # Ignore the upper portion of the image
    roi_start = int(height * roi_percent / 100)
    mask[:roi_start, :] = 0

    # Highlight detected regions
    highlighted = image.copy()
    highlighted[mask > 0] = [0, 255, 0]

    overlay = cv2.addWeighted(
        image, 0.65, highlighted, 0.35, 0
    )

    cv2.imshow("Original Image", image)
    cv2.imshow("Detected Regions", mask)
    cv2.imshow("Path Detection Preview", overlay)

    key = cv2.waitKey(30) & 0xFF

    if key == ord("s"):

        config = {
            "hsv_lower": lower.tolist(),
            "hsv_upper": upper.tolist(),
            "roi_top_percent": roi_percent
        }

        OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)

        with open(OUTPUT_PATH, "w") as file:
            json.dump(config, file, indent=4)

        print(f"Settings saved to: {OUTPUT_PATH}")

    elif key == ord("q") or key == 27:
        break

cv2.destroyAllWindows()
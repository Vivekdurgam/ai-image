import sys
import os
import cv2
import numpy as np
import glob

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from backend.app.services.analysis_pipeline import FaceAnalysisPipeline

pipeline = FaceAnalysisPipeline(db=None)

images = glob.glob("test_images/*.jpg")
for path in sorted(images):
    print(f"=== {path} ===")
    try:
        result = pipeline.analyze(path)
        print(f"  Gender: {result.get('gender')}")
        print(f"  Beard: {result.get('beard_style')}")
        print(f"  Face Shape: {result.get('face_shape')}")
    except Exception as e:
        print("Error:", e)
    print()

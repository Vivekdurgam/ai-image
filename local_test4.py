import sys
import os
import cv2
import glob
from pathlib import Path

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from backend.app.services.demographics import DemographicsAnalyzer
from backend.app.services.face_detection import FaceDetector

d = DemographicsAnalyzer()
detector = FaceDetector()

images = glob.glob("test_images/*.jpg")
for path in sorted(images):
    print(f"=== {path} ===")
    img = cv2.imread(path)
    if img is None: continue
    
    detection = detector.detect_primary_face(Path(path), img)
    if not detection: continue
    
    face_crop = detection.crop
    face_box = detection.box
    
    # Run full demographics analyze
    result = d.analyze(
        image_path=Path(path),
        image_bgr=img,
        face_crop_bgr=face_crop,
        face_box=face_box,
        facial_hair_probability=0.18, # hardcode to what we know it is
        jawline="defined jawline",
        face_shape="square",
        quality_factor=1.0,
        accessories={},
        softness_score=0.60 # hardcode to what we know it is
    )
    
    print(f"  Gender returned: {result['gender']} (conf: {result['gender_confidence']})")
    
    # Run full demographics analyze without hardcoding to see the real outputs
    result2 = d.analyze(
        image_path=Path(path),
        image_bgr=img,
        face_crop_bgr=face_crop,
        face_box=face_box,
    )
    
    print(f"  Gender (real): {result2['gender']}")

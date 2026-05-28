import sys
import os
import cv2
import glob
from pathlib import Path

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from backend.app.services.demographics import DemographicsAnalyzer
from backend.app.services.fallback_analysis import FallbackAttributeAnalyzer
from backend.app.services.face_detection import FaceDetector

d = DemographicsAnalyzer()
f = FallbackAttributeAnalyzer()
detector = FaceDetector()

images = glob.glob("test_images/*.jpg")
for path in sorted(images):
    print(f"=== {path} ===")
    img = cv2.imread(path)
    if img is None: continue
    
    detection = detector.detect_primary_face(Path(path), img)
    if not detection: continue
    
    face_crop = detection.crop
    beard_prob = f.facial_hair_probability(face_crop)
    softness = d._facial_softness_score(face_crop)
    beard_man = f.beard_style(face_crop, gender="Man")
    beard_wom = f.beard_style(face_crop, gender="Woman")
    
    print(f"  Beard Prob: {beard_prob:.3f}")
    print(f"  Softness: {softness:.3f}")
    print(f"  Beard Style (Man): {beard_man}")
    print(f"  Beard Style (Woman): {beard_wom}")
    print()

import sys
import os
import cv2
import numpy as np
import glob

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
    if img is None:
        print("Failed to load")
        continue
    
    detection = detector.detect(img)
    if not detection:
        print("No face detected")
        continue
    
    face_crop = detection.crop
    
    beard_prob = f.facial_hair_probability(face_crop)
    softness = d._facial_softness_score(face_crop)
    beard_man = f.beard_style(face_crop, gender="Man")
    beard_wom = f.beard_style(face_crop, gender="Woman")
    
    print(f"  Beard Prob: {beard_prob:.3f}")
    print(f"  Softness: {softness:.3f}")
    print(f"  Beard Style (Man): {beard_man}")
    print(f"  Beard Style (Woman): {beard_wom}")
    
    # FHP internal
    fh, fw = face_crop.shape[:2]
    lower = face_crop[int(fh * 0.62) : int(fh * 0.93), int(fw * 0.28) : int(fw * 0.72)]
    feats = f._facial_hair_features(lower)
    print(f"  Lower region hair score: {feats['hair_score']:.3f}, follicle: {feats['follicle_pattern']}")
    print()

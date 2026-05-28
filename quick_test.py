#!/usr/bin/env python3
import sys, json
from pathlib import Path
sys.path.insert(0, "/home/vivek-swarnasky/Desktop/ai_face_analysis")

from backend.app.services.analysis_pipeline import FaceAnalysisPipeline
from backend.app.db.session import engine
from sqlalchemy.orm import Session

with Session(engine) as db:
    pipeline = FaceAnalysisPipeline(db)
    try:
        res = pipeline.analyze(Path("test_face.jpg"), debug=True)
        d = res.model_dump(exclude_none=True)
        # Print key fields
        for key in ["gender", "gender_confidence", "beard_style", "beard_style_confidence",
                     "eye_color", "eye_color_confidence", "hair_color", "hair_color_confidence",
                     "hairstyle", "hairstyle_confidence", "face_shape", "face_shape_confidence",
                     "eye_shape", "eye_shape_confidence", "skin_tone",
                     "profile_quality_score", "image_quality_score", 
                     "attribute_reliability_score", "embedding_quality_score", "profile_grade"]:
            if key in d:
                val = d[key]
                if isinstance(val, dict):
                    val = json.dumps(val, default=str)
                print(f"  {key}: {val}")
        print("\nSUCCESS!")
    except Exception as e:
        import traceback
        traceback.print_exc()
        print(f"\nFAILED: {e}")

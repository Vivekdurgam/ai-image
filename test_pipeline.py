import sys
from pathlib import Path
sys.path.append("/home/vivek-swarnasky/Desktop/ai_face_analysis")
from backend.app.services.analysis_pipeline import FaceAnalysisPipeline
from backend.app.db.session import engine
from sqlalchemy.orm import Session

def test():
    with Session(engine) as db:
        pipeline = FaceAnalysisPipeline(db)
        image_path = Path("test_img.jpg")
        try:
            res = pipeline.analyze(image_path, debug=True)
            print("Success!")
        except Exception as e:
            import traceback
            traceback.print_exc()

if __name__ == "__main__":
    test()

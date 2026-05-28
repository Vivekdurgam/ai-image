import os
import glob
from pathlib import Path
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker
import sys
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from backend.app.services.analysis_pipeline import FaceAnalysisPipeline

def test_pipeline():
    engine = create_engine("postgresql+psycopg://postgres:postgres@localhost:5432/face_ai")
    SessionLocal = sessionmaker(bind=engine)
    db = SessionLocal()
    pipeline = FaceAnalysisPipeline(db)

    upload_dir = Path("backend/app/uploads")
    files = []
    for ext in ("*.jpg", "*.jpeg", "*.png"):
        files.extend(glob.glob(str(upload_dir / ext)))
    files.sort(key=os.path.getmtime, reverse=True)
    
    for img_path in files[:4]:
        print(f"\n--- {os.path.basename(img_path)} ---")
        try:
            res = pipeline.analyze(Path(img_path))
            print(f"Hairstyle: {res.hairstyle}")
            print(f"Accessories: {res.accessories}")
        except Exception as e:
            print(f"Error: {e}")
    db.close()

if __name__ == "__main__":
    test_pipeline()

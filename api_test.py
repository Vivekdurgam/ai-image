import requests
import os
import json
import glob

api_url = "http://localhost:8000/api/v1/analyze-face"
images = glob.glob("test_images/*.jpg")

for img_path in sorted(images):
    print(f"Testing {img_path}...")
    try:
        with open(img_path, 'rb') as f:
            files = {'file': (os.path.basename(img_path), f, 'image/jpeg')}
            response = requests.post(api_url, files=files, params={'debug': 'true'})
            if response.status_code == 200:
                data = response.json()
                print(f"  Gender: {data.get('gender')} (conf: {data.get('gender_confidence')})")
                print(f"  Beard: {data.get('beard_style')} (conf: {data.get('beard_confidence')})")
                print(f"  Face Shape: {data.get('face_shape')}")
                print(f"  Eye Shape: {data.get('eye_shape')}")
                print(f"  Skin Tone: {data.get('skin_tone')}")
                if 'debug_info' in data:
                    print(f"  FHP: {data['debug_info'].get('facial_hair_probability')}")
                    print(f"  Softness: {data['debug_info'].get('softness_score')}")
            else:
                print(f"  Error: {response.status_code} - {response.text}")
    except Exception as e:
        print(f"  Exception: {e}")
    print("-" * 40)

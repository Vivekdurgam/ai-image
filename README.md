# AI Face Analysis System

FastAPI + React face analysis pipeline with real CV/AI components:

- RetinaFace face detection
- DeepFace visual gender presentation analysis
- MediaPipe FaceMesh landmarks for face, jaw, nose, and eye geometry
- InsightFace / ArcFace 512-dimensional embeddings
- PostgreSQL + pgvector for named actor/actress resemblance search
- Conservative visible-region beard and hairstyle length estimation

## Folder Structure

```text
backend/
  app/
    routers/
    services/
    models/
    utils/
    embeddings/
    uploads/
    db/
frontend/
  src/
```

## Run With Docker

```bash
docker compose up --build
```

Backend Swagger docs:

```text
http://localhost:8000/docs
```

Health check:

```text
http://localhost:8000/api/v1/health
```

## Run Locally

Start PostgreSQL with pgvector:

```bash
docker compose up postgres
```

Install backend dependencies:

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

Run FastAPI:

```bash
uvicorn backend.app.main:app --reload --host 0.0.0.0 --port 8000
```

Run React:

```bash
cd frontend
npm install
npm run dev
```

Open:

```text
http://localhost:5173
```

## Seed Celebrity Embeddings

Add clear, frontal reference photos to category folders:

```text
backend/app/embeddings/celebrities/actors/
backend/app/embeddings/celebrities/actresses/
```

Use filenames as display names, for example:

```text
backend/app/embeddings/celebrities/actors/mahesh_babu.jpg
backend/app/embeddings/celebrities/actresses/samantha_ruth_prabhu.jpg
```

Then run:

```bash
python -m backend.app.embeddings.seed_celebrities
```

The seed command replaces any previous embedding for the same name and category. On upload, the API automatically ranks all registered actors and actresses. Re-run this command after upgrading an older database so old unclassified celebrity rows are replaced with typed rows.

You can also register named celebrity reference photos through the API. This is catalogue setup, not the normal member upload:

```bash
curl -X POST "http://localhost:8000/api/v1/celebrity-references" \
  -F "name=Mahesh Babu" \
  -F "category=actor" \
  -F "file=@/path/to/mahesh_photo.jpg"

curl -X POST "http://localhost:8000/api/v1/celebrity-references" \
  -F "name=Samantha Ruth Prabhu" \
  -F "category=actress" \
  -F "file=@/path/to/samantha_photo.jpg"
```

Register two or more clear photos for each name when possible. Search results combine multiple references and show each actor or actress name once.

Check which named references are available:

```bash
curl "http://localhost:8000/api/v1/celebrity-references"
```

Example:

```json
[
  {"name": "Mahesh Babu", "category": "actor", "reference_images": 3},
  {"name": "Samantha Ruth Prabhu", "category": "actress", "reference_images": 2}
]
```

## Analyze API

Endpoint:

```text
POST /api/v1/analyze-face
```

Multipart form field:

```text
file=<image>
```

Example:

```bash
curl -X POST "http://localhost:8000/api/v1/analyze-face" \
  -F "file=@/path/to/person.jpg"
```

There is no actor/actress input in the form. The API compares the analyzed image with all named actor and actress references automatically.

Response shape:

```json
{
  "gender": "Man",
  "skin_tone": "fair",
  "face_shape": "oval",
  "jawline": "sharp jawline",
  "nose_shape": "pointed nose",
  "eye_color": "brown",
  "eye_shape": "almond",
  "eye_size": "medium",
  "beard_style": "stubble",
  "hairstyle": "short hair",
  "similar_celebrities": [
    {
      "name": "Hrithik Roshan",
      "category": "actor",
      "similarity": 92,
      "raw_cosine_similarity": 0.614,
      "reference_images": 3
    }
  ],
  "embedding_id": 12,
  "detection": {
    "confidence": 0.998,
    "bounding_box": {
      "x1": 80,
      "y1": 40,
      "x2": 340,
      "y2": 390
    }
  }
}
```

## Notes

Face shape is estimated from FaceMesh outline widths and face height; square is now returned only when the lower jaw stays broad on a relatively balanced-length face. Use frontal photos with a neutral pose, visible jawline, and minimal hair occlusion for useful shape output.

Celebrity results are resemblance suggestions, not identity recognition. `raw_cosine_similarity` is the ArcFace model score used to rank results; it is not a literal probability. `similarity` is a display percentage mapped from that score, where weak similarity is near `0` and strong facial resemblance is near `100`. ArcFace comparison needs named reference images: anonymous images sent to `/analyze-face` are test/member photos and do not create actor or actress names. Register reference photos through `/celebrity-references` or add them to the `actors/` and `actresses/` folders followed by the seed command. Use several high-quality, consented reference images per actor or actress for more stable rankings. Hairstyle reports conservative visible hair length and works best when hair is clearly visible. A front-facing, evenly lit, neutral-expression photo is required before detailed face geometry or skin-tone labels are returned.

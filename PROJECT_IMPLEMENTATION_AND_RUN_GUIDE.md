# AI Face Analysis - Implementation And Run Guide

This file explains how the project is implemented, which technologies are used, how the analysis logic works, and how to run the same project on another laptop.

## 1. Project Purpose

The project analyzes a human face image and returns visible face attributes:

- Gender presentation
- Skin tone
- Face shape
- Jawline
- Nose shape
- Eye color
- Eye shape
- Eye size
- Beard style
- Hairstyle
- Similar registered actor or actress references

Important: face analysis is not always exact. Lighting, camera angle, blur, filters, beard coverage, makeup, image compression, and missing landmarks can affect results. The implementation therefore uses reliability checks and returns notes when details are estimated.

## 2. Simple Explanation For A New User

This project is not one single model. It is a full web application that connects multiple parts:

```text
React frontend
  -> FastAPI backend
  -> image processing and AI model services
  -> PostgreSQL database with pgvector
  -> JSON result back to frontend
```

Each technology has a specific job:

- React shows the upload screen and result screen.
- FastAPI receives the image and returns the final JSON response.
- RetinaFace finds the face in the image.
- MediaPipe FaceMesh finds detailed face landmark points.
- DeepFace predicts visual gender presentation.
- OpenCV and NumPy calculate color, beard, and hair features from image pixels.
- InsightFace creates a face embedding for similarity search.
- PostgreSQL stores uploaded face vectors and registered celebrity vectors.
- pgvector searches for similar face embeddings.

So when a user uploads one image, the system does not just "guess" everything from one model. It breaks the image into smaller problems and uses the best tool for each problem.

## 3. Is This A Model Or A Software Project?

It is both:

- It is a software project because it has a frontend, backend, API, database, tests, Docker setup, and documentation.
- It uses AI models and computer vision libraries inside the backend.

Definitions:

| Name | Type | Meaning In This Project |
| --- | --- | --- |
| FastAPI | Backend framework | Creates API endpoints like `/api/v1/analyze-face` |
| React | Frontend framework | Builds the browser user interface |
| RetinaFace | AI face detection model/library | Detects where the face is located |
| MediaPipe FaceMesh | AI landmark model/library | Gives face landmark points for geometry |
| DeepFace | AI wrapper/library | Runs gender presentation analysis |
| InsightFace | AI face recognition/embedding model/library | Converts face into a numeric vector |
| OpenCV | Computer vision library | Reads images and analyzes pixels |
| NumPy | Numeric library | Performs fast array and pixel calculations |
| PostgreSQL | Database | Stores face embeddings and metadata |
| pgvector | PostgreSQL extension | Allows similarity search on vectors |
| Docker | Deployment tool | Runs backend and database consistently on another laptop |

## 4. Why These Technologies Were Used

### FastAPI

Used because it is fast, clean, and easy to expose image analysis through an API. It supports file uploads, automatic Swagger docs, and structured response models.

### React With Vite

Used because the frontend only needs a simple, fast upload-and-result interface. Vite starts quickly and React keeps the UI easy to update when results arrive.

### RetinaFace

Used because face detection should happen before any detailed analysis. The backend must first find the face box, crop it, and then send the face crop to other services. RetinaFace is stronger than basic Haar cascade detection, especially for real-world portraits.

### MediaPipe FaceMesh

Used because face shape, jawline, nose shape, eye shape, and eye size require exact landmark points. A normal image classifier cannot measure these details logically. FaceMesh provides hundreds of points around the eyes, nose, jaw, forehead, and face outline.

### DeepFace

Used because it provides a ready gender-presentation analysis interface. It avoids training a custom model from scratch and keeps the project simpler.

### OpenCV And NumPy

Used because skin tone, eye color, beard, and hair analysis need pixel-level logic. OpenCV handles image color spaces such as BGR, RGB, HSV, LAB, and YCrCb. NumPy makes the pixel calculations fast.

### InsightFace

Used because actor/actress similarity is not the same as simple image matching. InsightFace creates a face embedding, which is a 512-number representation of the face. Similar faces have closer vectors.

### PostgreSQL With pgvector

Used because similarity search needs vector comparison. pgvector lets PostgreSQL store and search face embeddings directly, so the project does not need a separate vector database.

### Docker

Used because AI dependencies can be difficult to install on different laptops. Docker makes the backend and database run in a predictable environment.

## 5. Technology Stack

### Backend

- Python 3.11
- FastAPI for REST API
- Uvicorn as the ASGI server
- OpenCV for image processing and color analysis
- NumPy for pixel calculations
- RetinaFace for face detection
- MediaPipe FaceMesh for facial landmarks
- DeepFace for gender presentation analysis
- InsightFace / ArcFace for face embeddings
- SQLAlchemy for database access
- PostgreSQL with pgvector for face vector similarity search

### Frontend

- React
- Vite
- lucide-react icons
- CSS in `frontend/src/styles.css`

### Database

- PostgreSQL
- pgvector extension
- Main table: `face_embeddings`
- Embedding size: 512 dimensions

## 6. Main Folder Structure

```text
backend/
  app/
    main.py
    config.py
    routers/
      analysis.py
      health.py
    services/
      analysis_pipeline.py
      face_detection.py
      landmarks.py
      demographics.py
      geometry_analysis.py
      color_analysis.py
      fallback_analysis.py
      embeddings.py
      model_registry.py
    db/
      session.py
      tables.py
      vector_store.py
    models/
      schemas.py
    uploads/
frontend/
  src/
    App.jsx
    styles.css
docker-compose.yml
backend/requirements.txt
```

## 7. Exact Step-By-Step Runtime Flow

This is what happens logically when the project runs.

### Step 1: User Opens Frontend

The user opens:

```text
http://localhost:5173
```

React loads `frontend/src/App.jsx`. The page shows:

- Choose image button
- Analyze button
- Preview area
- Result grid
- Raw JSON result

### Step 2: User Selects Image

The browser stores the selected image in frontend state. It also creates a local preview URL so the user can see the uploaded image before analysis.

### Step 3: User Clicks Analyze

The frontend creates a `FormData` object:

```javascript
const body = new FormData();
body.append("file", file);
```

Then it sends a POST request:

```text
POST http://localhost:8000/api/v1/analyze-face
```

### Step 4: FastAPI Receives Image

FastAPI route:

```text
backend/app/routers/analysis.py
```

The route checks:

- File exists
- File content type starts with `image/`

If it is not an image, the API returns:

```text
Upload a valid image file.
```

### Step 5: Image Is Saved

The backend stores the uploaded image in:

```text
backend/app/uploads/
```

This gives the backend a real file path for libraries that need file input.

### Step 6: Pipeline Starts

Main pipeline:

```text
backend/app/services/analysis_pipeline.py
```

The pipeline coordinates every model and service. It is the main brain of the backend flow.

### Step 7: Face Detection

File:

```text
backend/app/services/face_detection.py
```

RetinaFace detects the primary face. The result is:

- Face crop
- Bounding box
- Detection confidence

If RetinaFace fails, the code tries OpenCV Haar cascade as a fallback. If no face is found, the API returns an error.

### Step 8: Face Landmarks

File:

```text
backend/app/services/landmarks.py
```

MediaPipe FaceMesh reads the face crop and returns landmark points. These points are used for:

- Face width
- Face height
- Jaw width
- Chin width
- Nose width
- Nose length
- Eye width
- Eye height
- Iris location

### Step 9: Demographics

File:

```text
backend/app/services/demographics.py
```

DeepFace predicts dominant gender presentation. The project returns this value as `gender`.

### Step 10: Geometry Analysis

File:

```text
backend/app/services/geometry_analysis.py
```

The code measures landmark ratios and returns:

- `face_shape`
- `jawline`
- `nose_shape`
- `eye_shape`
- `eye_size`

It first checks face angle:

- Good frontal face: return normal geometry result.
- Mildly angled face: return estimated geometry result with an analysis note.
- Strongly angled face: return Unknown for geometry fields.

### Step 11: Color Analysis

File:

```text
backend/app/services/color_analysis.py
```

Skin tone:

- Samples face skin pixels.
- Converts pixels to LAB color space.
- Uses lightness thresholds.

Eye color:

- Uses iris landmarks.
- Samples iris pixels.
- Uses median RGB color.

### Step 12: Beard And Hair Analysis

File:

```text
backend/app/services/fallback_analysis.py
```

Beard:

- Looks at lower face.
- Measures dark pixels and texture.

Hair:

- Looks above the face box and on both sides.
- Measures dark hair-like pixel regions.

### Step 13: Face Embedding

File:

```text
backend/app/services/embeddings.py
```

InsightFace converts the face into a 512-number vector. This vector represents the face numerically.

### Step 14: Similarity Search

File:

```text
backend/app/db/vector_store.py
```

PostgreSQL and pgvector compare the uploaded face vector with stored actor/actress vectors. The API returns the closest registered references.

### Step 15: Response Is Returned

The backend creates a `FaceAnalysisResponse` object and returns JSON to the frontend.

### Step 16: Frontend Displays Result

React receives the JSON and displays each field:

- Gender
- Skin Tone
- Face Shape
- Jawline
- Nose Shape
- Eye Color
- Eye Shape
- Eye Size
- Beard
- Hairstyle

If a field is missing, the UI displays:

```text
Unknown
```

## 8. Backend Request Flow

Main endpoint:

```text
POST /api/v1/analyze-face
```

The frontend sends an uploaded image file to this endpoint. The backend runs this flow:

1. Save the uploaded image.
2. Read the image with OpenCV.
3. Detect the primary face using RetinaFace.
4. Crop the detected face.
5. Extract FaceMesh landmarks using MediaPipe.
6. Analyze gender presentation using DeepFace.
7. Analyze face geometry using landmark distances.
8. Analyze skin tone and eye color using pixel samples.
9. Analyze beard and hairstyle with visible-region OpenCV heuristics.
10. Generate InsightFace embedding.
11. Search registered celebrity embeddings with pgvector.
12. Return a structured JSON response to the frontend.

The orchestration code is in:

```text
backend/app/services/analysis_pipeline.py
```

## 9. Field Logic

### Gender

File:

```text
backend/app/services/demographics.py
```

Implementation:

- Uses DeepFace with `actions=["gender"]`.
- Returns DeepFace `dominant_gender`, for example `Man` or `Woman`.

Reliability:

- This is visual gender presentation, not identity or biology.
- It can be wrong for unusual lighting, occlusion, styling, or model bias.

### Skin Tone

File:

```text
backend/app/services/color_analysis.py
```

Implementation:

- Samples skin-like regions from face landmarks when landmarks are available.
- Falls back to forehead and cheek regions when landmark samples are missing.
- Converts pixels to LAB color space.
- Uses the 65th percentile of LAB lightness.
- Labels:
  - `fair`
  - `wheatish`
  - `medium`
  - `dark`

Reliability:

- Strongly affected by lighting, shadows, editing, and camera exposure.

### Eye Color

File:

```text
backend/app/services/color_analysis.py
```

Implementation:

- Requires refined MediaPipe iris landmarks.
- Samples iris landmark regions.
- Converts BGR pixels to RGB.
- Uses median RGB values.
- Labels:
  - `dark brown`
  - `blue`
  - `green`
  - `hazel`
  - `brown`

Reliability:

- Needs clear, high-resolution eyes.
- Reflections, shadows, low resolution, or colored lighting can cause mistakes.

### Face Shape, Jawline, Nose Shape, Eye Shape, Eye Size

File:

```text
backend/app/services/geometry_analysis.py
```

Implementation:

- Uses MediaPipe FaceMesh landmarks.
- Computes normalized distances between key face points.
- Uses ratios such as:
  - face height / face width
  - jaw width / cheek width
  - chin width / jaw width
  - nose width / nose length
  - eye width / eye height
  - eye width / face width

Labels:

- Face shape: `long`, `square`, `diamond`, `heart`, `round`, `oval`
- Jawline: `broad jawline`, `sharp jawline`, `soft jawline`
- Nose shape: `broad nose`, `pointed nose`, `sharp nose`, `round nose`
- Eye shape: `almond`, `round`, `hooded`
- Eye size: `large`, `medium`, `small`

Reliability logic:

- If there are fewer than 468 landmarks, geometry is not reported.
- If the face is strongly turned, geometry is not reported.
- If the face is mildly angled, geometry is returned as an estimate and the API includes an `analysis_notes` warning.
- If the face is front-facing enough, geometry is returned without the angle warning.

This avoids fake certainty for bad images while still allowing useful estimates for normal portrait photos.

### Beard Style

File:

```text
backend/app/services/fallback_analysis.py
```

Implementation:

- Analyzes the lower face region.
- Converts lower face to HSV.
- Measures dark pixel ratio and texture variance.
- Labels:
  - `clean shave`
  - `stubble`
  - `french beard`
  - `full beard`
  - `heavy beard`

Extra rule:

- If DeepFace returns woman/female, the pipeline forces beard style to `no beard`.

Reliability:

- Dark shadows, masks, microphones, collars, or low image quality can affect the result.

### Hairstyle

File:

```text
backend/app/services/fallback_analysis.py
```

Implementation:

- Looks at the top head region above the detected face box.
- Checks dark hair-like pixels.
- Checks both side regions to detect long hair.
- Labels:
  - `bald`
  - `buzz cut`
  - `short hair`
  - `long hair`

Reliability:

- Works best when hair is visible.
- Hats, cropped images, shadows, and dark backgrounds can affect the label.

### Similar Celebrity

Files:

```text
backend/app/services/embeddings.py
backend/app/db/vector_store.py
backend/app/embeddings/seed_celebrities.py
```

Implementation:

- InsightFace creates a 512-dimensional face embedding.
- Registered actor/actress reference images are stored in PostgreSQL with pgvector.
- The API compares the uploaded face embedding against registered references.
- Results are resemblance suggestions, not identity confirmation.

## 10. API Response Example

Example response:

```json
{
  "gender": "Man",
  "skin_tone": "fair",
  "face_shape": "round",
  "jawline": "soft jawline",
  "nose_shape": "broad nose",
  "eye_color": "hazel",
  "eye_shape": "almond",
  "eye_size": "medium",
  "beard_style": "full beard",
  "hairstyle": "short hair",
  "similar_celebrities": [],
  "similarity_message": "No named actors or actresses are registered for comparison yet. Add celebrity reference photos first.",
  "analysis_notes": [
    "Face shape, jawline, nose shape, eye shape, and eye size were estimated from a mildly angled face. Use a straight front-facing neutral photo for the most dependable measurements."
  ],
  "detection": {
    "confidence": 0.9996,
    "bounding_box": {
      "x1": 175,
      "y1": 203,
      "x2": 453,
      "y2": 564
    }
  }
}
```

## 11. How To Run On Another Laptop - Docker Method

This is the recommended method because it avoids most Python dependency problems.

### Requirements

- Git
- Docker
- Docker Compose
- Node.js 20 or newer for frontend

### Steps

1. Copy or clone the project to the other laptop.

2. Open a terminal in the project root:

```bash
cd ai_face_analysis
```

3. Start backend and database:

```bash
docker compose up --build
```

4. Backend will run at:

```text
http://localhost:8000
```

5. Swagger API docs:

```text
http://localhost:8000/docs
```

6. Open a second terminal and start the frontend:

```bash
cd frontend
npm install
npm run dev
```

7. Open the frontend:

```text
http://localhost:5173
```

## 12. How To Run On Another Laptop - Manual Local Method

Use this if you do not want to run the backend in Docker.

### Requirements

- Python 3.11 recommended
- Node.js 20 or newer
- PostgreSQL with pgvector
- Build tools required by OpenCV, MediaPipe, InsightFace, and DeepFace

### Database

If using the Postgres container only:

```bash
docker compose up postgres
```

The database is exposed to the host at:

```text
localhost:5433
```

For local backend outside Docker, set:

```bash
export DATABASE_URL="postgresql+psycopg://postgres:postgres@localhost:5433/face_ai"
```

If using your own local PostgreSQL on port `5432`, create the `face_ai` database and enable pgvector using `backend/init.sql`.

### Backend

```bash
python3.11 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
export DATABASE_URL="postgresql+psycopg://postgres:postgres@localhost:5433/face_ai"
uvicorn backend.app.main:app --reload --host 0.0.0.0 --port 8000
```

On Windows PowerShell:

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
$env:DATABASE_URL="postgresql+psycopg://postgres:postgres@localhost:5433/face_ai"
uvicorn backend.app.main:app --reload --host 0.0.0.0 --port 8000
```

### Frontend

```bash
cd frontend
npm install
npm run dev
```

Open:

```text
http://localhost:5173
```

## 13. Environment Variables

Example file:

```text
.env.example
```

Common values:

```text
DATABASE_URL=postgresql+psycopg://postgres:postgres@localhost:5433/face_ai
CORS_ORIGINS=["http://localhost:5173","http://localhost:3000"]
INSIGHTFACE_PROVIDER=CPUExecutionProvider
INSIGHTFACE_CTX_ID=-1
STORE_UNKNOWN_FACES=true
```

Notes:

- The backend loads `.env` automatically through `python-dotenv`.
- `.env.example` is the template for another laptop.
- `.env` is local machine configuration and is ignored by git.
- Inside Docker backend, the database URL is `postgres:5432`.
- From the host laptop, Docker exposes Postgres as `localhost:5433`.
- `STORE_UNKNOWN_FACES=true` stores uploaded face embeddings in the database.

## 14. Register Actor Or Actress References

The app can compare uploaded faces with registered actor/actress images.

Option 1: API upload

```bash
curl -X POST "http://localhost:8000/api/v1/celebrity-references" \
  -F "name=Vijay" \
  -F "category=actor" \
  -F "file=@/path/to/vijay.jpg"
```

Option 2: Folder seeding

Place actor images here:

```text
backend/app/embeddings/celebrities/actors/
```

Place actress images here:

```text
backend/app/embeddings/celebrities/actresses/
```

Then run:

```bash
python -m backend.app.embeddings.seed_celebrities
```

Use multiple clear frontal reference photos per person for better similarity ranking.

## 15. Test And Verify

Run backend tests after installing dependencies:

```bash
python -m unittest discover -s backend/tests
```

Or, if pytest is installed:

```bash
python -m pytest backend/tests
```

Manual API test:

```bash
curl -X POST "http://localhost:8000/api/v1/analyze-face" \
  -F "file=@/path/to/person.jpg;type=image/jpeg"
```

For WebP:

```bash
curl -X POST "http://localhost:8000/api/v1/analyze-face" \
  -F "file=@/path/to/person.webp;type=image/webp"
```

## 16. Accuracy And Safety Logic

The project is designed to reduce misinformation:

- It returns `Unknown` when required landmarks are missing.
- It returns analysis notes when geometry is only estimated.
- It avoids reporting detailed geometry for strongly turned faces.
- It treats celebrity matching as resemblance, not identity confirmation.
- It uses conservative labels for beard and hairstyle.

No image analysis model is perfect for every image. For best results, use:

- Front-facing face
- Neutral expression
- Clear eyes
- Even lighting
- No heavy filters
- No sunglasses or mask
- Full face and hair visible
- Good image resolution

## 17. Common Problems

### Backend says "Upload a valid image file"

The uploaded file must have an image MIME type. In curl, add `type=image/jpeg`, `type=image/png`, or `type=image/webp`.

### Backend cannot connect to database

Check whether backend is running inside Docker or directly on the laptop.

- Docker backend uses `postgres:5432`.
- Local backend uses `localhost:5433` when using the Docker Postgres service.

### Python dependency errors

Use Python 3.11 and reinstall:

```bash
pip install -r requirements.txt
```

The Docker method is usually easier because dependencies are installed inside the backend image.

### Face geometry returns Unknown

This happens when:

- MediaPipe landmarks are missing
- The face is strongly turned
- The image is cropped too tightly
- The face is blurry or hidden

Use a clear, straight, front-facing photo for best results.

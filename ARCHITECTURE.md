# Production-Grade Matrimony AI Facial Intelligence Engine

This document outlines the architecture for a highly accurate, reasoning-based facial attribute analysis system designed for a **USA Matrimony Platform**. It is built for scalability, multi-ethnicity support, and semantic vector search.

---

## 1. COMPLETE ARCHITECTURE PIPELINE

1. **Robust Face Detection**: RetinaFace / SCRFD
2. **Advanced Preprocessing**: Alignment, CLAHE, Illumination normalization
3. **Landmark Extraction**: MediaPipe FaceMesh / 3DMM
4. **Attribute Engines (Probabilistic)**: Geometry, Skin Tone, Eyes, Hairstyle, Accessories, Expression, Facial Hair
5. **Confidence Calibration**: Isotonic Regression / Temperature Scaling
6. **Embeddings & Semantic Search**: ArcFace embeddings into PostgreSQL (pgvector)
7. **JSON Output**: Probabilistic distributions rather than rigid labels.

---

## 2. RECOMMENDED MODELS & DATASETS

- **Face Detection**: `SCRFD` (Fast, handles small/occluded faces).
- **Landmarks**: `MediaPipe FaceMesh` (478 points, robust to expressions).
- **Embeddings**: `ArcFace (ResNet-100)` for deep identity features.
- **Semantic Attributes**: Custom EfficientNetV2 heads.
- **Datasets**: 
  - *Skin Tone*: FairFace, FIT (Facial Image Tone)
  - *Demographics*: CelebA-HQ, UTKFace (augmented for ethnic diversity)
  - *Hair/Beard*: Custom annotated datasets prioritizing high-texture regions.

---

## 3. FOLDER STRUCTURE & FASTAPI INTEGRATION

```text
ai_face_analysis/
├── backend/
│   ├── app/
│   │   ├── main.py                 # FastAPI entrypoint
│   │   ├── api/                    # Routers & Endpoints
│   │   ├── core/                   # Config, logging
│   │   ├── db/                     # pgvector connection & FAISS logic
│   │   ├── models/                 # Pydantic schemas (Probabilistic Outputs)
│   │   └── services/               # Modular AI Pipelines
│   │       ├── preprocessor.py     # CLAHE, Gamma, White Balance
│   │       ├── detector.py         # SCRFD wrappers
│   │       ├── geometry.py         # Landmark-ratio calculators
│   │       ├── skin_tone.py        # LAB/HSV color space clustering
│   │       ├── accessories.py      # Transparent glasses, jewelry
│   │       └── embeddings.py       # ArcFace feature extraction
├── docker-compose.yml              # DB (pgvector) + API containers
├── requirements.txt
└── README.md
```

---

## 4. ADVANCED PREPROCESSING PIPELINE

Before any attribute analysis, the image passes through:
1. **Face Alignment**: Using eye centers to rotate the face to 0° roll.
2. **Illumination Normalization**: 
   - Apply Gray World assumption for white balancing.
   - Apply CLAHE (Contrast Limited Adaptive Histogram Equalization) on the L-channel of LAB space to equalize harsh sunlight and deep shadows.
3. **Skin Masking**: Remove background pixels using YCrCb bounds to prevent background colors from influencing skin tone or hair analysis.

---

## 5. PROBABILISTIC ATTRIBUTE ENGINES

Instead of returning rigid labels, classifiers return a probability distribution.

### Geometry (Face Shape, Jawline)
Calculated purely from landmark ratios (e.g., Forehead-to-Cheek, Jaw-to-Height).
```json
"face_shape": { "oval": 0.58, "round": 0.27, "heart": 0.10, "square": 0.05 }
```

### Skin Tone (Illumination Independent)
Samples only from cheeks/jaw. Normalizes lighting.
```json
"skin_tone": { "light_medium": 0.71, "medium": 0.25, "light": 0.04 }
```

### Hairstyle
Evaluates length, curliness, and arrangement.
```json
"hairstyle_texture": { "curly": 0.84, "wavy": 0.12, "coily": 0.04 }
```

### Accessories & Expressions
```json
"accessories": { "transparent_glasses": 0.92, "earrings": 0.88, "headband": 0.12 }
"expression": { "smile": 0.88, "neutral": 0.10, "surprised": 0.02 }
```

---

## 6. CONFIDENCE CALIBRATION STRATEGY

Raw softmax probabilities are fundamentally overconfident. 
- **Method**: Apply **Temperature Scaling** or **Isotonic Regression** to all classifier logits before generating the final JSON. 
- **Quality Penalty**: Multiply the calibrated probability by a Quality Factor (derived from blur, yaw, and lighting scores).

---

## 7. EMBEDDINGS & SEMANTIC VECTOR SEARCH

This system is built for intelligent matrimony matchmaking. 

**Database**: PostgreSQL with `pgvector` extension.
**Vector Size**: 512-d (ArcFace).

**Hybrid Search Approach**:
When a user searches for `"fair handsome man with oval face"`:
1. **Metadata Filter**: SQL `WHERE gender = 'male' AND skin_tone->>'light_medium' > 0.5`
2. **Vector Similarity**: `<->` operator in pgvector to sort by aesthetic or facial similarity.
3. **Ranker**: Combine vector distance and probabilistic attribute scores for final ranking.

---

## 8. REAL-WORLD ROBUSTNESS

- **Transparent Glasses**: Uses dedicated edge-detection on the bridge and lens borders. If detected, eye-shape is marked uncertain, but the pipeline continues.
- **Smile-Aware Correction**: When a smile is detected (>0.7), the system reduces the cheekbone width ratio in the geometry engine to prevent false "round" face classifications.
- **Low-Light / Mobile Photos**: Deep noise reduction and Gamma correction applied to the facial crop before processing texture attributes like beard density.

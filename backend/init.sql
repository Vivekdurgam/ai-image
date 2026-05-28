CREATE EXTENSION IF NOT EXISTS vector;

CREATE TABLE IF NOT EXISTS face_embeddings (
    id SERIAL PRIMARY KEY,
    subject_name VARCHAR(255),
    celebrity_category VARCHAR(16),
    image_path VARCHAR(1024),
    source VARCHAR(50) NOT NULL DEFAULT 'upload',
    detection_confidence DOUBLE PRECISION,
    embedding vector(512) NOT NULL,
    created_at TIMESTAMPTZ NOT NULL DEFAULT now()
);

CREATE INDEX IF NOT EXISTS idx_face_embeddings_source ON face_embeddings (source);
CREATE INDEX IF NOT EXISTS idx_face_embeddings_subject ON face_embeddings (subject_name);
CREATE INDEX IF NOT EXISTS idx_face_embeddings_celebrity_category ON face_embeddings (celebrity_category);
CREATE INDEX IF NOT EXISTS idx_face_embeddings_vector ON face_embeddings USING ivfflat (embedding vector_cosine_ops) WITH (lists = 100);

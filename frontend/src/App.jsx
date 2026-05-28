import { Upload, ImageUp, Loader2 } from "lucide-react";
import React, { useMemo, useState } from "react";
import { createRoot } from "react-dom/client";
import "./styles.css";

const API_URL = import.meta.env.VITE_API_URL ?? "http://localhost:8000/api/v1/analyze-face";

function App() {
  const [file, setFile] = useState(null);
  const [preview, setPreview] = useState("");
  const [result, setResult] = useState(null);
  const [error, setError] = useState("");
  const [loading, setLoading] = useState(false);

  const rows = useMemo(() => {
    if (!result) return [];
    
    const formatValue = (val) => {
      if (val === null || val === undefined) return "Unknown";
      
      if (typeof val === "object" && !Array.isArray(val)) {
        const entries = Object.entries(val);
        if (entries.length === 0) return "Unknown";
        
        // Sort descending and take the top label
        const dominant = entries.sort((a, b) => b[1] - a[1])[0][0];
        
        // Format: replace underscores and capitalize
        return dominant.split("_").map(w => w.charAt(0).toUpperCase() + w.slice(1)).join(" ");
      }
      
      const strVal = String(val);
      // Clean raw probability dumps: "fair (0.32), light (0.1)" -> "fair"
      const cleanVal = strVal.split(/[\(\,]/)[0].trim();
      return cleanVal.split(/[_ ]/).map(w => w.charAt(0).toUpperCase() + w.slice(1)).join(" ");
    };

    return [
      ["Gender", formatValue(result.gender)],
      ["Skin Tone", formatValue(result.skin_tone)],
      ["Face Shape", formatValue(result.face_shape)],
      ["Jawline", formatValue(result.jawline)],
      ["Nose Shape", formatValue(result.nose_shape)],
      ["Eye Color", formatValue(result.eye_color)],
      ["Eye Shape", formatValue(result.eye_shape)],
      ["Eye Size", formatValue(result.eye_size)],
      ["Beard", formatValue(result.beard_style)],
      ["Hairstyle", formatValue(result.hairstyle)],
      ["Hair Color", formatValue(result.hair_color)],
      ["Profile Grade", result.profile_grade ? `${result.profile_grade} (Score: ${result.profile_quality_score})` : null],
    ].filter(row => row[1] !== null && row[1] !== "Unknown");
  }, [result]);

  function onFileChange(event) {
    const nextFile = event.target.files?.[0];
    setFile(nextFile ?? null);
    setResult(null);
    setError("");
    setPreview(nextFile ? URL.createObjectURL(nextFile) : "");
  }

  async function analyze() {
    if (!file) return;
    setLoading(true);
    setError("");
    const body = new FormData();
    body.append("file", file);

    try {
      const isDebug = window.location.search.includes("debug=true");
      const url = isDebug ? `${API_URL}?debug=true` : API_URL;
      const response = await fetch(url, { method: "POST", body });
      const data = await response.json();
      if (!response.ok) throw new Error(data.detail ?? "Analysis failed");
      setResult(data);
    } catch (err) {
      setError(err.message);
    } finally {
      setLoading(false);
    }
  }

  return (
    <main className="shell">
      <header className="header">
        <h1>AI Face Analysis</h1>
        <span>Backend: {API_URL}</span>
      </header>
      <section className="workspace">
        <div className="uploadPanel">
          <div className="toolbar">
            <label className="iconButton" title="Choose image">
              <ImageUp size={18} />
              <span>Choose Image</span>
              <input type="file" accept="image/*" onChange={onFileChange} />
            </label>
            <button className="primaryButton" onClick={analyze} disabled={!file || loading}>
              {loading ? <Loader2 className="spin" size={18} /> : <Upload size={18} />}
              Analyze
            </button>
          </div>
          <div className="preview">
            {preview ? <img src={preview} alt="Uploaded preview" /> : <span>Select a face image</span>}
          </div>
          {error && <p className="error">{error}</p>}
        </div>

        <div className="results">
          {!result && <div className="emptyState">Analysis JSON will appear here after upload.</div>}
          <div className="resultGrid">
            {rows.map(([label, value]) => (
              <div className="metric" key={label}>
                <span>{label}</span>
                <strong>{value ?? "Unknown"}</strong>
              </div>
            ))}
          </div>

          {result?.similar_celebrities?.length > 0 && (
            <section className="celebrities">
              <h2>Similar actors and actresses</h2>
              {result.similar_celebrities.map((item) => (
                <div className="celebrity" key={`${item.category}-${item.name}`}>
                  <div>
                    <span>{item.name}</span>
                    <small>{item.category} | {item.reference_images} reference image{item.reference_images === 1 ? "" : "s"}</small>
                  </div>
                  <strong>{item.similarity}% resemblance</strong>
                </div>
              ))}
            </section>
          )}
          {result && result.similar_celebrities?.length === 0 && (
            <p className="matchEmpty">{result.similarity_message}</p>
          )}
          {result?.analysis_notes?.map((note) => (
            <p className="matchEmpty" key={note}>{note}</p>
          ))}

          {result && (
            <details style={{ marginTop: '2rem', padding: '1rem', background: 'rgba(0,0,0,0.2)', borderRadius: '8px' }}>
              <summary style={{ cursor: 'pointer', fontWeight: 'bold', color: '#888' }}>View Raw Analysis Data</summary>
              <pre style={{ marginTop: '1rem' }}>{JSON.stringify(result, null, 2)}</pre>
            </details>
          )}
        </div>
      </section>
    </main>
  );
}

createRoot(document.getElementById("root")).render(<App />);

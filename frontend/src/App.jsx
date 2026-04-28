import { useEffect, useMemo, useState } from "react";

const API_BASE_URL = import.meta.env.VITE_API_BASE_URL || "http://127.0.0.1:8000";

function App() {
  const [imageFile, setImageFile] = useState(null);
  const [inputMode, setInputMode] = useState("");
  const [manualText, setManualText] = useState("");
  const [result, setResult] = useState(null);
  const [error, setError] = useState("");
  const [loading, setLoading] = useState(false);

  const previewUrl = useMemo(() => {
    if (!imageFile) return "";
    return URL.createObjectURL(imageFile);
  }, [imageFile]);

  useEffect(() => {
    return () => {
      if (previewUrl) {
        URL.revokeObjectURL(previewUrl);
      }
    };
  }, [previewUrl]);

  const updateImage = (file, mode) => {
    setResult(null);
    setError("");

    if (!file) {
      setImageFile(null);
      setInputMode("");
      return;
    }

    if (!file.type.startsWith("image/")) {
      setError("Please choose or paste a valid image file.");
      setImageFile(null);
      setInputMode("");
      return;
    }

    setImageFile(file);
    setInputMode(mode);
  };

  const handleFileChange = (event) => {
    const file = event.target.files?.[0];
    updateImage(file, "upload");
  };

  const readImageFromClipboard = (event) => {
    const items = event.clipboardData?.items || [];
    for (const item of items) {
      if (item.type.startsWith("image/")) {
        const pastedFile = item.getAsFile();
        if (pastedFile) {
          updateImage(pastedFile, "paste");
          return true;
        }
      }
    }
    return false;
  };

  const handlePasteIntoZone = (event) => {
    const hasImage = readImageFromClipboard(event);
    if (hasImage) {
      event.preventDefault();
    }
  };

  useEffect(() => {
    const handleWindowPaste = (event) => {
      readImageFromClipboard(event);
    };

    window.addEventListener("paste", handleWindowPaste);
    return () => window.removeEventListener("paste", handleWindowPaste);
  }, []);

  const handlePredict = async () => {
    if (!imageFile) {
      setError("Upload a meme image first.");
      return;
    }

    setLoading(true);
    setError("");
    setResult(null);

    const formData = new FormData();
    formData.append("image", imageFile);
    formData.append("text_override", manualText);

    try {
      const response = await fetch(`${API_BASE_URL}/predict`, {
        method: "POST",
        body: formData,
      });

      const payload = await response.json();
      if (!response.ok) {
        throw new Error(payload.detail || "Prediction failed.");
      }

      setResult(payload);
    } catch (err) {
      setError(err.message || "Something went wrong.");
    } finally {
      setLoading(false);
    }
  };

  return (
    <div className="page-shell">
      <div className="bg-mesh" />
      <main className="app-card">
        <header>
          <p className="eyebrow">Multimodal Safety Classifier</p>
          <h1>Hateful Meme Detection</h1>
          <p className="subtitle">
            Upload one image only. OCR auto-reads text from the meme and sends both image plus text to your model.
          </p>
        </header>

        <section className="uploader-grid">
          <label className="drop-zone">
            <input type="file" accept="image/*" onChange={handleFileChange} />
            <span>{imageFile ? imageFile.name : "Choose Meme Image"}</span>
            <small>Upload from files</small>
          </label>

          <div className="preview-zone" onPaste={handlePasteIntoZone} tabIndex={0}>
            {previewUrl ? (
              <img src={previewUrl} alt="Uploaded meme preview" />
            ) : (
              <p>No image selected. Paste an image here with Cmd/Ctrl+V.</p>
            )}
          </div>
        </section>

        <p className="paste-note">
          Tip: Copy an image from anywhere and press Cmd/Ctrl+V. Current source: {inputMode || "none"}.
        </p>

        <section className="text-panel">
          <label htmlFor="manualText">Optional text override</label>
          <textarea
            id="manualText"
            rows={3}
            value={manualText}
            onChange={(e) => setManualText(e.target.value)}
            placeholder="Leave empty to use OCR extracted text"
          />
          <button onClick={handlePredict} disabled={loading}>
            {loading ? "Analyzing..." : "Run Prediction"}
          </button>
        </section>

        {error && <p className="error-box">{error}</p>}

        {result && (
          <section className="result-card">
            <h2>{result.label}</h2>
            <div className="metrics">
              <article>
                <span>Hateful Probability</span>
                <strong>{(result.hateful_probability * 100).toFixed(2)}%</strong>
              </article>
              <article>
                <span>Non-Hateful Probability</span>
                <strong>{(result.non_hateful_probability * 100).toFixed(2)}%</strong>
              </article>
            </div>
            <div className="ocr-output">
              <h3>Detected Text (OCR)</h3>
              <p>{result.extracted_text || "No text detected"}</p>
              <h3>Text Used For Inference</h3>
              <p>{result.used_text || "(empty)"}</p>
            </div>
          </section>
        )}
      </main>
    </div>
  );
}

export default App;

import { useEffect, useMemo, useState } from 'react'

const API_URL = import.meta.env.VITE_API_URL || 'http://localhost:8000'

function formatConfidence(value) {
  return `${Math.round(value * 100)}%`
}

export default function App() {
  const [selectedFile, setSelectedFile] = useState(null)
  const [previewUrl, setPreviewUrl] = useState('')
  const [confidence, setConfidence] = useState(0.25)
  const [loading, setLoading] = useState(false)
  const [error, setError] = useState('')
  const [result, setResult] = useState(null)

  useEffect(() => {
    if (!selectedFile) {
      setPreviewUrl('')
      return undefined
    }

    const objectUrl = URL.createObjectURL(selectedFile)
    setPreviewUrl(objectUrl)

    return () => URL.revokeObjectURL(objectUrl)
  }, [selectedFile])

  const detectionSummary = useMemo(() => {
    if (!result) {
      return 'No prediction yet'
    }

    if (result.detections.length === 0) {
      return 'No potholes detected'
    }

    const classNames = [...new Set(result.detections.map((detection) => detection.class_name))]
    return classNames.join(', ')
  }, [result])

  async function handleSubmit(event) {
    event.preventDefault()
    if (!selectedFile) {
      setError('Choose an image first.')
      return
    }

    const formData = new FormData()
    formData.append('file', selectedFile)

    setLoading(true)
    setError('')
    setResult(null)

    try {
      const response = await fetch(`${API_URL}/predict?conf=${confidence.toFixed(2)}`, {
        method: 'POST',
        body: formData,
      })

      if (!response.ok) {
        const payload = await response.json().catch(() => ({}))
        throw new Error(payload.detail || 'Prediction failed.')
      }

      const data = await response.json()
      setResult(data)
    } catch (submitError) {
      setError(submitError.message)
    } finally {
      setLoading(false)
    }
  }

  return (
    <main className="page-shell">
      <section className="ambient ambient-left" />
      <section className="ambient ambient-right" />

      <div className="app-grid">
        <section className="hero-panel">
          <div className="eyebrow">RoadGuard AI</div>
          <h1>Pothole detection that turns a notebook into a product.</h1>
          <p className="hero-copy">
            Upload a road image, run the YOLOv8 model, and inspect an annotated result with bounding boxes,
            confidence, and image metadata.
          </p>

          <div className="metric-row">
            <div className="metric-card">
              <span>Backend</span>
              <strong>FastAPI</strong>
            </div>
            <div className="metric-card">
              <span>Model</span>
              <strong>YOLOv8</strong>
            </div>
            <div className="metric-card">
              <span>Upload</span>
              <strong>Images</strong>
            </div>
          </div>

          <div className="note-card">
            <p>
              Put your trained weights at <span>backend/weights/best.pt</span> or set{' '}
              <span>ROADGUARD_MODEL_PATH</span>.
            </p>
          </div>
        </section>

        <section className="control-panel">
          <form className="upload-card" onSubmit={handleSubmit}>
            <div className="upload-header">
              <div>
                <h2>Inspect a road image</h2>
                <p>Drag in a JPG or PNG, then run inference.</p>
              </div>
              <div className="confidence-pill">Threshold {formatConfidence(confidence)}</div>
            </div>

            <label className="file-dropzone">
              <input
                type="file"
                accept="image/*"
                onChange={(event) => setSelectedFile(event.target.files?.[0] || null)}
              />
              <span className="drop-label">Drop an image here or browse</span>
              <span className="drop-hint">Best for street, highway, and site photos</span>
            </label>

            <div className="slider-row">
              <label htmlFor="confidence">Confidence threshold</label>
              <input
                id="confidence"
                type="range"
                min="0.1"
                max="0.9"
                step="0.05"
                value={confidence}
                onChange={(event) => setConfidence(Number(event.target.value))}
              />
            </div>

            <div className="action-row">
              <button type="submit" disabled={loading}>
                {loading ? 'Analyzing...' : 'Run detection'}
              </button>
              <span className="status-text">{selectedFile ? selectedFile.name : 'No file selected'}</span>
            </div>

            {error ? <div className="error-banner">{error}</div> : null}
          </form>

          <div className="results-grid">
            <article className="preview-card">
              <div className="card-title-row">
                <h3>Input preview</h3>
                <span>{selectedFile ? 'Ready' : 'Waiting'}</span>
              </div>
              {previewUrl ? (
                <img className="preview-image" src={previewUrl} alt="Selected road upload preview" />
              ) : (
                <div className="empty-state">Select an image to preview it here.</div>
              )}
            </article>

            <article className="preview-card result-card">
              <div className="card-title-row">
                <h3>Annotated output</h3>
                <span>{result ? `${result.detections.length} detections` : 'No result'}</span>
              </div>
              {result ? (
                <img
                  className="preview-image"
                  src={`data:image/jpeg;base64,${result.annotated_image_base64}`}
                  alt="Annotated pothole detection output"
                />
              ) : (
                <div className="empty-state">Run inference to see bounding boxes and labels.</div>
              )}
            </article>
          </div>

          <article className="details-card">
            <div className="card-title-row">
              <h3>Detection details</h3>
              <span>{detectionSummary}</span>
            </div>

            {result ? (
              <div className="details-layout">
                <div className="detail-stat">
                  <strong>{result.image_width}px</strong>
                  <span>Width</span>
                </div>
                <div className="detail-stat">
                  <strong>{result.image_height}px</strong>
                  <span>Height</span>
                </div>
                <div className="detail-stat">
                  <strong>{result.detections.length}</strong>
                  <span>Objects</span>
                </div>
                <div className="detail-stat">
                  <strong>{result.model_path ? 'Loaded' : 'Missing'}</strong>
                  <span>Model</span>
                </div>
              </div>
            ) : (
              <p className="details-placeholder">Model results will appear here after a successful upload.</p>
            )}

            {result?.detections.length ? (
              <div className="detection-list">
                {result.detections.map((detection, index) => (
                  <div className="detection-item" key={`${detection.class_name}-${index}`}>
                    <div>
                      <strong>{detection.class_name}</strong>
                      <span>
                        {detection.x1}, {detection.y1} to {detection.x2}, {detection.y2}
                      </span>
                    </div>
                    <div className="confidence-chip">{formatConfidence(detection.confidence)}</div>
                  </div>
                ))}
              </div>
            ) : null}
          </article>
        </section>
      </div>
    </main>
  )
}

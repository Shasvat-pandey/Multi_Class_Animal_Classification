import { useEffect, useState } from 'react'
import DropZone from './components/DropZone.jsx'
import ModelInfo from './components/ModelInfo.jsx'
import PredictionCard from './components/PredictionCard.jsx'

export default function App() {
  const [apiOnline, setApiOnline] = useState(null)
  const [classes, setClasses] = useState([])
  const [numClasses, setNumClasses] = useState(90)

  const [previewUrl, setPreviewUrl] = useState(null)
  const [fileName, setFileName] = useState('')
  const [imageSize, setImageSize] = useState(null)
  const [result, setResult] = useState(null)
  const [loading, setLoading] = useState(false)
  const [error, setError] = useState(null)

  useEffect(() => {
    let active = true
    async function loadMeta() {
      try {
        const [healthRes, classesRes] = await Promise.all([
          fetch('/api/health'),
          fetch('/api/classes'),
        ])
        if (!healthRes.ok || !classesRes.ok) throw new Error('API unavailable')
        const health = await healthRes.json()
        const cls = await classesRes.json()
        if (!active) return
        setApiOnline(health.status === 'ok')
        setNumClasses(health.num_classes || cls.count || 90)
        setClasses(cls.classes || [])
      } catch {
        if (active) setApiOnline(false)
      }
    }
    loadMeta()
    return () => {
      active = false
    }
  }, [])

  useEffect(() => {
    return () => {
      if (previewUrl) URL.revokeObjectURL(previewUrl)
    }
  }, [previewUrl])

  async function handleFileSelect(file, validationError) {
    setResult(null)
    setImageSize(null)
    setError(validationError)

    if (!file) {
      if (previewUrl) URL.revokeObjectURL(previewUrl)
      setPreviewUrl(null)
      setFileName('')
      return
    }

    if (previewUrl) URL.revokeObjectURL(previewUrl)
    const objectUrl = URL.createObjectURL(file)
    setPreviewUrl(objectUrl)
    setFileName(file.name)
    setLoading(true)
    setError(null)

    try {
      const formData = new FormData()
      formData.append('file', file)
      const res = await fetch('/api/predict', {
        method: 'POST',
        body: formData,
      })
      const payload = await res.json().catch(() => ({}))
      if (!res.ok) {
        throw new Error(payload.detail || `Server returned status ${res.status}`)
      }
      setResult(payload)
      setImageSize(payload.image_size || null)
      setApiOnline(true)
    } catch (err) {
      setError(
        err.message === 'Failed to fetch'
          ? 'Could not reach the FastAPI backend on port 8000. Make sure it is running.'
          : err.message,
      )
    } finally {
      setLoading(false)
    }
  }

  function handleClear() {
    if (previewUrl) URL.revokeObjectURL(previewUrl)
    setPreviewUrl(null)
    setFileName('')
    setImageSize(null)
    setResult(null)
    setError(null)
    setLoading(false)
  }

  return (
    <div className="page-shell">
      <a href="#main-content" className="skip-link visually-hidden">
        Skip to main content
      </a>

      <header className="site-header">
        <div className="header-inner">
          <div className="brand">
            <span className="brand-mark" aria-hidden="true">
              <svg viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2" strokeLinecap="round" strokeLinejoin="round">
                <circle cx="11" cy="4" r="2" />
                <circle cx="18" cy="8" r="2" />
                <circle cx="20" cy="16" r="2" />
                <path d="M9 10a5 5 0 0 1 5 5v3.5a3.5 3.5 0 0 1-6.84 1.045Q6.52 17.48 4.46 16.84A3.5 3.5 0 0 1 5.5 10Z" />
              </svg>
            </span>
            <div>
              <h1>Animal Species Classifier</h1>
              <p className="subtitle">MobileNetV2 transfer learning across 90 wildlife &amp; domestic species</p>
            </div>
          </div>
          <span className={`status-chip ${apiOnline ? 'status-chip--online' : apiOnline === false ? 'status-chip--offline' : ''}`}>
            <span className="status-dot" aria-hidden="true" />
            {apiOnline === null ? 'Connecting' : apiOnline ? 'Model Ready' : 'API Offline'}
          </span>
        </div>
      </header>

      <main id="main-content" className="main-content" tabIndex={-1}>
        <section className="workspace-grid" aria-label="Image upload and prediction">
          <DropZone
            previewUrl={previewUrl}
            fileName={fileName}
            imageSize={imageSize}
            onFileSelect={handleFileSelect}
            onClear={handleClear}
            disabled={loading}
          />
          <PredictionCard result={result} loading={loading} error={error} />
        </section>

        <ModelInfo classes={classes} apiOnline={apiOnline} numClasses={numClasses} />
      </main>

      <footer className="site-footer">
        <p>
          Built with <strong>React + Vite</strong> &amp; <strong>FastAPI</strong> · Powered by{' '}
          <code>MCAR.keras</code> (MobileNetV2, 84.44% Top-1 / 95.56% Top-5)
        </p>
      </footer>
    </div>
  )
}

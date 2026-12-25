import { useId, useRef, useState } from 'react'

const ACCEPTED_TYPES = ['image/jpeg', 'image/png', 'image/webp', 'image/bmp']

export default function DropZone({ previewUrl, fileName, imageSize, onFileSelect, onClear, disabled }) {
  const inputId = useId()
  const hintId = useId()
  const inputRef = useRef(null)
  const [isDragging, setIsDragging] = useState(false)

  function handleFiles(fileList) {
    if (!fileList || fileList.length === 0) return
    const file = fileList[0]
    if (!ACCEPTED_TYPES.includes(file.type)) {
      onFileSelect(null, 'Unsupported file type. Please choose a JPG, PNG, WebP, or BMP image.')
      return
    }
    onFileSelect(file, null)
  }

  function onDragOver(e) {
    e.preventDefault()
    if (!disabled) setIsDragging(true)
  }

  function onDragLeave(e) {
    e.preventDefault()
    setIsDragging(false)
  }

  function onDrop(e) {
    e.preventDefault()
    setIsDragging(false)
    if (disabled) return
    handleFiles(e.dataTransfer.files)
  }

  function handleClear() {
    if (inputRef.current) inputRef.current.value = ''
    onClear()
  }

  return (
    <article className="card upload-card">
      <header className="card-header">
        <h2>Upload Animal Image</h2>
        <span className="pill">224 × 224 RGB</span>
      </header>

      <div
        className={`dropzone ${isDragging ? 'dropzone--active' : ''} ${previewUrl ? 'dropzone--has-preview' : ''}`}
        onDragOver={onDragOver}
        onDragLeave={onDragLeave}
        onDrop={onDrop}
      >
        <input
          ref={inputRef}
          id={inputId}
          type="file"
          accept="image/jpeg,image/png,image/webp,image/bmp"
          className="visually-hidden"
          aria-describedby={hintId}
          disabled={disabled}
          onChange={(e) => handleFiles(e.target.files)}
        />

        {previewUrl ? (
          <div className="preview-frame">
            <img src={previewUrl} alt={`Preview of uploaded file ${fileName || 'image'}`} className="preview-img" />
            <div className="preview-meta">
              <span className="preview-name" title={fileName}>
                {fileName}
              </span>
              {imageSize && (
                <span className="preview-dims">
                  {imageSize[0]} × {imageSize[1]} px
                </span>
              )}
            </div>
          </div>
        ) : (
          <label htmlFor={inputId} className="dropzone-label">
            <svg
              className="upload-icon"
              viewBox="0 0 24 24"
              fill="none"
              stroke="currentColor"
              strokeWidth="1.75"
              strokeLinecap="round"
              strokeLinejoin="round"
              aria-hidden="true"
            >
              <path d="M21 15v4a2 2 0 0 1-2 2H5a2 2 0 0 1-2-2v-4" />
              <polyline points="17 8 12 3 7 8" />
              <line x1="12" y1="3" x2="12" y2="15" />
            </svg>
            <span className="dropzone-title">Drop an image here, or click to browse</span>
            <span id={hintId} className="dropzone-hint">
              Supports JPG, PNG, WebP, or BMP up to 15 MB
            </span>
          </label>
        )}
      </div>

      <footer className="card-footer">
        <label htmlFor={inputId} className="btn btn-primary">
          {previewUrl ? 'Choose Another Image' : 'Select Image'}
        </label>
        {previewUrl && (
          <button type="button" className="btn btn-secondary" onClick={handleClear} disabled={disabled}>
            Clear
          </button>
        )}
      </footer>
    </article>
  )
}

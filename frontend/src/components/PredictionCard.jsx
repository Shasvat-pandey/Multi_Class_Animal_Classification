function formatLabel(name) {
  return name.charAt(0).toUpperCase() + name.slice(1)
}

export default function PredictionCard({ result, loading, error }) {
  return (
    <article className="card result-card">
      <header className="card-header">
        <h2>Classification Result</h2>
        {result && <span className="pill pill--accent">{result.inference_ms} ms</span>}
      </header>

      <div className="result-body" aria-live="polite" role="status">
        {error ? (
          <div className="callout callout--error" role="alert">
            <strong>Prediction failed</strong>
            <p>{error}</p>
          </div>
        ) : loading ? (
          <div className="loading-state">
            <div className="spinner" aria-hidden="true" />
            <p>Analyzing image with MobileNetV2…</p>
          </div>
        ) : !result ? (
          <div className="empty-state">
            <svg
              className="empty-icon"
              viewBox="0 0 24 24"
              fill="none"
              stroke="currentColor"
              strokeWidth="1.5"
              strokeLinecap="round"
              strokeLinejoin="round"
              aria-hidden="true"
            >
              <circle cx="11" cy="11" r="8" />
              <line x1="21" y1="21" x2="16.65" y2="16.65" />
            </svg>
            <p>Upload any photo of an animal to see the predicted species and top-5 probabilities.</p>
          </div>
        ) : (
          <div className="prediction-content">
            <div className="top-prediction">
              <div>
                <p className="eyebrow">Top Prediction</p>
                <p className="species-name">{formatLabel(result.predicted_class)}</p>
              </div>
              <div className="confidence-badge" aria-label={`Confidence ${(result.confidence * 100).toFixed(2)} percent`}>
                {(result.confidence * 100).toFixed(2)}%
              </div>
            </div>

            <div className="top5-section">
              <h3>Top 5 Probabilities</h3>
              <ul className="top5-list">
                {result.top5.map((item) => {
                  const pct = item.confidence * 100
                  const barId = `prob-${item.rank}`
                  return (
                    <li key={item.class_name} className={`top5-row ${item.rank === 1 ? 'top5-row--lead' : ''}`}>
                      <div className="top5-label-row">
                        <label htmlFor={barId} className="top5-name">
                          <span className="rank-num">#{item.rank}</span>
                          {formatLabel(item.class_name)}
                        </label>
                        <span className="top5-pct">{pct.toFixed(2)}%</span>
                      </div>
                      <progress
                        id={barId}
                        className="prob-bar"
                        max="100"
                        value={pct}
                      />
                    </li>
                  )
                })}
              </ul>
            </div>
          </div>
        )}
      </div>
    </article>
  )
}

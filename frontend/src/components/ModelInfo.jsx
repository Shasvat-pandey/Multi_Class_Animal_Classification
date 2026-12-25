import { useId, useMemo, useState } from 'react'

export default function ModelInfo({ classes, apiOnline, numClasses }) {
  const [query, setQuery] = useState('')
  const [expanded, setExpanded] = useState(false)
  const searchId = useId()

  const filtered = useMemo(() => {
    const q = query.trim().toLowerCase()
    if (!q) return classes
    return classes.filter((name) => name.toLowerCase().includes(q))
  }, [classes, query])

  return (
    <section className="info-section" aria-labelledby="model-overview-heading">
      <div className="stats-grid">
        <article className="stat-card">
          <span className="stat-label">Backbone</span>
          <strong className="stat-value">MobileNetV2</strong>
          <span className="stat-sub">ImageNet weights, frozen base</span>
        </article>
        <article className="stat-card">
          <span className="stat-label">Animal Classes</span>
          <strong className="stat-value">{numClasses || 90}</strong>
          <span className="stat-sub">60 images/class (5,400 total)</span>
        </article>
        <article className="stat-card">
          <span className="stat-label">Validation Accuracy</span>
          <strong className="stat-value">84.44%</strong>
          <span className="stat-sub">Top-5: 95.56% (456 / 540)</span>
        </article>
        <article className="stat-card">
          <span className="stat-label">Inference API</span>
          <strong className={`stat-value ${apiOnline ? 'text-ok' : 'text-err'}`}>
            {apiOnline === null ? 'Checking…' : apiOnline ? 'Online' : 'Offline'}
          </strong>
          <span className="stat-sub">FastAPI · rescale 1/255</span>
        </article>
      </div>

      <article className="card classes-card">
        <header className="card-header">
          <h2 id="model-overview-heading">Supported Animal Classes ({classes.length || 90})</h2>
          <button
            type="button"
            className="btn btn-secondary btn-sm"
            aria-expanded={expanded}
            onClick={() => setExpanded((prev) => !prev)}
          >
            {expanded ? 'Hide Classes' : 'Browse All 90'}
          </button>
        </header>

        {expanded && (
          <div className="classes-drawer">
            <div className="search-row">
              <label htmlFor={searchId} className="visually-hidden">
                Filter animal classes
              </label>
              <input
                id={searchId}
                type="search"
                className="search-input"
                placeholder="Search species (e.g., tiger, owl, shark)…"
                value={query}
                onChange={(e) => setQuery(e.target.value)}
              />
              <span className="search-count">
                {filtered.length} / {classes.length}
              </span>
            </div>
            <ul className="class-tags">
              {filtered.map((name) => (
                <li key={name} className="class-tag">
                  {name}
                </li>
              ))}
            </ul>
          </div>
        )}
      </article>
    </section>
  )
}

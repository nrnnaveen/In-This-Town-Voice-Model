import { useEffect, useRef, useState } from 'react'

const MAX_CHARS = 1200

function formatTime(seconds) {
  if (!Number.isFinite(seconds) || seconds < 0) return '0:00'
  const mins = Math.floor(seconds / 60)
  const secs = Math.floor(seconds % 60)
  return `${mins}:${secs.toString().padStart(2, '0')}`
}

export default function App() {
  const [text, setText] = useState('')
  const [isGenerating, setIsGenerating] = useState(false)
  const [progress, setProgress] = useState(0)
  const [stage, setStage] = useState('')
  const [error, setError] = useState('')
  const [result, setResult] = useState(null)
  const [isPlaying, setIsPlaying] = useState(false)
  const [currentTime, setCurrentTime] = useState(0)
  const [audioDuration, setAudioDuration] = useState(0)
  const [downloadOpen, setDownloadOpen] = useState(false)
  const [lastSeed, setLastSeed] = useState(null)
  const [lastPrompt, setLastPrompt] = useState('')

  const audioRef = useRef(null)
  const pollRef = useRef(null)
  const menuRef = useRef(null)

  useEffect(() => {
    function handleOutside(e) {
      if (menuRef.current && !menuRef.current.contains(e.target)) {
        setDownloadOpen(false)
      }
    }
    document.addEventListener('mousedown', handleOutside)
    return () => {
      document.removeEventListener('mousedown', handleOutside)
      if (pollRef.current) clearInterval(pollRef.current)
    }
  }, [])

  function stopPolling() {
    if (pollRef.current) {
      clearInterval(pollRef.current)
      pollRef.current = null
    }
  }

  function handleClear() {
    setText('')
    setError('')
  }

  async function startGeneration(promptText, isRegenerate = false) {
    const cleaned = promptText.trim()
    if (!cleaned) {
      setError('Please enter some text before generating.')
      return
    }
    if (cleaned.length > MAX_CHARS) {
      setError(`Text must be ${MAX_CHARS} characters or fewer.`)
      return
    }

    stopPolling()
    if (audioRef.current) {
      audioRef.current.pause()
      setIsPlaying(false)
    }

    setError('')
    setDownloadOpen(false)
    setIsGenerating(true)
    setProgress(4)
    setStage('Starting generation…')

    let nextSeed = undefined
    if (isRegenerate && lastSeed !== null) {
      nextSeed = ((lastSeed + 104729) % 2000000000) || 1
    }

    try {
      const res = await fetch('/api/generate', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({
          text: cleaned,
          ...(nextSeed !== undefined ? { seed: nextSeed } : {}),
        }),
      })
      const data = await res.json().catch(() => ({}))
      if (!res.ok) {
        throw new Error(data.detail || `Server error (${res.status})`)
      }

      setLastSeed(data.seed ?? null)
      setLastPrompt(cleaned)

      const jobId = data.job_id
      pollRef.current = setInterval(async () => {
        try {
          const pollRes = await fetch(`/api/jobs/${jobId}`)
          const job = await pollRes.json().catch(() => ({}))
          if (!pollRes.ok) {
            throw new Error(job.detail || 'Failed to check generation progress.')
          }
          setProgress(Number(job.progress ?? 0))
          setStage(job.stage || 'Generating…')

          if (job.status === 'completed') {
            stopPolling()
            setIsGenerating(false)
            setCurrentTime(0)
            setAudioDuration(Number(job.duration ?? 0))
            setResult({
              audioId: job.audio_id,
              duration: Number(job.duration ?? 0),
              wavUrl: job.wav_url,
              mp3Url: job.mp3_url,
              wavDownloadUrl: job.wav_download_url,
              mp3DownloadUrl: job.mp3_download_url,
            })
          } else if (job.status === 'failed') {
            stopPolling()
            setIsGenerating(false)
            setError(job.error || 'Voice generation failed.')
          }
        } catch (pollErr) {
          stopPolling()
          setIsGenerating(false)
          setError(pollErr.message || 'Lost connection while generating audio.')
        }
      }, 450)
    } catch (err) {
      setIsGenerating(false)
      setError(err.message || 'Could not reach the backend server.')
    }
  }

  function handleTogglePlay() {
    const el = audioRef.current
    if (!el) return
    if (el.paused) {
      el.play().catch(() => {
        setError('Unable to play the generated audio.')
      })
    } else {
      el.pause()
    }
  }

  function handleSeek(e) {
    const el = audioRef.current
    const val = Number(e.target.value)
    if (!el) return
    el.currentTime = val
    setCurrentTime(val)
  }

  const totalDuration = audioDuration || result?.duration || 0
  const nearLimit = text.length > MAX_CHARS * 0.9

  return (
    <main className="page">
      <div className="container">
        <header className="header">
          <h1 className="title">In This Town Voice Generator</h1>
        </header>

        <section className="card">
          <label htmlFor="tts-input" className="textarea-label">
            Text Input
          </label>
          <textarea
            id="tts-input"
            className="textarea"
            placeholder="Enter a sentence or paragraph to generate speech…"
            value={text}
            maxLength={MAX_CHARS}
            onChange={(e) => {
              setText(e.target.value)
              if (error) setError('')
            }}
            disabled={isGenerating}
          />
          <div className="input-footer">
            <span className={`char-count ${nearLimit ? 'near-limit' : ''}`}>
              {text.length} / {MAX_CHARS} characters
            </span>
            <button
              type="button"
              className="btn btn-ghost"
              onClick={handleClear}
              disabled={isGenerating || text.length === 0}
            >
              Clear text
            </button>
          </div>
        </section>

        <button
          type="button"
          className="btn btn-generate"
          onClick={() => startGeneration(text, false)}
          disabled={isGenerating || !text.trim()}
        >
          {isGenerating ? 'Generating Voice…' : 'Generate Voice'}
        </button>

        {isGenerating && (
          <section className="card progress-card" aria-live="polite">
            <div className="progress-top">
              <span className="progress-stage">{stage}</span>
              <span className="progress-pct">{progress}%</span>
            </div>
            <div className="progress-track">
              <div className="progress-fill" style={{ width: `${Math.max(2, Math.min(100, progress))}%` }} />
            </div>
          </section>
        )}

        {error && (
          <div className="error-box" role="alert">
            {error}
          </div>
        )}

        {result && !isGenerating && (
          <section className="card">
            <div className="output-header">
              <span className="textarea-label">Audio Output</span>
              <span className="duration-badge">Duration: {formatTime(totalDuration)}</span>
            </div>

            <audio
              ref={audioRef}
              key={result.audioId}
              src={result.wavUrl}
              preload="metadata"
              onLoadedMetadata={(e) => {
                const dur = e.currentTarget.duration
                if (Number.isFinite(dur) && dur > 0) setAudioDuration(dur)
              }}
              onTimeUpdate={(e) => setCurrentTime(e.currentTarget.currentTime)}
              onPlay={() => setIsPlaying(true)}
              onPause={() => setIsPlaying(false)}
              onEnded={() => {
                setIsPlaying(false)
                setCurrentTime(0)
              }}
            />

            <div className="player">
              <button
                type="button"
                className="play-btn"
                onClick={handleTogglePlay}
                aria-label={isPlaying ? 'Pause audio' : 'Play audio'}
              >
                {isPlaying ? (
                  <svg width="16" height="16" viewBox="0 0 16 16" fill="currentColor" aria-hidden="true">
                    <rect x="3" y="2" width="3.5" height="12" rx="1" />
                    <rect x="9.5" y="2" width="3.5" height="12" rx="1" />
                  </svg>
                ) : (
                  <svg width="16" height="16" viewBox="0 0 16 16" fill="currentColor" aria-hidden="true">
                    <path d="M4 2.5l9.5 5.5L4 13.5V2.5z" />
                  </svg>
                )}
              </button>

              <div className="scrubber-wrap">
                <input
                  type="range"
                  className="scrubber"
                  min="0"
                  max={totalDuration || 1}
                  step="0.05"
                  value={Math.min(currentTime, totalDuration || 1)}
                  onChange={handleSeek}
                  aria-label="Audio progress"
                />
                <div className="time-row">
                  <span>{formatTime(currentTime)}</span>
                  <span>{formatTime(totalDuration)}</span>
                </div>
              </div>
            </div>

            <div className="actions-row">
              <div className="download-menu-wrap" ref={menuRef}>
                <button
                  type="button"
                  className="btn btn-secondary"
                  onClick={() => setDownloadOpen((open) => !open)}
                >
                  Download audio
                </button>
                {downloadOpen && (
                  <div className="download-menu">
                    <a
                      className="download-item"
                      href={result.wavDownloadUrl}
                      download
                      onClick={() => setDownloadOpen(false)}
                    >
                      Download as WAV
                    </a>
                    <a
                      className="download-item"
                      href={result.mp3DownloadUrl}
                      download
                      onClick={() => setDownloadOpen(false)}
                    >
                      Download as MP3
                    </a>
                  </div>
                )}
              </div>

              <a className="btn btn-outline" href={result.wavDownloadUrl} download>
                WAV
              </a>
              <a className="btn btn-outline" href={result.mp3DownloadUrl} download>
                MP3
              </a>

              <button
                type="button"
                className="btn btn-outline regen-btn"
                onClick={() => startGeneration(text.trim() || lastPrompt, true)}
                disabled={isGenerating}
              >
                Regenerate
              </button>
            </div>
          </section>
        )}
      </div>
    </main>
  )
}

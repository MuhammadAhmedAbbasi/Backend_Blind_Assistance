import {
  Activity as ActivityIcon,
  ArrowDownToLine,
  ArrowLeft,
  ArrowRight,
  ArrowUpRight,
  AudioLines,
  Camera,
  Check,
  ChevronDown,
  ChevronRight,
  CircleHelp,
  Clock3,
  Eye,
  Focus,
  History,
  ImagePlus,
  LayoutDashboard,
  LoaderCircle,
  LogOut,
  Maximize2,
  MonitorPlay,
  Pause,
  Play,
  Radio,
  RefreshCw,
  ScanLine,
  Settings2,
  Square,
  Upload,
  Volume2,
  Wifi,
  WifiOff,
} from 'lucide-react'
import { useCallback, useEffect, useRef, useState, type FormEvent } from 'react'
import type { Preferences, Profile, SessionSummary, Source } from '../types'
import { scenes } from '../data/scenes'
import { useGuidance } from '../hooks/useGuidance'
import {
  checkService,
  validateFile,
  validateHttpBase,
  validateWebSocket,
} from '../lib/api'
import { readStorage, writeStorage } from '../lib/storage'
import { Brand, Waveform } from './Brand'

type Tab = 'session' | 'history' | 'device' | 'settings'
const sourceNames: Record<Source, string> = {
  showcase: 'Showcase',
  upload: 'Image upload',
  camera: 'Browser camera',
}
const clock = (seconds: number) =>
  `${Math.floor(seconds / 60)
    .toString()
    .padStart(2, '0')}:${(seconds % 60).toString().padStart(2, '0')}`

function Toggle({
  checked,
  onChange,
  label,
  detail,
}: {
  checked: boolean
  onChange: (checked: boolean) => void
  label: string
  detail: string
}) {
  return (
    <label className="toggle-row">
      <span>
        <strong>{label}</strong>
        <small>{detail}</small>
      </span>
      <input
        type="checkbox"
        role="switch"
        checked={checked}
        onChange={(event) => onChange(event.target.checked)}
      />
      <span className="toggle-track" aria-hidden="true" />
    </label>
  )
}

export default function Workspace({
  profile,
  preferences,
  setPreferences,
  onLogout,
}: {
  profile: Profile
  preferences: Preferences
  setPreferences: (value: Preferences) => void
  onLogout: () => void
}) {
  const [tab, setTab] = useState<Tab>('session')
  const [source, setSource] = useState<Source>('showcase')
  const [file, setFile] = useState<File | null>(null)
  const [filePreview, setFilePreview] = useState('')
  const [fileError, setFileError] = useState('')
  const [history, setHistory] = useState<SessionSummary[]>(() => {
    const stored = readStorage<unknown>(localStorage, 'lumora-history', [])
    return Array.isArray(stored)
      ? stored
          .filter(
            (item): item is SessionSummary =>
              item &&
              typeof item.id === 'string' &&
              typeof item.responses === 'number' &&
              ['showcase', 'upload', 'camera'].includes(item.source),
          )
          .slice(0, 20)
      : []
  })
  const [serviceState, setServiceState] = useState<
    'unchecked' | 'checking' | 'online' | 'offline'
  >('unchecked')
  const [settingsMessage, setSettingsMessage] = useState('')
  const [now, setNow] = useState(Date.now())
  const [draft, setDraft] = useState(preferences)
  const videoRef = useRef<HTMLVideoElement>(null)
  const inputRef = useRef<HTMLInputElement>(null)
  const viewportRef = useRef<HTMLDivElement>(null)
  const serviceCheckRef = useRef<AbortController | null>(null)
  const audioTestRef = useRef<ReturnType<typeof setTimeout> | null>(null)
  const [audioTest, setAudioTest] = useState(false)
  const [audioTestError, setAudioTestError] = useState('')

  const saveSummary = useCallback((summary: SessionSummary) => {
    setHistory((previous) => {
      const updated = [summary, ...previous].slice(0, 20)
      writeStorage(localStorage, 'lumora-history', updated)
      return updated
    })
  }, [])
  const session = useGuidance(preferences, saveSummary)
  const active = session.status === 'running' || session.status === 'connecting'
  const scene = scenes[session.sceneIndex]
  const age = session.receivedAt
    ? Math.max(0, Math.floor((now - session.receivedAt) / 1000))
    : null
  const fresh =
    age !== null &&
    age <= 15 &&
    session.status !== 'idle' &&
    session.status !== 'error'
  const simulated = source === 'showcase'
  const nearby = session.result?.imp_image_info ?? []
  const outside = session.result?.other_image_info ?? []

  useEffect(() => {
    const timer = setInterval(() => setNow(Date.now()), 1000)
    return () => clearInterval(timer)
  }, [])
  useEffect(() => {
    setDraft(preferences)
  }, [preferences])
  useEffect(() => {
    // Camera preview nodes are unmounted on other workspace pages. Pause rather
    // than capturing from a detached, invisible video element in the background.
    if (tab !== 'session' && source === 'camera' && active) session.pause()
  }, [tab, source, active, session.pause])
  useEffect(() => {
    if (!file) {
      setFilePreview('')
      return
    }
    const url = URL.createObjectURL(file)
    setFilePreview(url)
    return () => URL.revokeObjectURL(url)
  }, [file])
  useEffect(
    () => () => {
      serviceCheckRef.current?.abort()
      if (audioTestRef.current) clearTimeout(audioTestRef.current)
    },
    [],
  )

  const selectSource = (value: Source) => {
    session.reset()
    setSource(value)
    setFileError('')
  }
  const pickFile = (selected?: File) => {
    if (!selected) return
    session.reset()
    try {
      validateFile(selected)
      setFile(selected)
      setFileError('')
    } catch (failure) {
      setFile(null)
      setFileError(
        failure instanceof Error ? failure.message : 'Invalid image.',
      )
    }
  }
  const probe = async () => {
    serviceCheckRef.current?.abort()
    const controller = new AbortController()
    serviceCheckRef.current = controller
    const timeout = setTimeout(() => controller.abort(), 5000)
    setServiceState('checking')
    try {
      await checkService(preferences.apiBase, controller.signal)
      setServiceState('online')
    } catch {
      setServiceState('offline')
    } finally {
      clearTimeout(timeout)
    }
  }
  const saveSettings = (event: FormEvent) => {
    event.preventDefault()
    try {
      const updated = {
        ...draft,
        apiBase: validateHttpBase(draft.apiBase),
        wsUrl: validateWebSocket(draft.wsUrl),
      }
      session.end()
      setPreferences(updated)
      setServiceState('unchecked')
      setSettingsMessage(
        'Preferences saved. Start a new session to apply connection changes.',
      )
    } catch (failure) {
      setSettingsMessage(
        failure instanceof Error
          ? failure.message
          : 'Check the service addresses.',
      )
    }
  }
  const testAudio = async () => {
    setAudioTestError('')
    try {
      const context = new AudioContext()
      await context.resume()
      const oscillator = context.createOscillator()
      const gain = context.createGain()
      oscillator.connect(gain)
      gain.connect(context.destination)
      oscillator.frequency.value = 660
      gain.gain.value = 0.07
      oscillator.start()
      oscillator.stop(context.currentTime + 0.22)
      oscillator.onended = () => {
        void context.close()
      }
      setAudioTest(true)
      audioTestRef.current = setTimeout(() => setAudioTest(false), 2000)
    } catch {
      setAudioTestError(
        'Browser audio is unavailable. Check the browser sound settings.',
      )
    }
  }
  const exportHistory = () => {
    const blob = new Blob(
      [JSON.stringify({ project: 'LUMORA', sessions: history }, null, 2)],
      { type: 'application/json' },
    )
    const url = URL.createObjectURL(blob)
    const link = document.createElement('a')
    link.href = url
    link.download = 'lumora-sessions.json'
    link.click()
    setTimeout(() => URL.revokeObjectURL(url), 1000)
  }

  return (
    <div className="workspace-shell">
      <a className="skip-link" href="#workspace-main">
        Skip to workspace
      </a>
      <aside className="sidebar">
        <a href="#/" className="sidebar-brand" aria-label="LUMORA home">
          <Brand compact />
        </a>
        <span className="sidebar-section-label">PERSONAL WORKSPACE</span>
        <nav aria-label="Workspace navigation">
          {(
            [
              ['session', LayoutDashboard, 'Live session'],
              ['history', History, 'Session history'],
              ['device', Radio, 'Device & connection'],
              ['settings', Settings2, 'Preferences'],
            ] as const
          ).map(([id, Icon, title]) => (
            <button
              key={id}
              className={`sidebar-link ${tab === id ? 'selected' : ''}`}
              onClick={() => setTab(id)}
              aria-current={tab === id ? 'page' : undefined}
            >
              <Icon size={18} />
              <span>{title}</span>
              {tab === id && <span className="sidebar-active-dot" />}
            </button>
          ))}
        </nav>
        <div className="sidebar-device">
          <span className="micro">THE WEARABLE</span>
          <img src="/images/pico4-headset.webp" alt="PICO 4" />
          <div>
            <strong>PICO 4</strong>
            <span>AR integration ready</span>
          </div>
          <button onClick={() => setTab('device')}>
            Connection guide <ArrowUpRight size={13} />
          </button>
        </div>
        <div className="sidebar-bottom">
          <span className="portfolio-badge">
            <span className="signal-dot" /> PORTFOLIO EDITION
          </span>
          <button
            onClick={() => {
              session.end()
              onLogout()
            }}
            className="sidebar-link"
          >
            <LogOut size={17} />
            <span>Leave workspace</span>
          </button>
          <div className="profile-mini">
            <span className="avatar">
              {profile.name.charAt(0).toUpperCase()}
            </span>
            <span>
              <strong>{profile.name}</strong>
              <small>Demo workspace</small>
            </span>
            <Check size={15} />
          </div>
        </div>
      </aside>

      <div className="workspace-content">
        <header className="workspace-header">
          <div className="breadcrumb">
            Workspace <ChevronRight size={13} />
            <span>
              {tab === 'session'
                ? 'Live session'
                : tab === 'device'
                  ? 'Device & connection'
                  : tab === 'history'
                    ? 'Session history'
                    : 'Preferences'}
            </span>
          </div>
          <div className="workspace-header-right">
            <span className="header-status">
              <span className={`signal-dot ${active ? '' : 'neutral-dot'}`} />{' '}
              {simulated ? 'Showcase environment' : 'Real backend mode'}
            </span>
            <span className="header-separator" />
            <a href="#/" aria-label="Back to product website">
              <ArrowUpRight size={18} />
            </a>
            <span className="avatar avatar-small">
              {profile.name.charAt(0).toUpperCase()}
            </span>
          </div>
        </header>

        <main className="workspace-main" id="workspace-main">
          {tab === 'session' && (
            <>
              <div className="workspace-title-row">
                <div>
                  <span className="eyebrow">
                    A LITTLE MORE AWARE. A LITTLE MORE YOU.
                  </span>
                  <h1>
                    Hello, {profile.name.split(' ')[0]}
                    <span className="lime">.</span>
                  </h1>
                  <p>
                    Your perspective on what’s around you, all in one place.
                  </p>
                </div>
                <button
                  className="button button-outline small-button"
                  onClick={() => setTab('device')}
                >
                  <Radio size={15} /> Connection guide{' '}
                  <ArrowUpRight size={14} />
                </button>
              </div>

              <div className="session-toolbar">
                <div
                  className="source-tabs"
                  role="group"
                  aria-label="Session source"
                >
                  {(
                    [
                      ['showcase', MonitorPlay, 'Showcase'],
                      ['upload', ImagePlus, 'Upload image'],
                      ['camera', Camera, 'Live camera'],
                    ] as const
                  ).map(([id, Icon, title]) => (
                    <button
                      key={id}
                      aria-pressed={source === id}
                      onClick={() => selectSource(id)}
                      className={source === id ? 'active' : ''}
                    >
                      <Icon size={16} />
                      {title}
                    </button>
                  ))}
                </div>
                <span className="session-mode-label">
                  <span
                    className={`signal-dot ${simulated ? 'amber-dot' : ''}`}
                  />
                  {simulated
                    ? 'SIMULATED SCENES · NO AI CALLS'
                    : 'REAL AI · DETECTION MODE'}
                </span>
              </div>

              <div className="session-grid">
                <section className="scene-panel" aria-label="Scene preview">
                  <div className="panel-title">
                    <span>
                      <Focus size={16} /> YOUR FIELD OF VIEW
                    </span>
                    <span>
                      {sourceNames[source]}{' '}
                      <span
                        className={`live-dot ${active ? 'live-dot-active' : ''}`}
                      />
                    </span>
                  </div>
                  <div
                    className={`scene-viewport ${active ? 'scene-running' : ''}`}
                    ref={viewportRef}
                  >
                    {source === 'camera' && (
                      <video
                        ref={videoRef}
                        autoPlay
                        muted
                        playsInline
                        aria-label="Live browser camera preview"
                        className={session.stream ? '' : 'video-hidden'}
                      />
                    )}
                    {source === 'showcase' && (
                      <img
                        src={scene.image}
                        alt={scene.label + ' — simulated showcase scene'}
                        className="scene-image"
                      />
                    )}
                    {source === 'upload' &&
                      filePreview &&
                      !session.result?.resized_image && (
                        <img
                          src={filePreview}
                          alt="Your selected image"
                          className="scene-image"
                        />
                      )}
                    {source !== 'showcase' && session.result?.resized_image && (
                      <img
                        src={`data:image/jpeg;base64,${session.result.resized_image}`}
                        alt="Latest processed image from the AI service"
                        className="scene-image processed-image"
                      />
                    )}
                    <div className="scene-tint" />
                    {source === 'showcase' && (
                      <>
                        <div className="scene-top-hud">
                          <span className="hud-pill">
                            <span className="signal-dot amber-dot" /> SHOWCASE ·
                            SIMULATED
                          </span>
                          <span className="scene-cross">+</span>
                        </div>
                        <svg
                          className="vicinity-overlay"
                          viewBox="0 0 960 640"
                          preserveAspectRatio="none"
                          aria-hidden="true"
                        >
                          <path d="M480 430 L200 640 L760 640 Z" />
                          <line x1="480" y1="430" x2="480" y2="640" />
                        </svg>
                        {active &&
                          scene.detections.map((item) => (
                            <div
                              className={`object-box ${item.zone.includes('Near') ? 'near-box' : ''}`}
                              key={item.id}
                              style={{
                                left: `${item.x1y1x2y2[0] / 9.6}%`,
                                top: `${item.x1y1x2y2[1] / 6.4}%`,
                                width: `${(item.x1y1x2y2[2] - item.x1y1x2y2[0]) / 9.6}%`,
                                height: `${(item.x1y1x2y2[3] - item.x1y1x2y2[1]) / 6.4}%`,
                              }}
                            >
                              <span>
                                {item.label.toUpperCase()}{' '}
                                <small>
                                  {item.zone.includes('Near')
                                    ? 'NEAR'
                                    : 'OUTSIDE'}
                                </small>
                              </span>
                            </div>
                          ))}
                        <div className="scene-center-cross" aria-hidden="true">
                          <i />
                          <i />
                        </div>
                      </>
                    )}
                    {source === 'upload' && !filePreview && (
                      <div className="viewport-empty">
                        <span className="empty-icon">
                          <ImagePlus size={32} />
                        </span>
                        <h3>A new perspective starts here.</h3>
                        <p>Upload a scene to get a real AI response.</p>
                        <button
                          className="button button-lime small-button"
                          onClick={() => inputRef.current?.click()}
                        >
                          Choose an image <Upload size={15} />
                        </button>
                      </div>
                    )}
                    {source === 'camera' && !session.stream && (
                      <div className="viewport-empty">
                        <span className="empty-icon">
                          <Camera size={32} />
                        </span>
                        <h3>Your camera. Real intelligence.</h3>
                        <p>
                          Start a session to connect your browser camera
                          <br />
                          to the existing guidance service.
                        </p>
                      </div>
                    )}
                    {source === 'showcase' && !active && (
                      <div className="scene-idle-caption">
                        <span>SHOWCASE / {scene.label.toUpperCase()}</span>
                        <h2>{scene.title}</h2>
                        <p>
                          {session.status === 'paused'
                            ? 'Session paused. Start again when you’re ready.'
                            : 'Press Start session to explore the experience.'}
                        </p>
                      </div>
                    )}
                    {session.status === 'connecting' && (
                      <div className="scene-loading">
                        <LoaderCircle size={30} className="spin" />
                        <span>
                          {source === 'upload'
                            ? 'Understanding your scene…'
                            : 'Connecting your camera…'}
                        </span>
                      </div>
                    )}
                    <div className="scene-bottom-hud">
                      <span>
                        <span
                          className={`signal-dot ${active ? '' : 'neutral-dot'}`}
                        />{' '}
                        {active
                          ? simulated
                            ? 'DEMO PLAYING'
                            : 'SESSION ACTIVE'
                          : session.status === 'paused'
                            ? 'PAUSED'
                            : 'STANDBY'}
                      </span>
                      <span>
                        {source === 'showcase'
                          ? 'ILLUSTRATIVE OVERLAYS'
                          : 'LOCAL CAMERA / UPLOAD'}
                        <button
                          className="fullscreen-button"
                          aria-label="Expand scene preview"
                          onClick={() => {
                            if (document.fullscreenElement)
                              void document.exitFullscreen()
                            else
                              void viewportRef.current
                                ?.requestFullscreen()
                                .catch(() =>
                                  setFileError(
                                    'Fullscreen is unavailable in this browser.',
                                  ),
                                )
                          }}
                        >
                          <Maximize2 size={14} />
                        </button>
                      </span>
                    </div>
                  </div>
                  <div className="scene-controls">
                    <div>
                      <button
                        className="button button-lime"
                        disabled={
                          session.status === 'connecting' ||
                          (source === 'upload' && !file)
                        }
                        onClick={() =>
                          active
                            ? session.pause()
                            : void session.start(source, file, videoRef.current)
                        }
                      >
                        {session.status === 'connecting' ? (
                          <LoaderCircle size={15} className="spin" />
                        ) : active ? (
                          <Pause size={15} fill="currentColor" />
                        ) : (
                          <Play size={15} fill="currentColor" />
                        )}
                        {session.status === 'connecting'
                          ? 'Connecting…'
                          : active
                            ? 'Pause session'
                            : source === 'upload'
                              ? 'Analyze image'
                              : session.status === 'paused'
                                ? 'Resume session'
                                : 'Start session'}
                      </button>
                      <button
                        className="icon-button end-button"
                        aria-label="End session"
                        disabled={session.status === 'idle'}
                        onClick={session.end}
                      >
                        <Square size={16} />
                      </button>
                    </div>
                    <span className="session-timer">
                      <Clock3 size={14} />
                      {clock(session.duration)}
                    </span>
                  </div>
                  {source === 'showcase' && (
                    <div
                      className="scene-selector"
                      role="group"
                      aria-label="Showcase scene"
                    >
                      {scenes.map((item, index) => (
                        <button
                          className={
                            session.sceneIndex === index ? 'selected' : ''
                          }
                          key={item.id}
                          onClick={() => session.selectScene(index)}
                        >
                          <span>0{index + 1}</span>
                          {item.label}
                          <ArrowUpRight size={13} />
                        </button>
                      ))}
                    </div>
                  )}
                  {source === 'upload' && (
                    <div className="upload-footer">
                      <input
                        ref={inputRef}
                        type="file"
                        accept="image/jpeg,image/png,image/webp"
                        aria-label="Choose scene image"
                        onChange={(event) => pickFile(event.target.files?.[0])}
                      />
                      <button
                        className="text-button"
                        onClick={() => inputRef.current?.click()}
                      >
                        <Upload size={14} />
                        {file ? 'Change image' : 'Choose image'}
                      </button>
                      <span>
                        {file ? file.name : 'JPEG, PNG or WebP · up to 7 MiB'}
                      </span>
                    </div>
                  )}
                </section>

                <aside className="guidance-column">
                  <section className="guidance-panel">
                    <div className="panel-title">
                      <span>
                        <AudioLines size={17} /> SPOKEN PERSPECTIVE
                      </span>
                      <span
                        className={`micro-tag ${simulated ? 'tag-amber' : ''}`}
                      >
                        {simulated ? 'DEMO' : 'AI OUTPUT'}
                      </span>
                    </div>
                    <div className="guidance-body">
                      <div className="guidance-language">
                        <span className="language-glyph">
                          {preferences.language === 'ZH' ? '中' : 'EN'}
                        </span>
                        <span>
                          {simulated
                            ? preferences.language === 'ZH'
                              ? 'Mandarin Chinese'
                              : 'English'
                            : 'Service-configured language'}
                          <small>
                            {simulated
                              ? 'Illustrative response'
                              : 'LLM navigation response'}
                          </small>
                        </span>
                        <button
                          className="icon-button"
                          aria-label="Open language preferences"
                          onClick={() => {
                            setDraft(preferences)
                            setTab('settings')
                          }}
                        >
                          <ChevronDown size={15} />
                        </button>
                      </div>
                      <p
                        className={`spoken-text ${!session.result ? 'spoken-placeholder' : ''}`}
                        lang={preferences.language === 'ZH' ? 'zh-CN' : 'en'}
                        aria-live="polite"
                      >
                        {session.result?.text_command ??
                          (simulated
                            ? 'Let the world tell you a little more.'
                            : 'Your next instruction will appear here.')}
                      </p>
                      <Waveform
                        active={
                          active && !!session.result && preferences.autoplay
                        }
                      />
                      <div className="audio-controls">
                        <button
                          className="text-button"
                          disabled={!session.result || !fresh}
                          onClick={() =>
                            session.result &&
                            void session.play(session.result, simulated)
                          }
                        >
                          <Volume2 size={16} />
                          Replay instruction
                        </button>
                        <span>
                          {age === null
                            ? 'Awaiting session'
                            : age > 15
                              ? 'Older response'
                              : `${age}s ago`}
                        </span>
                      </div>
                      <label className="autoplay-control">
                        <input
                          type="checkbox"
                          checked={preferences.autoplay}
                          onChange={(event) => {
                            const value = event.target.checked
                            if (!value) session.stopAudio()
                            setPreferences({ ...preferences, autoplay: value })
                          }}
                        />{' '}
                        Auto-play audio <span>Off by default</span>
                      </label>
                    </div>
                  </section>

                  <section className="awareness-panel">
                    <div className="panel-title">
                      <span>
                        <ScanLine size={16} /> SCENE AWARENESS
                      </span>
                      <span className="micro-tag">
                        {session.result ? nearby.length + outside.length : '—'}{' '}
                        OBJECTS
                      </span>
                    </div>
                    <div className="vicinity-summary">
                      <div>
                        <span className="vicinity-line near-line" />
                        <span>Inside vicinity</span>
                        <strong>
                          {session.result
                            ? nearby.length.toString().padStart(2, '0')
                            : '—'}
                        </strong>
                      </div>
                      <div>
                        <span className="vicinity-line far-line" />
                        <span>Outside vicinity</span>
                        <strong>
                          {session.result
                            ? outside.length.toString().padStart(2, '0')
                            : '—'}
                        </strong>
                      </div>
                    </div>
                    <div className="detected-objects">
                      {session.result ? (
                        [...nearby, ...outside].map((item, index) => (
                          <span key={`${item.id}-${index}`}>
                            <span
                              className={
                                nearby.includes(item)
                                  ? 'signal-dot'
                                  : 'signal-dot cyan-dot'
                              }
                            />
                            {item.label}
                            <small>
                              {item.zone?.trim().split(' ')[0] ?? 'unknown'}
                            </small>
                          </span>
                        ))
                      ) : (
                        <p>Object details appear when a response arrives.</p>
                      )}
                      {session.result && !nearby.length && !outside.length && (
                        <p>
                          No objects in this response. Detections cannot confirm
                          path clearance.
                        </p>
                      )}
                    </div>
                  </section>
                </aside>
              </div>

              {(session.error ||
                fileError ||
                session.audioError ||
                audioTestError) && (
                <div className="feedback-banner" role="alert">
                  <CircleHelp size={17} />
                  <span>
                    {session.error ||
                      fileError ||
                      session.audioError ||
                      audioTestError}
                  </span>
                  <button onClick={() => setTab('device')}>
                    Connection help <ArrowRight size={14} />
                  </button>
                </div>
              )}
              <div className="metrics-row">
                <div>
                  <span className="metric-icon">
                    <ActivityIcon size={19} />
                  </span>
                  <span>
                    Responses processed
                    <strong>
                      {session.count.toString().padStart(2, '0')}{' '}
                      <small>{simulated ? 'simulated' : 'this session'}</small>
                    </strong>
                  </span>
                </div>
                <div>
                  <span className="metric-icon">
                    <Clock3 size={19} />
                  </span>
                  <span>
                    Response time
                    <strong>
                      {session.latency === null
                        ? '—'
                        : session.latency >= 1000
                          ? (session.latency / 1000).toFixed(2)
                          : session.latency}
                      <small>
                        {session.latency === null
                          ? 'not measured'
                          : session.latency >= 1000
                            ? 'seconds'
                            : 'milliseconds'}
                      </small>
                    </strong>
                  </span>
                </div>
                <div>
                  <span className="metric-icon">
                    <AudioLines size={19} />
                  </span>
                  <span>
                    Audio playback
                    <strong>
                      {preferences.autoplay ? 'Auto' : 'Manual'}
                      <small>user controlled</small>
                    </strong>
                  </span>
                </div>
                <button onClick={() => setTab('device')}>
                  <span className="metric-icon">
                    <Radio size={19} />
                  </span>
                  <span>
                    Wearable connection
                    <strong>
                      View setup <ArrowUpRight size={15} />
                    </strong>
                  </span>
                </button>
              </div>
              <section className="activity-panel">
                <div className="activity-heading">
                  <div>
                    <span className="eyebrow">THE SESSION, AT A GLANCE</span>
                    <h2>Your recent perspective</h2>
                  </div>
                  <span className="micro">
                    LATEST {session.activities.length} RESPONSES
                  </span>
                </div>
                {session.activities.length ? (
                  <div className="activity-list">
                    {session.activities.slice(0, 4).map((item) => (
                      <div key={item.id}>
                        <span className="activity-dot" />
                        <span>{item.time}</span>
                        <p>{item.text}</p>
                        <small>
                          {item.simulated ? 'SIMULATED' : 'AI RESPONSE'}
                        </small>
                      </div>
                    ))}
                  </div>
                ) : (
                  <div className="activity-empty">
                    <AudioLines size={20} />
                    <span>
                      A little quiet, for now. Start a session to see your
                      guidance timeline.
                    </span>
                  </div>
                )}
              </section>
              <p className="workspace-disclaimer">
                <CircleHelp size={13} />
                {simulated
                  ? 'Showcase images, boxes, and responses are simulated. Switch to Upload image or Live camera to use your AI service.'
                  : 'Assistive prototype. Detection can miss hazards. Confirm your surroundings before following any instruction.'}
              </p>
            </>
          )}

          {tab === 'history' && (
            <>
              <PageTitle
                eyebrow="A LOOK BACK"
                title="Session history"
                text="Your locally saved summaries. No camera images or audio recordings are stored."
              />
              <section className="settings-panel">
                <div className="section-actions">
                  <span>{history.length} saved sessions</span>
                  <div>
                    <button
                      className="button button-outline small-button"
                      disabled={!history.length}
                      onClick={exportHistory}
                    >
                      <ArrowDownToLine size={15} />
                      Export summaries
                    </button>
                    <button
                      className="text-button"
                      disabled={!history.length}
                      onClick={() => {
                        setHistory([])
                        writeStorage(localStorage, 'lumora-history', [])
                      }}
                    >
                      Clear history
                    </button>
                  </div>
                </div>
                {history.length ? (
                  <div className="history-list">
                    {history.map((item) => (
                      <article key={item.id}>
                        <span className="metric-icon">
                          <History size={20} />
                        </span>
                        <div>
                          <h3>{sourceNames[item.source]} session</h3>
                          <p>{new Date(item.date).toLocaleString()}</p>
                        </div>
                        <span>
                          {clock(item.duration)}
                          <small>DURATION</small>
                        </span>
                        <span>
                          {item.responses}
                          <small>RESPONSES</small>
                        </span>
                        <span
                          className={`micro-tag ${item.source === 'showcase' ? 'tag-amber' : ''}`}
                        >
                          {item.source === 'showcase'
                            ? 'SIMULATED'
                            : 'REAL BACKEND'}
                        </span>
                      </article>
                    ))}
                  </div>
                ) : (
                  <div className="large-empty">
                    <History size={35} />
                    <h2>A fresh start.</h2>
                    <p>End a session to save its summary here.</p>
                    <button
                      className="button button-lime"
                      onClick={() => setTab('session')}
                    >
                      Start exploring <ArrowUpRight size={16} />
                    </button>
                  </div>
                )}
              </section>
            </>
          )}

          {tab === 'device' && (
            <>
              <PageTitle
                eyebrow="CONNECTED POSSIBILITIES"
                title="Your connection, clarified."
                text="Your browser workspace and the PICO 4 AR app use the same AI service independently."
              />
              <div className="device-grid">
                <section className="settings-panel device-card">
                  <div className="device-card-top">
                    <span className="eyebrow">THE WEARABLE INTERFACE</span>
                    <span className="micro-tag">PICO 4</span>
                  </div>
                  <img
                    src="/images/pico4-headset.webp"
                    alt="PICO 4 headset front view"
                  />
                  <h2>Built around your AR integration.</h2>
                  <p>
                    The AR engineer’s existing glasses connection remains
                    unchanged. This browser can submit its own images or camera
                    frames.
                  </p>
                  <div className="info-note">
                    <Eye size={18} />
                    <span>
                      This page does not mirror the glasses’ live session or
                      remotely control the headset. Session mirroring needs a
                      separate backend channel.
                    </span>
                  </div>
                </section>
                <section className="settings-panel">
                  <h2>Ready when you are.</h2>
                  <ol className="setup-list">
                    <li>
                      <span>01</span>
                      <div>
                        <h3>Start the AI service</h3>
                        <p>
                          Run the existing backend and make sure Ollama is
                          available. The website does not start AI models.
                        </p>
                      </div>
                    </li>
                    <li>
                      <span>02</span>
                      <div>
                        <h3>Choose your source</h3>
                        <p>
                          Upload an image or allow browser-camera access. The
                          glasses keep using their own AR application.
                        </p>
                      </div>
                    </li>
                    <li>
                      <span>03</span>
                      <div>
                        <h3>Check audio, then start</h3>
                        <p>
                          Test your speakers. Live responses use the service’s
                          configured language; Chinese by default.
                        </p>
                      </div>
                    </li>
                  </ol>
                  <div className="service-check">
                    <div>
                      {serviceState === 'online' ? (
                        <Wifi size={19} />
                      ) : (
                        <WifiOff size={19} />
                      )}
                      <span>
                        <strong>
                          {serviceState === 'online'
                            ? 'HTTP service reachable'
                            : serviceState === 'offline'
                              ? 'HTTP service unavailable'
                              : serviceState === 'checking'
                                ? 'Checking connection…'
                                : 'Service not checked'}
                        </strong>
                        <small>
                          HTTP reachability does not verify model readiness.
                        </small>
                      </span>
                    </div>
                    <button
                      className="icon-button"
                      disabled={serviceState === 'checking'}
                      onClick={() => void probe()}
                      aria-label="Check AI service"
                    >
                      {serviceState === 'checking' ? (
                        <LoaderCircle className="spin" size={18} />
                      ) : (
                        <RefreshCw size={18} />
                      )}
                    </button>
                  </div>
                  <div className="device-actions">
                    <button
                      className="button button-lime"
                      onClick={() => {
                        selectSource('upload')
                        setTab('session')
                      }}
                    >
                      Try a real image <ArrowUpRight size={16} />
                    </button>
                    <button
                      className="button button-outline"
                      onClick={() => {
                        setDraft(preferences)
                        setTab('settings')
                      }}
                    >
                      <Settings2 size={16} />
                      Settings
                    </button>
                  </div>
                </section>
              </div>
            </>
          )}

          {tab === 'settings' && (
            <>
              <PageTitle
                eyebrow="MAKE IT YOURS"
                title="A personal perspective."
                text="Tune the workspace for your demonstration. Changes stay in this browser."
              />
              <form className="preferences-grid" onSubmit={saveSettings}>
                <section className="settings-panel">
                  <span className="eyebrow">01 / EXPERIENCE</span>
                  <h2>Comfort comes first.</h2>
                  <label className="field-label" htmlFor="language">
                    Showcase language
                  </label>
                  <select
                    id="language"
                    value={draft.language}
                    onChange={(event) =>
                      setDraft({
                        ...draft,
                        language: event.target.value as 'ZH' | 'EN',
                      })
                    }
                  >
                    <option value="ZH">Mandarin Chinese / 中文</option>
                    <option value="EN">English</option>
                  </select>
                  <p className="field-help">
                    Live AI language is configured in Service/config.json. This
                    setting changes showcase speech only.
                  </p>
                  <Toggle
                    checked={draft.autoplay}
                    onChange={(autoplay) => setDraft({ ...draft, autoplay })}
                    label="Auto-play audio"
                    detail="Play new responses when browser audio is allowed."
                  />
                  <Toggle
                    checked={draft.largeText}
                    onChange={(largeText) => setDraft({ ...draft, largeText })}
                    label="Larger instruction text"
                    detail="Give spoken guidance a little more room."
                  />
                  <Toggle
                    checked={draft.highContrast}
                    onChange={(highContrast) =>
                      setDraft({ ...draft, highContrast })
                    }
                    label="Stronger contrast"
                    detail="Brighter borders and secondary text."
                  />
                  <button
                    type="button"
                    className="text-button lime"
                    onClick={() => void testAudio()}
                  >
                    <Volume2 size={17} />
                    {audioTest ? 'Test tone played' : 'Test browser audio'}
                  </button>
                  {audioTestError && (
                    <p role="alert" className="field-error">
                      {audioTestError}
                    </p>
                  )}
                </section>
                <section className="settings-panel">
                  <span className="eyebrow">02 / REAL BACKEND</span>
                  <h2>Connect your intelligence.</h2>
                  <label className="field-label" htmlFor="ws-url">
                    Guidance WebSocket
                  </label>
                  <input
                    id="ws-url"
                    type="url"
                    required
                    value={draft.wsUrl}
                    onChange={(event) =>
                      setDraft({ ...draft, wsUrl: event.target.value })
                    }
                  />
                  <p className="field-help">
                    Use ws://your-server:8766/. Port 8888 is for HTTP, not
                    WebSockets.
                  </p>
                  <label className="field-label" htmlFor="api-base">
                    HTTP service base <span>optional</span>
                  </label>
                  <input
                    id="api-base"
                    type="url"
                    placeholder="Default: local development proxy"
                    value={draft.apiBase}
                    onChange={(event) =>
                      setDraft({ ...draft, apiBase: event.target.value })
                    }
                  />
                  <p className="field-help">
                    Leave empty for the Vite proxy to localhost:8888. A direct
                    external address needs CORS support on that server.
                  </p>
                  <div className="info-note">
                    <CircleHelp size={18} />
                    <span>
                      Camera access works on localhost or HTTPS. A hosted HTTPS
                      site needs a secure wss:// guidance endpoint.
                    </span>
                  </div>
                  <button className="button button-lime" type="submit">
                    Save preferences <Check size={17} />
                  </button>
                  {settingsMessage && (
                    <p className="settings-feedback" role="status">
                      {settingsMessage}
                    </p>
                  )}
                </section>
              </form>
            </>
          )}
        </main>
        <footer className="workspace-footer">
          <span>LUMORA · SEE BEYOND SIGHT.</span>
          <span>
            Portfolio workspace <span className="signal-dot" />
          </span>
        </footer>
      </div>
    </div>
  )
}

function PageTitle({
  eyebrow,
  title,
  text,
}: {
  eyebrow: string
  title: string
  text: string
}) {
  return (
    <div className="workspace-title-row">
      <div>
        <span className="eyebrow">{eyebrow}</span>
        <h1>{title}</h1>
        <p>{text}</p>
      </div>
      <a className="text-button" href="#/">
        <ArrowLeft size={15} />
        The product
      </a>
    </div>
  )
}

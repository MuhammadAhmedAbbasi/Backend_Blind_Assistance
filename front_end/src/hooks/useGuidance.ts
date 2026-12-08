import { useCallback, useEffect, useRef, useState } from 'react'
import { analyzeImage, parseResult, validateWebSocket } from '../lib/api'
import { showcaseResult } from '../data/scenes'
import type {
  Activity,
  GuidanceResult,
  Preferences,
  SessionStatus,
  SessionSummary,
  Source,
} from '../types'

export function useGuidance(
  preferences: Preferences,
  onSummary: (summary: SessionSummary) => void,
) {
  const [status, setStatus] = useState<SessionStatus>('idle')
  const [result, setResult] = useState<GuidanceResult | null>(null)
  const [error, setError] = useState('')
  const [audioError, setAudioError] = useState('')
  const [count, setCount] = useState(0)
  const [duration, setDuration] = useState(0)
  const [latency, setLatency] = useState<number | null>(null)
  const [receivedAt, setReceivedAt] = useState<number | null>(null)
  const [activities, setActivities] = useState<Activity[]>([])
  const [sceneIndex, setSceneIndex] = useState(0)
  const [stream, setStream] = useState<MediaStream | null>(null)
  const socketRef = useRef<WebSocket | null>(null)
  const streamRef = useRef<MediaStream | null>(null)
  const audioRef = useRef<HTMLAudioElement | null>(null)
  const intervalRef = useRef<ReturnType<typeof setInterval> | null>(null)
  const timerRef = useRef<ReturnType<typeof setTimeout> | null>(null)
  const deadlineRef = useRef<ReturnType<typeof setTimeout> | null>(null)
  const abortRef = useRef<AbortController | null>(null)
  const generation = useRef(0)
  const preferencesRef = useRef(preferences)
  preferencesRef.current = preferences
  const summaryRef = useRef(onSummary)
  summaryRef.current = onSummary
  const session = useRef<{
    id: string
    source: Source
    count: number
    duration: number
  } | null>(null)
  const sceneRef = useRef(0)

  const stopAudio = useCallback(() => {
    audioRef.current?.pause()
    audioRef.current = null
    window.speechSynthesis?.cancel()
  }, [])

  const cleanup = useCallback(() => {
    generation.current += 1
    if (intervalRef.current) clearInterval(intervalRef.current)
    if (timerRef.current) clearTimeout(timerRef.current)
    if (deadlineRef.current) clearTimeout(deadlineRef.current)
    intervalRef.current = null
    timerRef.current = null
    deadlineRef.current = null
    abortRef.current?.abort()
    abortRef.current = null
    if (socketRef.current) {
      socketRef.current.onclose = null
      socketRef.current.onerror = null
      socketRef.current.onmessage = null
      socketRef.current.onopen = null
      socketRef.current.close()
      socketRef.current = null
    }
    streamRef.current?.getTracks().forEach((track) => track.stop())
    streamRef.current = null
    stopAudio()
  }, [stopAudio])

  useEffect(() => () => cleanup(), [cleanup])
  useEffect(() => {
    if (status !== 'running' && status !== 'connecting') return
    const interval = setInterval(() => {
      if (session.current) {
        session.current.duration += 1
        setDuration(session.current.duration)
      }
    }, 1000)
    return () => clearInterval(interval)
  }, [status])

  const play = useCallback(
    async (response: GuidanceResult, simulated: boolean) => {
      stopAudio()
      setAudioError('')
      try {
        if (simulated) {
          if (!window.speechSynthesis)
            throw new Error(
              'Browser speech is unavailable. The instruction is shown on screen.',
            )
          const utterance = new SpeechSynthesisUtterance(response.text_command)
          utterance.lang =
            preferencesRef.current.language === 'ZH' ? 'zh-CN' : 'en-US'
          utterance.onerror = (event) => {
            if (event.error !== 'canceled' && event.error !== 'interrupted') {
              setAudioError(
                'Browser speech could not play. Check your installed language voices.',
              )
            }
          }
          window.speechSynthesis.speak(utterance)
        } else {
          if (!response.audio)
            throw new Error('No audio was returned by the AI service.')
          const audio = new Audio(`data:audio/wav;base64,${response.audio}`)
          audioRef.current = audio
          await audio.play()
        }
      } catch (failure) {
        setAudioError(
          failure instanceof Error
            ? failure.message
            : 'Audio could not play. Press Replay to try again.',
        )
      }
    },
    [stopAudio],
  )

  const accept = useCallback(
    (
      response: GuidanceResult,
      simulated: boolean,
      measuredLatency?: number,
    ) => {
      setResult(response)
      setReceivedAt(Date.now())
      setError('')
      setLatency(measuredLatency ?? null)
      if (session.current) {
        session.current.count += 1
        setCount(session.current.count)
      }
      setActivities((previous) =>
        [
          {
            id: Date.now(),
            text: response.text_command,
            time: new Date().toLocaleTimeString([], {
              hour: '2-digit',
              minute: '2-digit',
              second: '2-digit',
            }),
            simulated,
          },
          ...previous,
        ].slice(0, 12),
      )
      if (preferencesRef.current.autoplay) void play(response, simulated)
    },
    [play],
  )

  const pause = useCallback(() => {
    cleanup()
    setStream(null)
    setStatus('paused')
  }, [cleanup])

  const end = useCallback(() => {
    cleanup()
    setStream(null)
    if (
      session.current &&
      (session.current.count > 0 || session.current.duration > 0)
    ) {
      summaryRef.current({
        ...session.current,
        date: new Date().toISOString(),
        responses: session.current.count,
      })
    }
    session.current = null
    setStatus('idle')
  }, [cleanup])

  const reset = useCallback(() => {
    end()
    setResult(null)
    setReceivedAt(null)
    setError('')
    setAudioError('')
    setCount(0)
    setDuration(0)
    setLatency(null)
    setActivities([])
  }, [end])

  const fail = useCallback(
    (message: string) => {
      cleanup()
      setStream(null)
      setError(message)
      setStatus('error')
    },
    [cleanup],
  )

  const selectScene = useCallback(
    (index: number) => {
      sceneRef.current = index
      setSceneIndex(index)
      if (session.current?.source === 'showcase')
        accept(showcaseResult(index, preferencesRef.current.language), true)
    },
    [accept],
  )

  const start = useCallback(
    async (
      source: Source,
      file: File | null,
      video: HTMLVideoElement | null,
    ) => {
      cleanup()
      setError('')
      setAudioError('')
      setResult(null)
      setReceivedAt(null)
      if (!session.current || session.current.source !== source) {
        session.current = {
          id: crypto.randomUUID(),
          source,
          count: 0,
          duration: 0,
        }
        setCount(0)
        setDuration(0)
        setActivities([])
      }
      const current = generation.current
      setStatus('connecting')
      if (source === 'showcase') {
        setStatus('running')
        accept(
          showcaseResult(sceneRef.current, preferencesRef.current.language),
          true,
        )
        intervalRef.current = setInterval(() => {
          sceneRef.current = (sceneRef.current + 1) % 3
          setSceneIndex(sceneRef.current)
          accept(
            showcaseResult(sceneRef.current, preferencesRef.current.language),
            true,
          )
        }, 8000)
        return
      }
      if (source === 'upload') {
        if (!file) {
          fail('Choose an image before starting the analysis.')
          return
        }
        const controller = new AbortController()
        abortRef.current = controller
        deadlineRef.current = setTimeout(() => {
          if (generation.current === current)
            fail('Analysis timed out after 75 seconds. Check Ollama and retry.')
        }, 75000)
        const started = performance.now()
        try {
          const response = await analyzeImage(
            file,
            preferencesRef.current.apiBase,
            controller.signal,
          )
          if (generation.current !== current) return
          if (deadlineRef.current) clearTimeout(deadlineRef.current)
          accept(response, false, Math.round(performance.now() - started))
          setStatus('paused')
        } catch (failure) {
          if (generation.current === current)
            fail(
              failure instanceof Error ? failure.message : 'Analysis failed.',
            )
        }
        return
      }
      try {
        const url = validateWebSocket(preferencesRef.current.wsUrl)
        if (!navigator.mediaDevices?.getUserMedia)
          throw new Error(
            'Camera access needs localhost or HTTPS and a supported browser.',
          )
        const media = await navigator.mediaDevices.getUserMedia({
          video: {
            width: { ideal: 960 },
            height: { ideal: 640 },
            facingMode: 'environment',
          },
          audio: false,
        })
        if (generation.current !== current) {
          media.getTracks().forEach((track) => track.stop())
          return
        }
        streamRef.current = media
        setStream(media)
        if (!video) throw new Error('Camera preview is not ready. Try again.')
        video.srcObject = media
        await video.play()
        if (generation.current !== current) return
        const socket = new WebSocket(url)
        socketRef.current = socket
        let waiting = false
        let sentAt = 0
        const capture = () => {
          if (
            generation.current !== current ||
            waiting ||
            socket.readyState !== WebSocket.OPEN
          )
            return
          const width = video.videoWidth
          const height = video.videoHeight
          if (!width || !height) {
            timerRef.current = setTimeout(capture, 200)
            return
          }
          const canvas = document.createElement('canvas')
          const scale = Math.min(960 / width, 640 / height, 1)
          canvas.width = Math.round(width * scale)
          canvas.height = Math.round(height * scale)
          const context = canvas.getContext('2d')
          if (!context) {
            fail('Camera frames could not be captured.')
            return
          }
          context.drawImage(video, 0, 0, canvas.width, canvas.height)
          waiting = true
          sentAt = performance.now()
          socket.send(
            JSON.stringify({
              image: canvas.toDataURL('image/jpeg', 0.8).split(',')[1],
              mode: 'detection',
              send_time: Date.now(),
            }),
          )
          deadlineRef.current = setTimeout(
            () =>
              fail(
                'The AI service did not return a frame result. Check Ollama and reconnect.',
              ),
            70000,
          )
        }
        deadlineRef.current = setTimeout(
          () =>
            fail(
              'WebSocket connection timed out. Check port 8766 and start the service.',
            ),
          8000,
        )
        socket.onopen = () => {
          if (generation.current !== current) return
          if (deadlineRef.current) clearTimeout(deadlineRef.current)
          setStatus('running')
          capture()
        }
        socket.onmessage = (event) => {
          if (generation.current !== current) return
          try {
            const response = parseResult(JSON.parse(String(event.data)))
            if (!response) return
            if (deadlineRef.current) clearTimeout(deadlineRef.current)
            waiting = false
            accept(response, false, Math.round(performance.now() - sentAt))
            timerRef.current = setTimeout(capture, 250)
          } catch (failure) {
            if (deadlineRef.current) clearTimeout(deadlineRef.current)
            waiting = false
            const message =
              failure instanceof Error
                ? failure.message
                : 'Invalid service response.'
            setError(message)
            timerRef.current = setTimeout(capture, 1200)
          }
        }
        socket.onerror = () =>
          fail(
            'Cannot connect to the guidance WebSocket. Check the server address and port 8766.',
          )
        socket.onclose = () =>
          fail(
            'The guidance connection closed. Start a new session to reconnect.',
          )
      } catch (failure) {
        if (generation.current === current)
          fail(
            failure instanceof Error
              ? failure.message
              : 'Camera session could not start.',
          )
      }
    },
    [accept, cleanup, fail],
  )

  return {
    status,
    result,
    error,
    audioError,
    count,
    duration,
    latency,
    receivedAt,
    activities,
    sceneIndex,
    stream,
    start,
    pause,
    end,
    reset,
    selectScene,
    play,
    stopAudio,
  }
}

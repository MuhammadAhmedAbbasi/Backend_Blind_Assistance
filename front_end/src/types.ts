export type View = 'home' | 'login' | 'workspace'
export type Source = 'showcase' | 'upload' | 'camera'
export type SessionStatus =
  | 'idle'
  | 'connecting'
  | 'running'
  | 'paused'
  | 'error'
export type Language = 'ZH' | 'EN'

export interface Detection {
  id?: number
  label: string
  zone?: string
  depth?: number
  x1y1x2y2?: number[]
}

export interface GuidanceResult {
  audio: string | null
  text_command: string
  imp_image_info: Detection[]
  other_image_info: Detection[]
  resized_image: string | null
  mode_selection: string
  medicine_info?: string | null
}

export interface Profile {
  name: string
  email: string
}
export interface Activity {
  id: number
  text: string
  time: string
  simulated: boolean
}
export interface SessionSummary {
  id: string
  date: string
  duration: number
  responses: number
  source: Source
}
export interface Preferences {
  language: Language
  autoplay: boolean
  largeText: boolean
  highContrast: boolean
  wsUrl: string
  apiBase: string
}

export const defaultPreferences: Preferences = {
  language: 'ZH',
  autoplay: false,
  largeText: false,
  highContrast: false,
  wsUrl: 'ws://127.0.0.1:8766/',
  apiBase: import.meta.env.VITE_API_BASE || '',
}

import type { Detection, GuidanceResult } from '../types'

const MAX_IMAGE_BYTES = 7 * 1024 * 1024

function detections(value: unknown): Detection[] {
  if (value == null) return []
  if (!Array.isArray(value))
    throw new Error('The service returned invalid detection data.')
  return value.map((item: unknown) => {
    if (
      !item ||
      typeof item !== 'object' ||
      !('label' in item) ||
      typeof item.label !== 'string'
    ) {
      throw new Error('The service returned an invalid object label.')
    }
    return item as Detection
  })
}

export function parseResult(value: unknown): GuidanceResult | null {
  if (!value || typeof value !== 'object')
    throw new Error('The service returned an invalid response.')
  const raw = value as Record<string, unknown>
  if (raw.mode_selection === 'Heartbeat') return null
  if (typeof raw.error === 'string') throw new Error(raw.error)
  if (typeof raw.text_command !== 'string' || !raw.text_command.trim()) {
    throw new Error(
      'No navigation instruction was returned. Use detection mode and check the AI service.',
    )
  }
  if (raw.audio != null && typeof raw.audio !== 'string')
    throw new Error('Invalid audio response.')
  if (raw.resized_image != null && typeof raw.resized_image !== 'string')
    throw new Error('Invalid preview response.')
  return {
    audio: (raw.audio as string | null) ?? null,
    text_command: raw.text_command,
    imp_image_info: detections(raw.imp_image_info),
    other_image_info: detections(raw.other_image_info),
    resized_image: (raw.resized_image as string | null) ?? null,
    mode_selection: String(raw.mode_selection ?? 'detection'),
  }
}

export function validateFile(file: File) {
  if (!['image/jpeg', 'image/png', 'image/webp'].includes(file.type)) {
    throw new Error('Choose a JPEG, PNG, or WebP image.')
  }
  if (!file.size) throw new Error('This image is empty. Choose another file.')
  if (file.size > MAX_IMAGE_BYTES)
    throw new Error('Choose an image smaller than 7 MiB.')
}

export function validateHttpBase(value: string) {
  if (!value.trim()) return ''
  const url = new URL(value)
  if (
    !['http:', 'https:'].includes(url.protocol) ||
    url.username ||
    url.password
  ) {
    throw new Error('Use an HTTP or HTTPS service address without credentials.')
  }
  return value.trim().replace(/\/$/, '')
}

export function validateWebSocket(value: string) {
  const url = new URL(value)
  if (!['ws:', 'wss:'].includes(url.protocol) || url.username || url.password) {
    throw new Error('Use a ws:// or wss:// address without credentials.')
  }
  if (url.port === '8888')
    throw new Error('Port 8888 is HTTP. Use port 8766 for WebSocket guidance.')
  if (location.protocol === 'https:' && url.protocol === 'ws:') {
    throw new Error('An HTTPS website requires a secure wss:// connection.')
  }
  return url.toString()
}

export async function analyzeImage(
  file: File,
  apiBase: string,
  signal: AbortSignal,
) {
  validateFile(file)
  const body = new FormData()
  body.append('file', file)
  body.append('glasses_mode', 'detection')
  let response: Response
  try {
    response = await fetch(
      `${validateHttpBase(apiBase)}/algorithm/api/blind/detect/`,
      {
        method: 'POST',
        body,
        signal,
      },
    )
  } catch (error) {
    if (signal.aborted) throw error
    throw new Error(
      'Cannot reach the AI service. Start Service/main.py and check the connection settings.',
    )
  }
  if (!response.ok) {
    let detail = ''
    try {
      const value = await response.json()
      detail = typeof value.detail === 'string' ? value.detail : ''
    } catch {
      /* Non-JSON proxy error. */
    }
    throw new Error(
      detail ||
        `The AI service returned HTTP ${response.status}. Check that it is running.`,
    )
  }
  const result = parseResult(await response.json())
  if (!result)
    throw new Error('The service returned a heartbeat instead of guidance.')
  return result
}

export async function checkService(apiBase: string, signal: AbortSignal) {
  const base = validateHttpBase(apiBase)
  const response = await fetch(
    base ? `${base}/openapi.json` : '/backend/openapi.json',
    { signal },
  )
  if (!response.ok) throw new Error('The AI service is unavailable.')
  const schema = await response.json()
  if (!schema.paths?.['/algorithm/api/blind/detect/'])
    throw new Error('The address is not the blind-guidance API.')
}

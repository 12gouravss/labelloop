import type { Mode } from './types'

/**
 * Interaction telemetry for the effort evaluation (manual vs. assisted).
 * Events are batched and flushed every 1.5 s and when the tab is hidden. Nothing here leaves your own server.
 */
interface Ev {
  session_id: string
  project_id: number | null
  image_id: number | null
  mode: Mode
  type: string
  payload: Record<string, unknown>
  client_ts: number
}

const SESSION_KEY = 'labelloop.session'
export const sessionId = (() => {
  let id = sessionStorage.getItem(SESSION_KEY)
  if (!id) {
    id = crypto.randomUUID()
    sessionStorage.setItem(SESSION_KEY, id)
  }
  return id
})()

let buffer: Ev[] = []

export function track(
  type: string,
  ctx: { mode: Mode; projectId: number | null; imageId: number | null },
  payload: Record<string, unknown> = {},
): void {
  buffer.push({
    session_id: sessionId,
    project_id: ctx.projectId,
    image_id: ctx.imageId,
    mode: ctx.mode,
    type,
    payload,
    client_ts: Date.now(),
  })
}

export async function flush(): Promise<void> {
  if (buffer.length === 0) return
  const batch = buffer
  buffer = []
  try {
    const res = await fetch('/api/events', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(batch),
      keepalive: true,
    })
    if (!res.ok) throw new Error(String(res.status))
  } catch {
    buffer = batch.concat(buffer) // retry on the next tick; never lose evaluation data silently
  }
}

setInterval(flush, 1500)
document.addEventListener('visibilitychange', () => {
  if (document.visibilityState === 'hidden') void flush()
})

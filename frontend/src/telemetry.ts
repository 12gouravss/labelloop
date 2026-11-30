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

// A new session per page load: a reload or a new tab never adds viewing time to work finished earlier.
// crypto.randomUUID only exists on https and localhost, so a plain-http deployment gets a random fallback id.
export const sessionId: string =
  globalThis.crypto?.randomUUID?.() ?? `${Date.now().toString(36)}-${Math.random().toString(36).slice(2, 12)}`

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

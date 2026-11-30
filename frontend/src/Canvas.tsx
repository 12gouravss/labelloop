import type { KonvaEventObject } from 'konva/lib/Node'
import { useCallback, useEffect, useRef, useState } from 'react'
import { Circle, Group, Image as KImage, Label, Layer, Line, Rect, Stage, Tag, Text } from 'react-konva'
import { api } from './api'
import { track } from './telemetry'
import type { Annotation, AnnotationIn, ClickPt, ImageRec, MissedObject, Mode, Proposal, SegmentResult, SuggestResult, Tool } from './types'

export const PALETTE = ['#d62728', '#1f77b4', '#2ca02c', '#ff7f0e', '#9467bd', '#8c564b', '#e377c2', '#17becf', '#bcbd22', '#000000']
// a label's colour: the user's choice if set, otherwise a high-contrast palette colour by label position
export const colorOf = (classes: string[], name: string, colors?: Record<string, string>) =>
  colors?.[name] ?? PALETTE[Math.max(0, classes.indexOf(name)) % PALETTE.length]

interface Props {
  image: ImageRec
  projectId: number
  annotations: Annotation[]
  classes: string[]
  activeClass: string
  tool: Tool
  mode: Mode
  selectedId: number | null
  onCreate: (a: AnnotationIn) => Promise<void>
  onUpdate: (id: number, patch: Partial<Pick<Annotation, 'bbox' | 'polygon'>>) => Promise<void>
  onDelete: (id: number) => Promise<void>
  onSelect: (id: number | null) => void
  onToolChange: (t: Tool) => void
  onClassIndex: (i: number) => void
  onInfo: (msg: string) => void
  onPendingChange?: (pending: boolean) => void
  classColors?: Record<string, string>
  proposals?: Proposal[] // auto-annotate results waiting for accept/reject
  focusedProposal?: number | null
  onProposalClick?: (i: number) => void
  missed?: MissedObject[] // possibly unlabelled objects (missed-object check)
}

const METHOD_TEXT: Record<string, string> = { names: 'label names', examples: 'your labelled objects', blend: 'names + your labels' }

// what the AI relies on in this project and how often it was right on the user's own labels
const trackRecord = (s: SuggestResult) => {
  const c = s.calibration
  if (!c) return 'from the label names only'
  const acc = c.accuracy?.[c.method]
  const head = acc != null ? `Right ${Math.round(acc * 100)}% of the time on your labels, using ${METHOD_TEXT[c.method]}. ` : ''
  return head + (c.auto_threshold != null ? 'Sets the label by itself when sure.' : c.reason)
}

const toXyxy = (b: number[]) => [b[0], b[1], b[0] + b[2], b[1] + b[3]]
const boxIou = (a: number[], b: number[]) => {
  const iw = Math.max(0, Math.min(a[2], b[2]) - Math.max(a[0], b[0]))
  const ih = Math.max(0, Math.min(a[3], b[3]) - Math.max(a[1], b[1]))
  const inter = iw * ih
  const u = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
  return u > 0 ? inter / u : 0
}

const flat = (poly: number[][]) => poly.flat()
const bboxOf = (poly: number[][]): number[] => {
  const xs = poly.map((p) => p[0])
  const ys = poly.map((p) => p[1])
  const x = Math.min(...xs)
  const y = Math.min(...ys)
  return [x, y, Math.max(...xs) - x, Math.max(...ys) - y]
}

function useLoadedImage(url: string) {
  const [img, setImg] = useState<HTMLImageElement | null>(null)
  useEffect(() => {
    setImg(null)
    const i = new window.Image()
    i.onload = () => setImg(i)
    i.src = url
    return () => {
      i.onload = null
    }
  }, [url])
  return img
}

export default function Canvas(p: Props) {
  const wrap = useRef<HTMLDivElement>(null)
  const [size, setSize] = useState({ w: 800, h: 600 })
  const img = useLoadedImage(api.imageUrl(p.image.id))

  // --- tool state ---------------------------------------------------------------------------------------------
  const [clicks, setClicksState] = useState<ClickPt[]>([])
  const clicksRef = useRef<ClickPt[]>([])
  const setClicks = (c: ClickPt[]) => {
    clicksRef.current = c
    setClicksState(c)
  }
  const [preview, setPreview] = useState<SegmentResult | null>(null)
  const [busy, setBusy] = useState(false)
  const [polyPts, setPolyPts] = useState<number[][]>([])
  const [dragBox, setDragBoxState] = useState<{ x1: number; y1: number; x2: number; y2: number; neg: boolean } | null>(null)
  // mirrored in a ref: a fast click can fire mouse-down and mouse-up before React re-renders
  const dragRef = useRef<typeof dragBox>(null)
  const setDragBox = (b: typeof dragBox) => {
    dragRef.current = b
    setDragBoxState(b)
  }
  const activeBoxRef = useRef<number[] | null>(null)
  // the box that started the current AI object; later clicks refine it (box + clicks + previous mask)
  const [activeBox, setActiveBoxState] = useState<number[] | null>(null)
  const setActiveBox = (b: number[] | null) => {
    activeBoxRef.current = b
    setActiveBoxState(b)
  }
  const reqId = useRef(0)

  // --- class suggestion for the object being outlined ----------------------------------------------------------
  const [suggest, setSuggest] = useState<SuggestResult | null>(null)
  // label for this object only: from a confident AI suggestion, or the user's pick (chip or 1-9) while outlining
  const [objClass, setObjClass] = useState<{ label: string; by: 'ai' | 'user' } | null>(null)
  const suggestReq = useRef(0)
  const suggestedBox = useRef<number[] | null>(null)

  // --- view (zoom / pan) --------------------------------------------------------------------------------------
  // null = fit the image to the canvas; otherwise k = screen pixels per image pixel, (x, y) = stage offset
  const [view, setView] = useState<{ k: number; x: number; y: number } | null>(null)
  const [spaceHeld, setSpaceHeld] = useState(false)
  const panRef = useRef<{ cx: number; cy: number; x: number; y: number } | null>(null)
  const lastZoomEvent = useRef(0)

  // tell the app when there is work on screen that would be lost by moving on
  const hasPending = preview != null || polyPts.length > 0
  const { onPendingChange } = p
  useEffect(() => {
    onPendingChange?.(hasPending)
  }, [hasPending, onPendingChange])
  useEffect(() => () => onPendingChange?.(false), [onPendingChange])

  const ctx = useCallback(
    () => ({ mode: p.mode, projectId: p.projectId, imageId: p.image.id }),
    [p.mode, p.projectId, p.image.id],
  )

  const reset = useCallback(() => {
    reqId.current++ // invalidate in-flight AI requests
    suggestReq.current++
    suggestedBox.current = null
    setSuggest(null)
    setObjClass(null)
    setClicks([])
    setPreview(null)
    setPolyPts([])
    setDragBox(null)
    setActiveBox(null)
    setBusy(false)
  }, [])

  useEffect(() => {
    reset()
    setView(null)
    track('image_open', { mode: p.mode, projectId: p.projectId, imageId: p.image.id })
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [p.image.id])
  useEffect(reset, [p.tool, p.mode, reset])

  useEffect(() => {
    const el = wrap.current
    if (!el) return
    const ro = new ResizeObserver(() => setSize({ w: el.clientWidth, h: el.clientHeight }))
    ro.observe(el)
    setSize({ w: el.clientWidth, h: el.clientHeight })
    return () => ro.disconnect()
  }, [])

  const fit = Math.min(size.w / p.image.width, size.h / p.image.height)
  const k = view?.k ?? fit // screen pixels per image pixel
  const stageX = view?.x ?? (size.w - p.image.width * fit) / 2
  const stageY = view?.y ?? (size.h - p.image.height * fit) / 2

  const zoomAt = useCallback(
    (sx: number, sy: number, factor: number) => {
      const nk = Math.min(fit * 40, Math.max(fit * 0.5, k * factor))
      const ix = (sx - stageX) / k // the image point under the cursor stays under the cursor
      const iy = (sy - stageY) / k
      setView({ k: nk, x: sx - ix * nk, y: sy - iy * nk })
      const now = Date.now()
      if (now - lastZoomEvent.current > 1000) {
        lastZoomEvent.current = now
        track('zoom', ctx(), { zoom: +(nk / fit).toFixed(2) })
      }
    },
    [fit, k, stageX, stageY, ctx],
  )

  const onWheel = (e: KonvaEventObject<WheelEvent>) => {
    e.evt.preventDefault()
    const pt = e.target.getStage()?.getPointerPosition()
    if (!pt) return
    // trackpad pinch arrives as ctrl+wheel with small deltas; mouse wheels give large ones
    zoomAt(pt.x, pt.y, Math.exp(-e.evt.deltaY * (e.evt.ctrlKey ? 0.01 : 0.0015)))
  }

  // --- AI calls -----------------------------------------------------------------------------------------------
  const runSegment = useCallback(
    async (points: ClickPt[], box?: number[]) => {
      const id = ++reqId.current
      setBusy(true)
      try {
        const r = await api.segment(p.image.id, points, box)
        if (id !== reqId.current) return // a newer request superseded this one
        setPreview(r.empty ? null : r)
        const lat = r.latency_ms
        p.onInfo(
          r.empty
            ? `${r.backend}: no mask found, try another click`
            : `${r.backend}${r.score != null ? ` · IoU est. ${r.score.toFixed(2)}` : ''}${
                lat ? ` · decode ${lat.decode} ms${r.embedding_cached ? '' : ` · encode ${lat.encode} ms`}` : ''
              }`,
        )
        track('ai_response', ctx(), { backend: r.backend, empty: r.empty, latency: lat ?? null })
      } catch (e) {
        if (id === reqId.current) p.onInfo(`AI error: ${(e as Error).message}`)
      } finally {
        if (id === reqId.current) setBusy(false)
      }
    },
    [p, ctx],
  )

  const runSuggest = useCallback(
    async (box: number[]) => {
      const id = ++suggestReq.current
      try {
        const r = await api.suggest(p.image.id, box)
        if (id !== suggestReq.current) return
        setSuggest(r)
        const top = r.suggestions[0]
        if (r.confident && top) setObjClass((c) => (c?.by === 'user' ? c : { label: top.label, by: 'ai' }))
        else setObjClass((c) => (c?.by === 'user' ? c : null))
        track('suggest_shown', ctx(), {
          top: top?.label, p: top?.p, confident: r.confident, n_exemplars: r.n_exemplars,
          method: r.calibration?.method ?? null, own_accuracy: r.calibration?.accuracy?.[r.calibration.method] ?? null,
          auto_threshold: r.calibration?.auto_threshold ?? null,
          maybe_new_label: r.maybe_new_label ?? null, label_match: r.label_match ?? null, exemplar_sim: r.exemplar_sim ?? null,
        })
      } catch {
        /* suggestions are optional: the outline still works without them */
      }
    },
    [p.image.id, ctx],
  )

  // ask for a label once the first outline of an object appears, and again if the object changed a lot
  useEffect(() => {
    if (p.mode !== 'assisted' || !preview || preview.empty || !p.classes.length) return
    const box = activeBox ?? toXyxy(preview.bbox)
    if (suggestedBox.current && boxIou(box, suggestedBox.current) >= 0.6) return
    suggestedBox.current = box
    void runSuggest(box)
  }, [preview, activeBox, p.mode, p.classes.length, runSuggest])

  const pickObjClass = (label: string, how: string) => {
    setObjClass({ label, by: 'user' })
    track('suggest_pick', ctx(), { label, how, rank: suggest?.suggestions.findIndex((x) => x.label === label) ?? null })
  }

  const commit = useCallback(
    async (polygon: number[][], bbox: number[], source: string, score: number | null, extra: number[][][] = []) => {
      const cls = objClass?.label ?? p.activeClass
      if (!cls) return p.onInfo('Add a label to the project first (Labels panel)')
      await p.onCreate({ class_name: cls, bbox, polygon, extra_polygons: extra, source, score })
      const top = suggest?.suggestions[0]
      track('annotation_commit', ctx(), {
        source, class_name: cls, pieces: 1 + extra.length,
        // how the label was chosen, to measure suggestion accuracy from real use
        class_by: objClass?.by ?? 'default', suggested: top?.label ?? null, suggested_p: top?.p ?? null,
        suggest_confident: suggest?.confident ?? null,
      })
      reset()
    },
    [p, ctx, reset, objClass, suggest],
  )

  // clicking an orange "possibly missed" box starts an AI outline from it
  const startFromBox = (b: number[]) => {
    if (p.mode !== 'assisted') return
    reset()
    setActiveBox(b)
    track('missed_box_used', ctx())
    void runSegment([], b)
  }

  // --- pointer handling ---------------------------------------------------------------------------------------
  const pos = (e: KonvaEventObject<MouseEvent>) => {
    const pt = e.target.getStage()?.getRelativePointerPosition()
    if (!pt) return null
    return {
      x: Math.min(p.image.width, Math.max(0, pt.x)),
      y: Math.min(p.image.height, Math.max(0, pt.y)),
    }
  }

  const onDown = (e: KonvaEventObject<MouseEvent>) => {
    if (e.evt.button === 1 || spaceHeld) {
      // middle button or Space + drag = pan
      e.evt.preventDefault()
      panRef.current = { cx: e.evt.clientX, cy: e.evt.clientY, x: stageX, y: stageY }
      return
    }
    const pt = pos(e)
    if (!pt) return
    if (p.tool === 'select') {
      if (e.target === e.target.getStage() || e.target.className === 'Image') p.onSelect(null)
      return
    }
    if (p.tool === 'sam' && p.mode === 'assisted') {
      const label: 0 | 1 = e.evt.button === 2 || e.evt.shiftKey || e.evt.altKey ? 0 : 1
      const next = [...clicks, { x: pt.x, y: pt.y, label }]
      setClicks(next)
      track(label ? 'click_pos' : 'click_neg', ctx(), { x: pt.x, y: pt.y, n: next.length })
      void runSegment(next)
    } else if (p.tool === 'polygon') {
      const first = polyPts[0]
      if (first && polyPts.length >= 3 && Math.hypot(first[0] - pt.x, first[1] - pt.y) * k < 10) {
        void commit(polyPts, bboxOf(polyPts), 'manual', null)
        return
      }
      setPolyPts([...polyPts, [pt.x, pt.y]])
      track('polygon_vertex', ctx(), { n: polyPts.length + 1 })
    } else if (p.tool === 'box') {
      const neg = e.evt.button === 2 || e.evt.shiftKey || e.evt.altKey
      setDragBox({ x1: pt.x, y1: pt.y, x2: pt.x, y2: pt.y, neg })
    }
  }

  const onMove = (e: KonvaEventObject<MouseEvent>) => {
    const pan = panRef.current
    if (pan) {
      setView({ k, x: pan.x + e.evt.clientX - pan.cx, y: pan.y + e.evt.clientY - pan.cy })
      return
    }
    const db = dragRef.current
    if (!db) return
    const pt = pos(e)
    if (pt) setDragBox({ ...db, x2: pt.x, y2: pt.y })
  }

  const onUp = () => {
    if (panRef.current) {
      panRef.current = null
      track('pan', ctx())
      return
    }
    const db = dragRef.current
    if (!db) return
    const x = Math.min(db.x1, db.x2)
    const y = Math.min(db.y1, db.y2)
    const w = Math.abs(db.x2 - db.x1)
    const h = Math.abs(db.y2 - db.y1)
    setDragBox(null)
    if (w * k < 6 && h * k < 6) {
      // a click, not a drag: once a box exists, clicks correct that object (left = include, right/Shift = exclude)
      const box = activeBoxRef.current
      if (p.mode !== 'assisted' || !box) return
      const label: 0 | 1 = db.neg ? 0 : 1
      const next = [...clicksRef.current, { x: db.x1, y: db.y1, label }]
      clicksRef.current = next
      setClicks(next)
      track(label ? 'click_pos' : 'click_neg', ctx(), { x: db.x1, y: db.y1, n: next.length, after_box: true })
      void runSegment(next, box)
      return
    }
    if (w * k < 6 || h * k < 6) return // a thin line, not a box
    track('box_drawn', ctx(), { w, h })
    if (p.mode === 'assisted') {
      const b = [x, y, x + w, y + h]
      setActiveBox(b)
      clicksRef.current = []
      setClicks([])
      void runSegment([], b)
    } else void commit([[x, y], [x + w, y], [x + w, y + h], [x, y + h]], [x, y, w, h], 'manual', null)
  }

  // --- keyboard -----------------------------------------------------------------------------------------------
  useEffect(() => {
    const onKey = (e: KeyboardEvent) => {
      const t = e.target as HTMLElement
      if (['INPUT', 'TEXTAREA', 'SELECT'].includes(t.tagName)) return
      if (/^[1-9]$/.test(e.key)) {
        const cls = p.classes[Number(e.key) - 1]
        if (cls && (preview || polyPts.length)) pickObjClass(cls, 'key') // label for the object being outlined
        return p.onClassIndex(Number(e.key) - 1)
      }
      if (e.key === ' ') {
        e.preventDefault()
        return setSpaceHeld(true)
      }
      if (e.key === '0') return setView(null)
      if (e.key === '+' || e.key === '=') return zoomAt(size.w / 2, size.h / 2, 1.25)
      if (e.key === '-' || e.key === '_') return zoomAt(size.w / 2, size.h / 2, 0.8)
      switch (e.key.toLowerCase()) {
        case 'v': return p.onToolChange('select')
        case 's': return p.mode === 'assisted' ? p.onToolChange('sam') : undefined
        case 'b': return p.onToolChange('box')
        case 'p': return p.onToolChange('polygon')
        case 'escape': track('cancel', ctx()); return reset()
        case 'enter':
          if (preview) void commit(preview.polygon, preview.bbox, preview.backend, preview.score, (preview.polygons ?? []).slice(1))
          else if (polyPts.length >= 3) void commit(polyPts, bboxOf(polyPts), 'manual', null)
          return
        case 'backspace':
          e.preventDefault()
          if (p.tool === 'polygon') setPolyPts((v) => v.slice(0, -1))
          else if (clicks.length) {
            const next = clicks.slice(0, -1)
            track('undo_click', ctx())
            setClicks(next)
            if (next.length || activeBox) void runSegment(next, activeBox ?? undefined)
            else setPreview(null)
          }
          return
        case 'delete':
          if (p.selectedId != null) void p.onDelete(p.selectedId)
          return
      }
    }
    const onKeyUp = (e: KeyboardEvent) => {
      if (e.key === ' ') setSpaceHeld(false)
    }
    window.addEventListener('keydown', onKey)
    window.addEventListener('keyup', onKeyUp)
    return () => {
      window.removeEventListener('keydown', onKey)
      window.removeEventListener('keyup', onKeyUp)
    }
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [p, preview, polyPts, clicks, activeBox, commit, reset, runSegment, ctx, zoomAt, size.w, size.h, suggest])

  // --- rendering ----------------------------------------------------------------------------------------------
  const lw = 2 / k // constant on-screen stroke width regardless of zoom
  const r = 5 / k
  const color = colorOf(p.classes, objClass?.label ?? p.activeClass, p.classColors)

  return (
    <div ref={wrap} className="canvas-wrap" onContextMenu={(e) => e.preventDefault()}>
      <Stage
        width={size.w}
        height={size.h}
        scaleX={k}
        scaleY={k}
        x={stageX}
        y={stageY}
        onMouseDown={onDown}
        onMouseMove={onMove}
        onMouseUp={onUp}
        onWheel={onWheel}
        style={{ cursor: spaceHeld ? 'grab' : p.tool === 'select' ? 'default' : 'crosshair' }}
      >
        <Layer>
          {img && <KImage image={img} width={p.image.width} height={p.image.height} />}
          {p.annotations.map((a) => {
            const c = colorOf(p.classes, a.class_name, p.classColors)
            const sel = a.id === p.selectedId
            return [a.polygon, ...(a.extra_polygons ?? [])].map((poly, k) => (
              <Line
                key={`${a.id}-${k}`}
                points={flat(poly)}
                closed
                fill={c + (sel ? '66' : '40')}
                stroke={c}
                strokeWidth={(sel ? 3.5 : 2) / k}
                listening={p.tool === 'select'}
                onMouseDown={(e) => {
                  e.cancelBubble = true
                  p.onSelect(a.id)
                  track('select_annotation', ctx())
                }}
              />
            ))
          })}
          {/* vertex handles for the selected annotation: drag to correct a polygon */}
          {p.tool === 'select' &&
            p.annotations
              .filter((a) => a.id === p.selectedId)
              .flatMap((a) =>
                a.polygon.map((pt, i) => (
                  <Circle
                    key={`${a.id}-${i}`}
                    x={pt[0]}
                    y={pt[1]}
                    radius={r}
                    fill="#fff"
                    stroke="#000"
                    strokeWidth={lw}
                    draggable
                    onDragEnd={(e) => {
                      const np = a.polygon.map((q, j) => (j === i ? [e.target.x(), e.target.y()] : q))
                      track('vertex_edit', ctx())
                      void p.onUpdate(a.id, { polygon: np, bbox: bboxOf([...np, ...(a.extra_polygons ?? []).flat()]) })
                    }}
                  />
                )),
              )}
          {(p.proposals ?? []).map((pr, i) => {
            const c = colorOf(p.classes, pr.label, p.classColors)
            const focus = i === p.focusedProposal
            return (pr.polygons?.length ? pr.polygons : [pr.polygon]).map((poly, j) => (
              <Line
                key={`pr-${i}-${j}`}
                points={flat(poly)}
                closed
                fill={c + (focus ? '55' : '22')}
                stroke={c}
                strokeWidth={(focus ? 3 : 2) / k}
                dash={[6 / k, 4 / k]}
                onMouseDown={(e) => {
                  if (p.tool !== 'select') return
                  e.cancelBubble = true
                  p.onProposalClick?.(i)
                }}
                listening={p.tool === 'select'}
              />
            ))
          })}
          {(p.missed ?? []).map((m, i) => {
            const pad = 4 / k // drawn just outside the object so it stays visible on any colour
            return (
              <Group
                key={`ms-${i}`}
                listening={p.mode === 'assisted' && !preview}
                onMouseDown={(e) => {
                  e.cancelBubble = true
                  startFromBox(m.box)
                }}
              >
                <Rect x={m.box[0] - pad} y={m.box[1] - pad} width={m.box[2] - m.box[0] + 2 * pad} height={m.box[3] - m.box[1] + 2 * pad}
                  stroke="#000" strokeWidth={5 / k} fill="#ff910026" />
                <Rect x={m.box[0] - pad} y={m.box[1] - pad} width={m.box[2] - m.box[0] + 2 * pad} height={m.box[3] - m.box[1] + 2 * pad}
                  stroke="#ff9100" strokeWidth={3 / k} dash={[10 / k, 5 / k]} />
                <Label x={m.box[0] - pad} y={m.box[1] - pad - 20 / k}>
                  <Tag fill="#ff9100" />
                  <Text text={`missed${m.label ? ' ' + m.label : ''}? click to outline`} fontSize={13 / k} padding={3 / k} fill="#000" fontStyle="bold" />
                </Label>
              </Group>
            )
          })}
          {preview &&
            (preview.polygons?.length ? preview.polygons : [preview.polygon]).map((poly, k) => (
              <Line key={`pv-${k}`} points={flat(poly)} closed fill={color + '66'} stroke={color} strokeWidth={lw * 1.5} dash={[10 / k, 6 / k]} listening={false} />
            ))}
          {activeBox && (
            <Rect x={activeBox[0]} y={activeBox[1]} width={activeBox[2] - activeBox[0]} height={activeBox[3] - activeBox[1]} stroke={color} strokeWidth={lw} opacity={0.7} dash={[4 / k, 4 / k]} listening={false} />
          )}
          {clicks.map((c, i) => (
            <Circle key={i} x={c.x} y={c.y} radius={r} fill={c.label ? '#00c853' : '#ff1744'} stroke="#fff" strokeWidth={lw} listening={false} />
          ))}
          {polyPts.length > 0 && (
            <>
              <Line points={flat(polyPts)} stroke={color} strokeWidth={lw * 1.5} listening={false} />
              {polyPts.map((q, i) => (
                <Circle key={i} x={q[0]} y={q[1]} radius={r} fill={i === 0 ? '#ffd600' : '#fff'} stroke="#000" strokeWidth={lw} listening={false} />
              ))}
            </>
          )}
          {dragBox && (
            <Rect x={Math.min(dragBox.x1, dragBox.x2)} y={Math.min(dragBox.y1, dragBox.y2)} width={Math.abs(dragBox.x2 - dragBox.x1)} height={Math.abs(dragBox.y2 - dragBox.y1)} stroke={color} strokeWidth={lw * 1.5} dash={[8 / k, 5 / k]} listening={false} />
          )}
        </Layer>
      </Stage>
      {busy && <div className="busy">AI thinking…</div>}
      {preview && (
        <div className="hint">
          {p.mode === 'assisted' && p.classes.length > 0 && (
            <div className="suggest">
              <span>
                Label: <b style={{ color }}>{objClass?.label ?? p.activeClass}</b>
                {objClass?.by === 'ai' ? ' (AI)' : objClass?.by === 'user' ? ' (you)' : ''}
              </span>
              {suggest ? (
                <span className="chips" title={trackRecord(suggest)}>
                  {suggest.maybe_new_label ? <em className="newlabel">none of your labels fits well – new label?</em> : null}
                  {suggest.maybe_new_label ? 'closest:' : suggest.confident ? 'AI thinks:' : 'AI unsure:'}
                  {suggest.suggestions.slice(0, 3).map((s) => (
                    <button
                      key={s.label}
                      className={s.label === (objClass?.label ?? p.activeClass) ? 'on' : ''}
                      style={{ borderColor: colorOf(p.classes, s.label, p.classColors) }}
                      onMouseDown={(e) => e.stopPropagation()}
                      onClick={() => pickObjClass(s.label, 'chip')}
                    >
                      {s.label} {Math.round(s.p * 100)}%
                    </button>
                  ))}
                </span>
              ) : (
                <span className="chips muted">AI is naming it…</span>
              )}
              {suggest?.calibration && (
                <span className="track">
                  {suggest.calibration.accuracy?.[suggest.calibration.method] != null
                    ? `AI on your labels: ${Math.round(suggest.calibration.accuracy[suggest.calibration.method] * 100)}%`
                    : 'AI learning from your labels'}
                </span>
              )}
            </div>
          )}
          {activeBox ? 'Click = add part · right-click/Shift = remove · ' : ''}Enter = accept · 1–9 = label · Backspace = undo click · Esc = discard
        </div>
      )}
      <div className="zoom">
        {Math.round((k / fit) * 100)}% · wheel/pinch = zoom · Space+drag = pan · <kbd>0</kbd> = fit
      </div>
    </div>
  )
}

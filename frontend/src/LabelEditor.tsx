import { useCallback, useEffect, useRef, useState } from 'react'
import { api } from './api'
import { colorOf } from './Canvas'
import type { LabelStat, Project } from './types'

/**
 * Per-project label set, fully user-defined: add, rename (renames existing annotations), recolour, reorder
 * (order = hotkeys 1-9) and delete. Deleting a label that is in use asks whether to move its annotations to
 * another label or delete them, so no annotation is ever left with an unknown label.
 */
export default function LabelEditor(p: {
  project: Project
  activeClass: string
  version: number // changes whenever annotations change, to refresh the usage counts
  onPick: (label: string) => void
  onProjectChange: (project: Project) => void
  onAnnotationsChanged: () => void
  onError: (e: unknown) => void
}) {
  const { project } = p
  const [stats, setStats] = useState<Record<string, number>>({})
  const [adding, setAdding] = useState('')
  const [editing, setEditing] = useState<string | null>(null)
  const [draft, setDraft] = useState('')
  const [deleting, setDeleting] = useState<string | null>(null)
  const [moveTo, setMoveTo] = useState('')

  // keep the latest error callback without making `load` change on every render (that would re-fetch forever)
  const onErrorRef = useRef(p.onError)
  onErrorRef.current = p.onError
  const load = useCallback(async () => {
    try {
      const s = await api.labelStats(project.id)
      setStats(Object.fromEntries(s.map((x: LabelStat) => [x.name, x.count])))
    } catch (e) {
      onErrorRef.current(e)
    }
  }, [project.id])

  useEffect(() => {
    void load()
  }, [load, p.version, project.classes.length])

  const run = async (fn: () => Promise<Project>, annotationsChanged = false) => {
    try {
      p.onProjectChange(await fn())
      if (annotationsChanged) p.onAnnotationsChanged()
      await load()
    } catch (e) {
      p.onError(e)
    }
  }

  const add = async () => {
    const names = adding.split(',').map((s) => s.trim()).filter((s) => s && !project.classes.includes(s))
    if (!names.length) return setAdding('')
    let latest = project
    try {
      for (const n of names) latest = await api.addLabel(project.id, n)
      p.onProjectChange(latest)
      setAdding('')
      await load()
    } catch (e) {
      p.onError(e)
    }
  }

  const rename = async (label: string) => {
    const name = draft.trim()
    setEditing(null)
    if (!name || name === label) return
    await run(() => api.updateLabel(project.id, label, { new_name: name }), true)
  }

  const move = async (label: string, dir: -1 | 1) => {
    const order = [...project.classes]
    const i = order.indexOf(label)
    const j = i + dir
    if (j < 0 || j >= order.length) return
    ;[order[i], order[j]] = [order[j], order[i]]
    await run(() => api.reorderLabels(project.id, order))
  }

  const remove = async (label: string, opts: { reassign_to?: string; delete_annotations?: boolean } = {}) => {
    setDeleting(null)
    await run(() => api.deleteLabel(project.id, label, opts), (stats[label] ?? 0) > 0)
  }

  return (
    <div className="labels">
      <ul className="classes">
        {project.classes.map((c, i) => (
          <li key={c} className={c === p.activeClass ? 'cur' : ''} onClick={() => p.onPick(c)}>
            <input
              type="color"
              className="swatch"
              title="Change colour"
              value={colorOf(project.classes, c, project.class_colors)}
              onClick={(e) => e.stopPropagation()}
              onChange={(e) => void run(() => api.updateLabel(project.id, c, { color: e.target.value }))}
            />
            {editing === c ? (
              <input
                className="rename"
                autoFocus
                value={draft}
                onClick={(e) => e.stopPropagation()}
                onChange={(e) => setDraft(e.target.value)}
                onKeyDown={(e) => {
                  if (e.key === 'Enter') void rename(c)
                  if (e.key === 'Escape') setEditing(null)
                }}
                onBlur={() => void rename(c)}
              />
            ) : (
              <span className="name" title="Double-click to rename" onDoubleClick={(e) => { e.stopPropagation(); setEditing(c); setDraft(c) }}>
                {c}
              </span>
            )}
            <small className="count" title="Annotations with this label">{stats[c] ?? 0}</small>
            {i < 9 && <kbd>{i + 1}</kbd>}
            <span className="ops" onClick={(e) => e.stopPropagation()}>
              <button title="Rename" onClick={() => { setEditing(c); setDraft(c) }}>✎</button>
              <button title="Move up (hotkey order)" disabled={i === 0} onClick={() => void move(c, -1)}>↑</button>
              <button title="Move down" disabled={i === project.classes.length - 1} onClick={() => void move(c, 1)}>↓</button>
              <button
                title="Delete label"
                onClick={() => {
                  if ((stats[c] ?? 0) === 0) return void remove(c)
                  setDeleting(c)
                  setMoveTo(project.classes.find((x) => x !== c) ?? '')
                }}
              >
                ×
              </button>
            </span>
            {deleting === c && (
              <div className="confirm" onClick={(e) => e.stopPropagation()}>
                <b>{c}</b> is used by {stats[c]} annotation(s).
                {project.classes.length > 1 && (
                  <span>
                    Move them to{' '}
                    <select value={moveTo} onChange={(e) => setMoveTo(e.target.value)}>
                      {project.classes.filter((x) => x !== c).map((x) => <option key={x}>{x}</option>)}
                    </select>{' '}
                    <button onClick={() => void remove(c, { reassign_to: moveTo })}>Move &amp; delete label</button>
                  </span>
                )}
                <button className="danger" onClick={() => void remove(c, { delete_annotations: true })}>Delete label and its annotations</button>
                <button onClick={() => setDeleting(null)}>Cancel</button>
              </div>
            )}
          </li>
        ))}
      </ul>
      <div className="addlabel">
        <input
          placeholder="Add labels, e.g. lesion, vessel"
          value={adding}
          onChange={(e) => setAdding(e.target.value)}
          onKeyDown={(e) => e.key === 'Enter' && void add()}
        />
        <button onClick={() => void add()} disabled={!adding.trim()}>Add</button>
      </div>
    </div>
  )
}

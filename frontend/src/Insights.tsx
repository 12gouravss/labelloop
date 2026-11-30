import { useEffect, useState } from 'react'
import { api } from './api'
import type { Insights as Data, Project } from './types'

const pct = (v: number | null | undefined) => (v == null ? '–' : `${Math.round(v * 100)} %`)
// "37 % less" / "12 % more": a negative saving is shown as more time, not as a negative percentage
const change = (v: number | null | undefined, less: string, more: string) =>
  v == null ? '–' : v >= 0 ? `${pct(v)} ${less}` : `${pct(-v)} ${more}`

function Bar({ label, value, max, text, color }: { label: string; value: number; max: number; text: string; color: string }) {
  return (
    <div className="ibar">
      <span className="ibar-label">{label}</span>
      <span className="ibar-track"><span style={{ width: `${max ? (100 * value) / max : 0}%`, background: color }} /></span>
      <span className="ibar-value">{text}</span>
    </div>
  )
}

export default function Insights({ project, onClose, page = false }: { project: Project; onClose?: () => void; page?: boolean }) {
  const [d, setD] = useState<Data | null>(null)
  const [err, setErr] = useState('')
  useEffect(() => {
    api.insights(project.id).then(setD).catch((e: Error) => setErr(e.message))
  }, [project.id])

  const m = d?.effort.manual
  const a = d?.effort.assisted
  const src = d?.outline_source
  const srcTotal = src ? src.ai_outline + src.auto_annotate + src.drawn_by_hand : 0
  const maxLabel = d ? Math.max(1, ...Object.values(d.objects.per_label)) : 1

  const body = (
    <>
        {err && <p className="muted">Could not load the insights: {err}. Check that the back end is running.</p>}
        {d && (
          <>
            <div className="tiles">
              <div><b>{d.images.done}/{d.images.total}</b><span>images finished</span></div>
              <div><b>{d.objects.total}</b><span>objects labelled</span></div>
              <div><b>{a ? `${a.seconds_per_object} s` : '–'}</b><span>per object, AI-assisted</span></div>
              {d.saving ? (
                <div className={(d.saving.time ?? 0) > 0 ? 'good' : ''}>
                  <b>{pct(Math.abs(d.saving.time ?? 0))}</b>
                  <span>{(d.saving.time ?? 0) >= 0 ? 'time saved vs manual' : 'more time than manual'}</span>
                </div>
              ) : (
                <div><b>{pct(d.label_suggestion.correct)}</b><span>AI label suggestions kept</span></div>
              )}
            </div>

            <div className="igrid">
              <section className="card">
                <h3>Effort per object</h3>
                {m && a ? (
                  <>
                    <Bar label="Manual" value={m.seconds_per_object} max={Math.max(m.seconds_per_object, a.seconds_per_object)} text={`${m.seconds_per_object} s`} color="#dc2626" />
                    <Bar label="AI-assisted" value={a.seconds_per_object} max={Math.max(m.seconds_per_object, a.seconds_per_object)} text={`${a.seconds_per_object} s`} color="#2563eb" />
                    <Bar label="Manual" value={m.actions_per_object} max={Math.max(m.actions_per_object, a.actions_per_object)} text={`${m.actions_per_object} actions`} color="#dc2626" />
                    <Bar label="AI-assisted" value={a.actions_per_object} max={Math.max(m.actions_per_object, a.actions_per_object)} text={`${a.actions_per_object} actions`} color="#2563eb" />
                    <p className="note">AI-assisted: <b>{change(d.saving?.time, 'less time', 'more time')}</b> and <b>{change(d.saving?.actions, 'fewer actions', 'more actions')}</b> per object.</p>
                  </>
                ) : a || m ? (
                  <>
                    <p className="big">{(a ?? m)!.seconds_per_object} s and {(a ?? m)!.actions_per_object} actions per object</p>
                    <p className="note">Label some images in the other mode to compare manual and AI-assisted.</p>
                  </>
                ) : <p className="note">No labelling recorded yet.</p>}
                <p className="note">Active time only: pauses longer than 30 s are not counted.</p>
              </section>

              <section className="card">
                <h3>Label suggestion: is the AI learning?</h3>
                {d.label_suggestion.n ? (
                  <>
                    {d.label_suggestion.blocks.map((b) => (
                      <Bar key={b.objects} label={`objects ${b.objects}`} value={b.correct} max={1} text={pct(b.correct)} color="#7c3aed" />
                    ))}
                    <p className="note">The AI's first suggestion was the label you kept for <b>{pct(d.label_suggestion.correct)}</b> of {d.label_suggestion.n} objects.
                      {' '}{d.label_suggestion.set_by_ai
                        ? `It set ${d.label_suggestion.set_by_ai} label(s) by itself, ${d.label_suggestion.set_by_ai_correct} of them correct.`
                        : 'It set no label by itself: it only does this once it is right at least 90 % of the time on your labels.'}</p>
                  </>
                ) : <p className="note">No suggestions yet. They appear while you outline in AI-assisted mode.</p>}
              </section>

              <section className="card">
                <h3>Where the outlines came from</h3>
                {src && srcTotal ? (
                  <>
                    <Bar label="AI outline (box/click)" value={src.ai_outline} max={srcTotal} text={`${src.ai_outline}`} color="#2563eb" />
                    <Bar label="Auto-annotate" value={src.auto_annotate} max={srcTotal} text={`${src.auto_annotate}`} color="#7c3aed" />
                    <Bar label="Drawn by hand" value={src.drawn_by_hand} max={srcTotal} text={`${src.drawn_by_hand}`} color="#64748b" />
                    <p className="note"><b>{pct((src.ai_outline + src.auto_annotate) / srcTotal)}</b> of the objects were outlined by the AI.</p>
                  </>
                ) : <p className="note">No objects yet.</p>}
              </section>

              <section className="card">
                <h3>Objects per label</h3>
                {Object.entries(d.objects.per_label).map(([lab, n]) => (
                  <Bar key={lab} label={lab} value={n} max={maxLabel} text={`${n}`} color={project.class_colors?.[lab] ?? '#16a34a'} />
                ))}
                <h3 className="sub">AI checks</h3>
                <p className="note">Auto-annotate: {d.auto_annotate.runs} run(s), {d.auto_annotate.accepted} proposal(s) accepted, {d.auto_annotate.rejected} rejected.</p>
                <p className="note">Missed-object check: {d.missed_check.flags} possible miss(es) flagged, {d.missed_check.outlined_from_flag} outlined from a flag.</p>
              </section>
            </div>
          </>
                )}
    </>
  )

  if (page) return <div className="insights-page">{body}</div>
  return (
    <div className="modal-back" onClick={onClose}>
      <div className="modal" onClick={(e) => e.stopPropagation()}>
        <div className="modal-head">
          <h2>Project insights: {project.name}</h2>
          <button onClick={onClose}>Close</button>
        </div>
        {body}
      </div>
    </div>
  )
}

import { useEffect, useRef, useState } from 'react'
import { api } from './api'
import { colorOf } from './Canvas'
import type { Annotation, ImageRec, Project } from './types'

type Counts = { images: number; done: number; objects: number }

function countsOf(list: ImageRec[]): Counts {
  return {
    images: list.length,
    done: list.filter((i) => i.status === 'done').length,
    objects: list.reduce((s, i) => s + i.n_annotations, 0),
  }
}

/** An image with its saved outlines drawn on top, cropped to fill its box. */
function Thumb({ image, project, className = '' }: { image: ImageRec; project: Project; className?: string }) {
  const [anns, setAnns] = useState<Annotation[]>([])
  useEffect(() => {
    let alive = true
    api.annotations(image.id).then((a) => alive && setAnns(a)).catch(() => {})
    return () => { alive = false }
  }, [image.id])
  return (
    <span className={`thumb ${className}`}>
      <img src={api.imageUrl(image.id)} alt="" loading="lazy" />
      <svg viewBox={`0 0 ${image.width} ${image.height}`} preserveAspectRatio="xMidYMid slice" aria-hidden="true">
        {anns.flatMap((a) => {
          const col = colorOf(project.classes, a.class_name, project.class_colors)
          return [a.polygon, ...(a.extra_polygons ?? [])].filter((pl) => pl.length > 2).map((pl, i) => (
            <polygon key={`${a.id}-${i}`} points={pl.map((pt) => pt.join(',')).join(' ')} fill={col} fillOpacity={0.16}
              stroke={col} strokeWidth={2.5} vectorEffect="non-scaling-stroke" />
          ))
        })}
      </svg>
    </span>
  )
}

/** The image of a project that shows the most: the one with the most outlines. */
const showcase = (list: ImageRec[]) =>
  list.reduce<ImageRec | null>((best, im) => (!best || im.n_annotations > best.n_annotations ? im : best), null)

/** Home page: what LabelLoop does, every project with its labels and progress, and the form to start a new one. */
export function ProjectsPage(p: {
  projects: Project[]
  currentId: number | null
  onOpen: (project: Project) => void
  onCreated: (project: Project) => void
  onDeleted: (id: number) => void
  onError: (e: unknown) => void
}) {
  const [counts, setCounts] = useState<Record<number, Counts>>({})
  const [covers, setCovers] = useState<Record<number, ImageRec | null>>({})
  const nameRef = useRef<HTMLInputElement>(null)
  const [confirming, setConfirming] = useState<number | null>(null)
  const [deleting, setDeleting] = useState(false)
  const [name, setName] = useState('')
  const [labels, setLabels] = useState('')
  const [msg, setMsg] = useState('')

  useEffect(() => {
    let alive = true
    for (const pr of p.projects) {
      api.images(pr.id).then((list) => {
        if (!alive) return
        setCounts((c) => ({ ...c, [pr.id]: countsOf(list) }))
        setCovers((c) => ({ ...c, [pr.id]: showcase(list) }))
      }).catch(() => {})
    }
    return () => { alive = false }
  }, [p.projects])

  const create = async () => {
    if (!name.trim()) return setMsg('Give the project a name. Labels can also be added later.')
    try {
      const pr = await api.createProject(name.trim(), labels.split(',').map((c) => c.trim()).filter(Boolean))
      setName('')
      setLabels('')
      setMsg('')
      p.onCreated(pr)
    } catch (e) {
      p.onError(e)
    }
  }

  const remove = async (id: number) => {
    setDeleting(true)
    try {
      await api.deleteProject(id)
      setConfirming(null)
      p.onDeleted(id)
    } catch (e) {
      p.onError(e)
    } finally {
      setDeleting(false)
    }
  }

  // the hero shows one labelled image from each project (up to four): different image types, real outlines
  const mosaic = p.projects.filter((pr) => (covers[pr.id]?.n_annotations ?? 0) > 0).slice(0, 4)
  const totals = Object.values(counts).reduce((t, c) => ({ images: t.images + c.images, objects: t.objects + c.objects }), { images: 0, objects: 0 })

  return (
    <div className="page">
      <section className="hero">
        <div className="hero-text">
          <h1>Label your own images, with the AI doing the outlining.</h1>
          <p>Draw one box and the AI traces the object. Use your own labels on any kind of image, from street photos to
            microscopy and CT scans, and export a dataset you can train on.</p>
          <div className="hero-actions">
            <button className="full narrow" onClick={() => nameRef.current?.focus()}>Start a new project</button>
            <a className="btn ghost" href="#/help">How it works</a>
          </div>
          {totals.objects > 0 && (
            <p className="hero-count">{totals.objects} objects labelled in {totals.images} images so far.</p>
          )}
        </div>
        {mosaic.length > 0 && (
          <div className={`hero-mosaic n${mosaic.length}`}>
            {mosaic.map((pr) => (
              <figure key={pr.id}>
                <Thumb image={covers[pr.id]!} project={pr} className="mosaic-thumb" />
                <figcaption>{pr.name}</figcaption>
              </figure>
            ))}
          </div>
        )}
      </section>
      <h2 className="section-title">Your projects</h2>
      <div className="projects-layout">
        <ul className="project-list">
          {p.projects.length === 0 && <li className="empty-row">No projects yet. Create your first one on the right.</li>}
          {p.projects.map((pr) => {
            const c = counts[pr.id]
            const share = c && c.images ? (100 * c.done) / c.images : 0
            return (
              <li key={pr.id} className={`project-row${pr.id === p.currentId ? ' cur' : ''}`}>
                <button className="project-open" onClick={() => p.onOpen(pr)} aria-label={`Open ${pr.name}`}>
                  {covers[pr.id] ? <Thumb image={covers[pr.id]!} project={pr} className="card-thumb" /> : <span className="thumb card-thumb blank" />}
                  <span className="project-name">{pr.name}</span>
                  <span className="project-labels">
                    {pr.classes.length === 0 && <span className="muted">No labels yet</span>}
                    {pr.classes.map((cl) => (
                      <span key={cl} className="chip">
                        <span className="sw" style={{ background: colorOf(pr.classes, cl, pr.class_colors) }} />{cl}
                      </span>
                    ))}
                  </span>
                  <span className="project-meta">
                    {c ? `${c.done} of ${c.images} images finished, ${c.objects} objects` : 'Loading…'}
                  </span>
                  <span className="progress"><span style={{ width: `${share}%` }} /></span>
                </button>
                {confirming === pr.id ? (
                  <div className="confirm-delete" role="alert">
                    <span>
                      Delete <b>{pr.name}</b>{c ? ` with its ${c.images} images and ${c.objects} objects` : ''}? Its measurements
                      are deleted too. This cannot be undone.
                    </span>
                    <button className="danger-solid" disabled={deleting} onClick={() => void remove(pr.id)}>
                      {deleting ? 'Deleting…' : 'Delete project'}
                    </button>
                    <button onClick={() => setConfirming(null)}>Cancel</button>
                  </div>
                ) : (
                  <button className="row-delete" onClick={() => setConfirming(pr.id)} data-tip="Delete this project">
                    Delete
                  </button>
                )}
              </li>
            )
          })}
        </ul>
        <section className="card new-project">
          <h2>New project</h2>
          <label>Name<input ref={nameRef} placeholder="e.g. Street scenes" value={name} onChange={(e) => setName(e.target.value)} /></label>
          <label>Labels<input placeholder="person, car, bus" value={labels} onChange={(e) => setLabels(e.target.value)}
            onKeyDown={(e) => e.key === 'Enter' && void create()} /></label>
          <p className="muted">Separate labels with commas. Their order gives the hotkeys 1–9.</p>
          {msg && <p className="warn-text">{msg}</p>}
          <button className="full" onClick={() => void create()}>Create project</button>
        </section>
      </div>
      <SiteFooter />
    </div>
  )
}

export function SiteFooter() {
  return (
    <footer className="site-foot">
      <span><b>LabelLoop</b>, an AI-assisted image annotation tool built for the AI Vision course at SRH University Heidelberg.</span>
      <span>Models: SAM 2.1, SigLIP and OWLv2.</span>
    </footer>
  )
}

const FORMATS = [
  { id: 'coco', name: 'COCO', what: 'One annotations.json with polygons and boxes for all images.', use: 'Detectron2, MMDetection, most segmentation tools' },
  { id: 'yolo', name: 'YOLO', what: 'One text file of boxes per image, coordinates from 0 to 1.', use: 'YOLO object detection' },
  { id: 'yolo-seg', name: 'YOLO-seg', what: 'One text file of polygons per image, coordinates from 0 to 1.', use: 'YOLO instance segmentation' },
] as const

/** Export page: the three formats, what each contains, and one download button each. */
export function ExportPage(p: { project: Project; images: ImageRec[] }) {
  const [onlyDone, setOnlyDone] = useState(false)
  const c = countsOf(p.images)
  return (
    <div className="page">
      <div className="page-head">
        <h1>Export {p.project.name}</h1>
        <p>Every export is a zip with the images and the annotations. Converted files (TIFF, DICOM) are included in their original form too.</p>
      </div>
      <label className="chk big-chk">
        <input type="checkbox" checked={onlyDone} onChange={(e) => setOnlyDone(e.target.checked)} />
        Only finished images ({c.done} of {c.images})
      </label>
      <div className="formats">
        {FORMATS.map((f) => (
          <section key={f.id} className="card format">
            <h2>{f.name}</h2>
            <p>{f.what}</p>
            <p className="muted">For: {f.use}</p>
            <a className="btn download" href={api.exportUrl(p.project.id, f.id, onlyDone)} download>
              Download {f.name}
            </a>
          </section>
        ))}
      </div>
      <p className="muted">
        {onlyDone ? c.done : c.images} images and their objects will be exported.
      </p>
      <SiteFooter />
    </div>
  )
}

/** Help page: the workflow in order, the keyboard shortcuts and the models behind each AI feature. */
export function HelpPage() {
  return (
    <div className="page">
      <div className="page-head">
        <h1>How LabelLoop works</h1>
        <p>From your images to a training-ready dataset in five steps.</p>
      </div>
      <ol className="steps">
        <li><span><b>Create a project</b> with your own labels on the Projects page.</span></li>
        <li><span><b>Upload images</b> on the Annotate page: photos, 16-bit or multi-band TIFF, and DICOM all work.</span></li>
        <li><span><b>Outline objects.</b> In AI-assisted mode draw a box and the AI outlines the object; click to add a part, right-click to remove one. Manual mode is for drawing by hand.</span></li>
        <li><span><b>Check and finish.</b> Use auto-annotate for many objects at once, then press Mark done. The AI first points out objects you may have missed.</span></li>
        <li><span><b>Export</b> as COCO or YOLO, and see how much time the AI saved on the Insights page.</span></li>
      </ol>
      <section className="ai-flow" aria-labelledby="ai-flow-title">
        <h2 id="ai-flow-title" className="section-title">How the AI decides</h2>
        <p className="flow-intro">Two models work together on every object, and a third one searches whole images. The loop at the
          bottom is where the name LabelLoop comes from.</p>
        <ol className="pipeline">
          <li>
            <b>You draw a box</b>
            <span>or click on the object. That is all the AI gets: no label, no class.</span>
          </li>
          <li>
            <b>SAM 2.1 traces the outline</b>
            <span>It finds the object inside the box from edges and shapes, so it works on any image type. Your clicks correct it in a few milliseconds.</span>
          </li>
          <li>
            <b>SigLIP ranks your labels</b>
            <span>It compares the object with your label names, and with the objects you already labelled in this project.</span>
          </li>
          <li>
            <b>The AI checks itself</b>
            <span>It tests itself on your own labelled objects. Only if it was right often enough (at least 90 %, with a safety margin) does it set the label alone. Otherwise it suggests and you choose.</span>
          </li>
          <li>
            <b>You confirm and save</b>
            <span>If none of your labels fits, it asks whether you need a new label instead of guessing.</span>
          </li>
        </ol>
        <div className="loop-back">Every object you save becomes a new example for step 3, so the suggestions get better as you label.</div>
        <div className="side-flows">
          <div className="card side-flow">
            <h3>Auto-annotate</h3>
            <ol>
              <li>OWLv2 searches the image for each of your label names.</li>
              <li>SAM 2.1 outlines everything it finds.</li>
              <li>Objects you already labelled are left out.</li>
              <li>You accept, reject or relabel each proposal.</li>
            </ol>
          </div>
          <div className="card side-flow">
            <h3>Missed-object check</h3>
            <ol>
              <li>When you press Mark done, OWLv2 looks for objects of your labels.</li>
              <li>Anything your outlines already cover is removed.</li>
              <li>What is left is marked in orange for you to check.</li>
            </ol>
          </div>
        </div>
      </section>

      <div className="help-grid">
        <section className="card">
          <h2>Keyboard shortcuts</h2>
          <table className="keys">
            <tbody>
              <tr><td><kbd>B</kbd></td><td>AI box (box in manual mode)</td></tr>
              <tr><td><kbd>S</kbd></td><td>AI click</td></tr>
              <tr><td><kbd>P</kbd></td><td>Polygon</td></tr>
              <tr><td><kbd>V</kbd></td><td>Select and edit a shape</td></tr>
              <tr><td><kbd>Enter</kbd></td><td>Save the outline</td></tr>
              <tr><td><kbd>Esc</kbd></td><td>Discard the outline</td></tr>
              <tr><td><kbd>Backspace</kbd></td><td>Undo the last click</td></tr>
              <tr><td><kbd>1</kbd>–<kbd>9</kbd></td><td>Choose a label</td></tr>
              <tr><td><kbd>Del</kbd></td><td>Delete the selected shape</td></tr>
              <tr><td>Wheel, <kbd>Space</kbd>+drag, <kbd>0</kbd></td><td>Zoom, move, fit to screen</td></tr>
            </tbody>
          </table>
        </section>
        <section className="card">
          <h2>The AI behind each feature</h2>
          <table className="keys">
            <tbody>
              <tr><td><b>SAM 2.1</b></td><td>Outlines an object from your box or clicks</td></tr>
              <tr><td><b>SigLIP</b></td><td>Suggests a label and learns from the labels you give</td></tr>
              <tr><td><b>OWLv2</b></td><td>Auto-annotate and the missed-object check, searching for your label names</td></tr>
            </tbody>
          </table>
          <p className="muted">The AI only sets a label by itself after it has been right often enough on your own labels. Until then it suggests, and you decide.</p>
        </section>
      </div>
      <SiteFooter />
    </div>
  )
}

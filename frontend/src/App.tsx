import { useCallback, useEffect, useMemo, useState } from 'react'
import { api } from './api'
import Canvas, { colorOf } from './Canvas'
import Insights from './Insights'
import LabelEditor from './LabelEditor'
import { ExportPage, HelpPage, ProjectsPage, SiteFooter } from './Pages'
import { flush, track } from './telemetry'
import type { Annotation, AnnotationIn, ImageRec, MissedObject, Mode, Project, Proposal, Tool } from './types'

type View = 'projects' | 'annotate' | 'insights' | 'export' | 'help'
const VIEWS: View[] = ['projects', 'annotate', 'insights', 'export', 'help']
const viewFromHash = (): View => {
  const v = window.location.hash.replace(/^#\/?/, '') as View
  return VIEWS.includes(v) ? v : 'projects'
}

export default function App() {
  const [projects, setProjects] = useState<Project[]>([])
  const [project, setProject] = useState<Project | null>(null)
  const [images, setImages] = useState<ImageRec[]>([])
  const [imageId, setImageId] = useState<number | null>(null)
  const [annotations, setAnnotations] = useState<Annotation[]>([])
  const [activeClass, setActiveClass] = useState('')
  const [tool, setTool] = useState<Tool>('box') // box first: best first mask in our benchmark
  const [mode, setMode] = useState<Mode>('assisted')
  const [selectedId, setSelectedId] = useState<number | null>(null)
  const [info, setInfo] = useState('')
  const [pending, setPending] = useState(false) // an AI outline or polygon on screen that is not saved yet
  const [ai, setAi] = useState<string>('checking…')
  const [view, setView] = useState<View>(viewFromHash)
  // auto-annotate proposals and the missed-object check, both per image
  const [proposals, setProposals] = useState<Proposal[]>([])
  const [focusedProposal, setFocusedProposal] = useState<number | null>(null)
  const [autoBusy, setAutoBusy] = useState(false)
  const [sensitivity, setSensitivity] = useState(0.2)
  const [missed, setMissed] = useState<MissedObject[]>([])
  const [missedShownFor, setMissedShownFor] = useState<number | null>(null)
  const [checkMissed, setCheckMissed] = useState(true)

  const image = useMemo(() => images.find((i) => i.id === imageId) ?? null, [images, imageId])
  const fail = (e: unknown) => setInfo(`Error: ${(e as Error).message}`)

  useEffect(() => {
    api.projects().then(setProjects).catch(fail)
    api
      .aiHealth()
      .then((h) => {
        const size = h.model_id?.match(/hiera-([a-z-]+)$/)?.[1] // tiny | small | base-plus | large
        const name = h.backend === 'sam2' ? 'SAM 2' : h.backend === 'grabcut' ? 'GrabCut' : h.backend
        const device = h.device === 'mps' ? 'Apple GPU' : h.device === 'cuda' ? 'GPU' : 'CPU'
        setAi(h.status === 'ok' ? `${name}${size ? ` ${size}` : ''} · ${device}` : `unavailable: ${h.error ?? ''}`)
      })
      .catch((e: Error) => setAi(`unreachable (${e.message})`))
  }, [])

  // pages live in the URL (#/projects, #/annotate, ...) so the browser's back and forward buttons work
  useEffect(() => {
    const onHash = () => setView(viewFromHash())
    window.addEventListener('hashchange', onHash)
    return () => window.removeEventListener('hashchange', onHash)
  }, [])

  const go = (v: View) => {
    if (v === view) return
    if (view === 'annotate' && pending) {
      return setInfo('⚠ Unsaved outline: press Enter to keep it or Esc to discard it before leaving this page.')
    }
    window.location.hash = `/${v}`
  }

  const loadImages = useCallback(async (pid: number) => {
    const list = await api.images(pid)
    setImages(list)
    return list
  }, [])

  const openProject = async (p: Project) => {
    setProject(p)
    setActiveClass(p.classes[0] ?? '')
    const list = await loadImages(p.id)
    setImageId(list[0]?.id ?? null)
  }

  useEffect(() => {
    setSelectedId(null)
    setProposals([])
    setFocusedProposal(null)
    setMissed([])
    setMissedShownFor(null)
    if (imageId == null) return setAnnotations([])
    api.annotations(imageId).then(setAnnotations).catch(fail)
  }, [imageId])

  const refreshCounts = async () => project && (await loadImages(project.id))

  const upload = async (files: FileList | null) => {
    if (!project || !files?.length) return
    try {
      const added = await api.upload(project.id, files)
      const list = await loadImages(project.id)
      if (imageId == null) setImageId(added[0]?.id ?? list[0]?.id ?? null)
      setInfo(`Uploaded ${added.length} image(s)`)
    } catch (e) {
      fail(e)
    }
  }

  const ctx = () => ({ mode, projectId: project?.id ?? null, imageId })

  const onCreate = async (a: AnnotationIn) => {
    if (imageId == null) return
    try {
      const created = await api.createAnnotation(imageId, a)
      setAnnotations((v) => [...v, created])
      void refreshCounts()
    } catch (e) {
      fail(e)
    }
  }

  const onUpdate = async (id: number, patch: Partial<Pick<Annotation, 'bbox' | 'polygon'>>) => {
    try {
      const u = await api.updateAnnotation(id, patch)
      setAnnotations((v) => v.map((x) => (x.id === id ? u : x)))
    } catch (e) {
      fail(e)
    }
  }

  const onDelete = async (id: number) => {
    try {
      await api.deleteAnnotation(id)
      track('delete_annotation', ctx())
      setAnnotations((v) => v.filter((x) => x.id !== id))
      setSelectedId(null)
      void refreshCounts()
    } catch (e) {
      fail(e)
    }
  }

  const setClassOfSelected = async (cls: string) => {
    setActiveClass(cls)
    if (selectedId == null) return
    try {
      const u = await api.updateAnnotation(selectedId, { class_name: cls })
      setAnnotations((v) => v.map((x) => (x.id === selectedId ? u : x)))
    } catch (e) {
      fail(e)
    }
  }

  // once the user labels something, drop "missed" boxes it now accounts for
  useEffect(() => {
    if (!missed.length) return
    const boxes = annotations.map((a) => [a.bbox[0], a.bbox[1], a.bbox[0] + a.bbox[2], a.bbox[1] + a.bbox[3]])
    const overlaps = (m: number[], b: number[]) => {
      const iw = Math.max(0, Math.min(m[2], b[2]) - Math.max(m[0], b[0]))
      const ih = Math.max(0, Math.min(m[3], b[3]) - Math.max(m[1], b[1]))
      return iw * ih >= 0.3 * (m[2] - m[0]) * (m[3] - m[1])
    }
    const left = missed.filter((m) => !boxes.some((b) => overlaps(m.box, b)))
    if (left.length !== missed.length) setMissed(left)
  }, [annotations, missed])

  const autoAnnotate = async () => {
    if (!image || !project) return
    if (!project.classes.length) return setInfo('Add labels first: auto-annotate looks for the labels you define')
    setAutoBusy(true)
    setInfo(`Looking for: ${project.classes.join(', ')}…`)
    try {
      const r = await api.autoAnnotate(image.id, sensitivity)
      setProposals(r.proposals)
      setFocusedProposal(r.proposals.length ? 0 : null)
      track('auto_annotate', ctx(), {
        n: r.proposals.length, n_detected: r.n_detected, n_already: r.n_already_annotated, threshold: sensitivity,
      })
      setInfo(
        r.proposals.length
          ? `${r.proposals.length} proposal(s): review each (Accept / Reject) – the AI can be wrong`
          : r.n_detected
            ? 'Everything the AI found is already annotated'
            : 'The AI found nothing for these labels – try a higher sensitivity or label manually',
      )
    } catch (e) {
      fail(e)
    } finally {
      setAutoBusy(false)
    }
  }

  const resolveProposal = async (i: number, accept: boolean) => {
    const pr = proposals[i]
    if (!pr) return
    if (accept) {
      await onCreate({
        class_name: pr.label, bbox: pr.bbox, polygon: pr.polygon, extra_polygons: (pr.polygons ?? []).slice(1),
        source: 'auto', score: pr.score,
      })
    }
    track(accept ? 'proposal_accept' : 'proposal_reject', ctx(), { label: pr.label, score: pr.score })
    const rest = proposals.filter((_, j) => j !== i)
    setProposals(rest)
    setFocusedProposal(rest.length ? Math.min(i, rest.length - 1) : null)
  }

  const resolveAll = async (accept: boolean) => {
    for (const pr of proposals) {
      if (accept) {
        await onCreate({
          class_name: pr.label, bbox: pr.bbox, polygon: pr.polygon, extra_polygons: (pr.polygons ?? []).slice(1),
          source: 'auto', score: pr.score,
        })
      }
      track(accept ? 'proposal_accept' : 'proposal_reject', ctx(), { label: pr.label, score: pr.score, bulk: true })
    }
    setProposals([])
    setFocusedProposal(null)
  }

  const relabelProposal = (i: number, label: string) => {
    track('proposal_relabel', ctx(), { from: proposals[i]?.label, to: label })
    setProposals((v) => v.map((x, j) => (j === i ? { ...x, label } : x)))
  }

  const switchMode = (m: Mode) => {
    track('mode_switch', ctx(), { to: m })
    setMode(m)
    if (m === 'manual' && tool === 'sam') setTool('polygon')
    if (m === 'assisted' && tool === 'polygon') setTool('box')
  }

  const markDoneAndNext = async () => {
    if (!image) return
    if (pending) {
      track('done_blocked_unsaved', ctx())
      return setInfo('⚠ Unsaved outline on this image: press Enter to keep it or Esc to discard it, then Mark done.')
    }
    if (proposals.length) {
      track('done_blocked_proposals', ctx(), { n: proposals.length })
      return setInfo(`⚠ ${proposals.length} AI proposal(s) not reviewed: Accept or Reject them (or Reject all), then Mark done.`)
    }
    // missed-object check (AI-assisted only, once per image): a second press continues anyway
    if (mode === 'assisted' && checkMissed && missedShownFor !== image.id) {
      try {
        const r = await api.missed(image.id)
        setMissedShownFor(image.id)
        if (r.objects.length) {
          setMissed(r.objects)
          track('missed_shown', ctx(), { n: r.objects.length, n_annotations: annotations.length })
          return setInfo(
            `🟧 The AI sees ${r.objects.length} thing(s) without a label (orange). Click one to outline it, or press Mark done again if they are not objects you need.`,
          )
        }
      } catch {
        /* the check is optional; never block finishing an image on it */
      }
    }
    if (missed.length) track('missed_ignored', ctx(), { n: missed.length })
    track('image_done', ctx(), { n_annotations: annotations.length })
    await flush()
    try {
      await api.setStatus(image.id, 'done')
      const list = await loadImages(image.project_id)
      const idx = list.findIndex((i) => i.id === image.id)
      const next = list.slice(idx + 1).find((i) => i.status === 'todo') ?? list.find((i) => i.status === 'todo')
      setImageId(next?.id ?? image.id)
      if (!next) setInfo('All images are marked done 🎉')
    } catch (e) {
      fail(e)
    }
  }

  const done = images.filter((i) => i.status === 'done').length

  const totalObjects = images.reduce((sum, i) => sum + i.n_annotations, 0)
  const aiState = ai.startsWith('unreachable') || ai.startsWith('unavailable') ? 'down' : ai.startsWith('checking') ? 'wait' : 'ok'

  return (
    <div className="app">
      <nav className="topnav" aria-label="Main">
        <a className="brand" href="#/projects" onClick={(e) => { e.preventDefault(); go('projects') }}>
          <span className="logo">LL</span>
          <span>
            <span className="brand-name">LabelLoop</span>
            <span className="tagline">Image annotation</span>
          </span>
        </a>
        <ol className="flow">
          {([
            ['projects', 'Projects', `${projects.length}`, 'All projects and new ones'],
            ['annotate', 'Annotate', project ? `${done}/${images.length}` : '', 'Label the images of the open project'],
            ['insights', 'Insights', '', 'How much time the AI saved in this project'],
            ['export', 'Export', '', 'Download COCO or YOLO with the images'],
          ] as [View, string, string, string][]).map(([v, label, badge, tip]) => (
            <li key={v}>
              <a href={`#/${v}`} className={view === v ? 'on' : ''} aria-current={view === v ? 'page' : undefined}
                data-tip={tip} onClick={(e) => { e.preventDefault(); go(v) }}>
                {label}{badge && <span className="badge">{badge}</span>}
              </a>
            </li>
          ))}
        </ol>
        <a href="#/help" className={`help-link${view === 'help' ? ' on' : ''}`} onClick={(e) => { e.preventDefault(); go('help') }}>Help</a>
        <span className="spacer" />
        {view === 'annotate' && (
          <div className="seg" role="group" aria-label="Annotation mode">
            <button className={mode === 'assisted' ? 'on' : ''} onClick={() => switchMode('assisted')}
              data-tip="The AI outlines objects and suggests labels">AI-assisted</button>
            <button className={mode === 'manual' ? 'on' : ''} onClick={() => switchMode('manual')}
              data-tip="Draw everything by hand (the baseline)">Manual</button>
          </div>
        )}
        <span className={`status-pill ${aiState}`}
          data-tip={aiState === 'ok' ? 'The AI models are ready' : `The AI is not available: ${ai}. Start the model service and reload.`}>
          <span className="led" /> {aiState === 'ok' ? ai : aiState === 'wait' ? 'Model: checking…' : 'Model: unreachable'}
        </span>
      </nav>

      {view === 'projects' && (
        <ProjectsPage
          projects={projects}
          currentId={project?.id ?? null}
          onOpen={(p) => { void openProject(p); go('annotate') }}
          onCreated={(p) => { setProjects((v) => [...v, p]); void openProject(p); go('annotate') }}
          onDeleted={(id) => {
            setProjects((v) => v.filter((x) => x.id !== id))
            if (project?.id === id) { setProject(null); setImages([]); setImageId(null) }
            setInfo('Project deleted')
          }}
          onError={fail}
        />
      )}
      {view === 'help' && <HelpPage />}
      {(view === 'insights' || view === 'export') && !project && (
        <div className="page">
          <div className="page-head">
            <h1>No project open</h1>
            <p>Open a project first, then come back here.</p>
          </div>
          <button className="full narrow" onClick={() => go('projects')}>Go to Projects</button>
        </div>
      )}
      {view === 'insights' && project && (
        <div className="page">
          <div className="page-head">
            <h1>Insights for {project.name}</h1>
            <p>Measured from your own work in this project. Pauses longer than 30 seconds are not counted.</p>
          </div>
          <Insights project={project} page key={`${project.id}-${done}-${images.length}`} />
          <SiteFooter />
        </div>
      )}
      {view === 'export' && project && <ExportPage project={project} images={images} />}

      {view === 'annotate' && (
      <div className="workspace">
      <aside className="left">
        <section className="card">
          <h2>Project</h2>
          <select value={project?.id ?? ''} onChange={(e) => { const p = projects.find((x) => x.id === Number(e.target.value)); if (p) void openProject(p) }}>
            <option value="" disabled>Select a project…</option>
            {projects.map((p) => <option key={p.id} value={p.id}>{p.name}</option>)}
          </select>
          <button className="linkish" onClick={() => go('projects')}>All projects and new project</button>
          {project && (
            <div className="stats">
              <div><b>{images.length}</b><span>images</span></div>
              <div><b>{done}</b><span>finished</span></div>
              <div><b>{totalObjects}</b><span>objects</span></div>
            </div>
          )}
        </section>
        {project && (
          <section className="card grow">
            <h2>Images <small>{done}/{images.length} finished</small></h2>
            <div className="progress"><span style={{ width: `${images.length ? (100 * done) / images.length : 0}%` }} /></div>
            <label className="btn upload">
              Upload images
              <input type="file" accept="image/*,.tif,.tiff,.dcm,.dicom" multiple hidden onChange={(e) => { void upload(e.target.files); e.target.value = '' }} />
            </label>
            <ul className="images">
              {images.map((i) => (
                <li key={i.id} className={i.id === imageId ? 'cur' : ''} onClick={() => setImageId(i.id)} title={i.source_info ?? i.filename}>
                  <span className={`dot ${i.status}`} />
                  <span className="fn">{i.filename}</span>
                  {i.has_original && <span className="conv" title={`Converted for display: ${i.source_info}. The original is kept and exported.`}>⇄</span>}
                  <span className="n">{i.n_annotations}</span>
                </li>
              ))}
            </ul>
          </section>
        )}
      </aside>

      <main>
        {project && image ? (
          <Canvas
            key={image.id}
            image={image}
            projectId={project.id}
            annotations={annotations}
            classes={project.classes}
            activeClass={activeClass}
            tool={tool}
            mode={mode}
            selectedId={selectedId}
            onCreate={onCreate}
            onUpdate={onUpdate}
            onDelete={onDelete}
            onSelect={setSelectedId}
            onToolChange={setTool}
            onClassIndex={(i) => project.classes[i] && void setClassOfSelected(project.classes[i])}
            onInfo={setInfo}
            onPendingChange={setPending}
            classColors={project.class_colors}
            proposals={proposals}
            focusedProposal={focusedProposal}
            onProposalClick={setFocusedProposal}
            missed={missed}
          />
        ) : (
          <div className="empty">
            <div>
              <b>{project ? 'No images yet' : 'No project selected'}</b>
              <span>{project ? 'Upload images in the left column to start.' : 'Open a project, or create one, on the Projects page.'}</span>
              {!project && <button className="full narrow" onClick={() => go('projects')}>Go to Projects</button>}
            </div>
          </div>
        )}
        <div className="status">{info || (image ? image.filename : '')}</div>
      </main>

      <aside className="right">
        <section className="card">
          <h2>Tools</h2>
          <div className="tools">
            {([
              ['select', 'V', 'Select', 'Select a shape to move its points or change its label'],
              ['sam', 'S', 'AI click', 'Click on an object and the AI outlines it'],
              ['box', 'B', mode === 'assisted' ? 'AI box' : 'Box', mode === 'assisted' ? 'Drag a box around an object and the AI outlines it' : 'Draw a box by hand'],
              ['polygon', 'P', 'Polygon', 'Click around the object point by point'],
            ] as [Tool, string, string, string][]).map(([t, k, label, tip]) => (
              <button key={t} className={tool === t ? 'on' : ''} disabled={t === 'sam' && mode === 'manual'} onClick={() => setTool(t)}
                data-tip={tip}>
                {label} <kbd>{k}</kbd>
              </button>
            ))}
          </div>
        </section>
        {mode === 'assisted' && project && image && (
          <section className="card auto">
            <h2>AI tools</h2>
            <button className="ai" disabled={autoBusy || !project.classes.length} onClick={() => void autoAnnotate()}
              title="Finds objects of your labels in this image and outlines them. You review each one.">
              {autoBusy ? 'Searching…' : 'Auto-annotate this image'}
            </button>
            <label title="Lower = finds more, including more wrong proposals">
              Sensitivity
              <select value={sensitivity} onChange={(e) => setSensitivity(Number(e.target.value))}>
                <option value={0.1}>high</option>
                <option value={0.2}>normal</option>
                <option value={0.35}>strict</option>
              </select>
            </label>
            {proposals.length > 0 && (
              <>
                <ul className="props">
                  {proposals.map((pr, i) => (
                    <li key={i} className={i === focusedProposal ? 'cur' : ''} onClick={() => setFocusedProposal(i)}>
                      <span className="sw" style={{ background: colorOf(project.classes, pr.label, project.class_colors) }} />
                      <select value={pr.label} onClick={(e) => e.stopPropagation()} onChange={(e) => relabelProposal(i, e.target.value)}>
                        {project.classes.map((c) => <option key={c} value={c}>{c}</option>)}
                      </select>
                      <small>{Math.round(pr.score * 100)}%</small>
                      <button title="Accept" className="ok" onClick={(e) => { e.stopPropagation(); void resolveProposal(i, true) }}>✓</button>
                      <button title="Reject" className="no" onClick={(e) => { e.stopPropagation(); void resolveProposal(i, false) }}>✗</button>
                    </li>
                  ))}
                </ul>
                <div className="row">
                  <button onClick={() => void resolveAll(true)}>Accept all</button>
                  <button onClick={() => void resolveAll(false)}>Reject all</button>
                </div>
              </>
            )}
          </section>
        )}
        <section className="card">
          <h2>Labels</h2>
          {project && (
            <LabelEditor
              project={project}
              activeClass={activeClass}
              version={annotations.length + images.reduce((s, i) => s + i.n_annotations, 0)}
              onPick={(c) => void setClassOfSelected(c)}
              onProjectChange={(p) => {
                setProject(p)
                setProjects((v) => v.map((x) => (x.id === p.id ? p : x)))
                if (!p.classes.includes(activeClass)) setActiveClass(p.classes[0] ?? '')
              }}
              onAnnotationsChanged={() => {
                if (imageId != null) api.annotations(imageId).then(setAnnotations).catch(fail)
                void refreshCounts()
              }}
              onError={fail}
            />
          )}
        </section>
        <section className="card">
          <h2>Objects in this image <small>{annotations.length}</small></h2>
          {annotations.length === 0 && <p className="muted">None yet.</p>}
          <ul className="anns">
            {annotations.map((a) => (
              <li key={a.id} className={a.id === selectedId ? 'cur' : ''} onClick={() => { setTool('select'); setSelectedId(a.id) }}>
                <span className="sw" style={{ background: colorOf(project?.classes ?? [], a.class_name, project?.class_colors) }} />
                {a.class_name} <small>{a.source}</small>
                <button className="x" title="Delete (Del)" onClick={(e) => { e.stopPropagation(); void onDelete(a.id) }}>×</button>
              </li>
            ))}
          </ul>
          <button className="primary" disabled={!image} onClick={markDoneAndNext}
            data-tip="Saves this image as finished and opens the next one">Mark done &amp; next image</button>
          {mode === 'assisted' && (
            <label className="chk">
              <input type="checkbox" checked={checkMissed} onChange={(e) => setCheckMissed(e.target.checked)} /> Check for missed objects first
            </label>
          )}
        </section>
        <details className="card help">
          <summary>Help and shortcuts</summary>
          <p>
            <b>AI box:</b> drag a tight box around one object. Click to add a missed part, right-click or Shift-click to remove a wrong part. <kbd>Enter</kbd> save, <kbd>Backspace</kbd> undo click, <kbd>Esc</kbd> discard.
            <br /><b>AI click:</b> left click = include, right click = exclude.
            <br /><b>Labels:</b> the AI suggests a label while you outline. It sets the label by itself only after it has been reliable on your earlier labels. Click a suggestion or press <kbd>1–9</kbd>.
            <br /><b>Auto-annotate:</b> finds objects of your labels in the image. Accept ✓ or reject ✗ each one.
            <br /><b>View:</b> mouse wheel = zoom, <kbd>Space</kbd>+drag = move, <kbd>0</kbd> = fit to screen.
            <br /><b>Edit:</b> click a shape, drag its points to correct it, <kbd>Del</kbd> deletes it, <kbd>1–9</kbd> changes its label.
          </p>
        </details>
      </aside>
      </div>
      )}
    </div>
  )
}

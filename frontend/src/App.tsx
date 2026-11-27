import { useCallback, useEffect, useMemo, useState } from 'react'
import { api } from './api'
import Canvas, { colorOf } from './Canvas'
import LabelEditor from './LabelEditor'
import { flush, track } from './telemetry'
import type { Annotation, AnnotationIn, ImageRec, Mode, Project, Tool } from './types'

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
  const [newName, setNewName] = useState('')
  const [newClasses, setNewClasses] = useState('')
  const [onlyDone, setOnlyDone] = useState(false)

  const image = useMemo(() => images.find((i) => i.id === imageId) ?? null, [images, imageId])
  const fail = (e: unknown) => setInfo(`Error: ${(e as Error).message}`)

  useEffect(() => {
    api.projects().then(setProjects).catch(fail)
    api
      .aiHealth()
      .then((h) => {
        const size = h.model_id?.match(/hiera-([a-z-]+)$/)?.[1] // tiny | small | base-plus | large
        setAi(h.status === 'ok' ? `${h.backend}${size ? ` ${size}` : ''} on ${h.device}` : `unavailable: ${h.error ?? ''}`)
      })
      .catch((e: Error) => setAi(`unreachable (${e.message})`))
  }, [])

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
    if (imageId == null) return setAnnotations([])
    api.annotations(imageId).then(setAnnotations).catch(fail)
  }, [imageId])

  const refreshCounts = async () => project && (await loadImages(project.id))

  const createProject = async () => {
    const classes = newClasses.split(',').map((c) => c.trim()).filter(Boolean)
    if (!newName.trim()) return setInfo('Give the project a name (labels can be added now or later)')
    try {
      const p = await api.createProject(newName.trim(), classes)
      setProjects((v) => [...v, p])
      setNewName('')
      setNewClasses('')
      await openProject(p)
    } catch (e) {
      fail(e)
    }
  }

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

  return (
    <div className="app">
      <header>
        <h1>LabelLoop</h1>
        <div className="seg" role="group" aria-label="Annotation mode">
          <button className={mode === 'assisted' ? 'on' : ''} onClick={() => switchMode('assisted')}>AI-assisted</button>
          <button className={mode === 'manual' ? 'on' : ''} onClick={() => switchMode('manual')}>Manual</button>
        </div>
        <span className="badge" title="Model service status">AI: {ai}</span>
        <span className="spacer" />
        {project && (
          <>
            <label className="chk"><input type="checkbox" checked={onlyDone} onChange={(e) => setOnlyDone(e.target.checked)} /> only “done” images</label>
            {(['coco', 'yolo', 'yolo-seg'] as const).map((f) => (
              <a key={f} className="btn" href={api.exportUrl(project.id, f, onlyDone)} download>Export {f.toUpperCase()}</a>
            ))}
          </>
        )}
      </header>

      <aside className="left">
        <h2>Project</h2>
        <select value={project?.id ?? ''} onChange={(e) => { const p = projects.find((x) => x.id === Number(e.target.value)); if (p) void openProject(p) }}>
          <option value="" disabled>Select a project…</option>
          {projects.map((p) => <option key={p.id} value={p.id}>{p.name}</option>)}
        </select>
        <details>
          <summary>New project</summary>
          <input placeholder="Name" value={newName} onChange={(e) => setNewName(e.target.value)} />
          <input placeholder="Labels, comma separated (optional)" value={newClasses} onChange={(e) => setNewClasses(e.target.value)} />
          <button onClick={createProject}>Create</button>
        </details>
        {project && (
          <>
            <label className="btn upload">
              + Upload images
              <input type="file" accept="image/*,.tif,.tiff,.dcm,.dicom" multiple hidden onChange={(e) => { void upload(e.target.files); e.target.value = '' }} />
            </label>
            <h2>Images <small>{done}/{images.length} done</small></h2>
            <ul className="images">
              {images.map((i) => (
                <li key={i.id} className={i.id === imageId ? 'cur' : ''} onClick={() => setImageId(i.id)} title={i.source_info ?? undefined}>
                  <span className={`dot ${i.status}`} />
                  <span className="fn">{i.filename}</span>
                  {i.has_original && <span className="conv" title={`Converted for display: ${i.source_info}. The original is kept and exported.`}>⇄</span>}
                  <span className="n">{i.n_annotations}</span>
                </li>
              ))}
            </ul>
          </>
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
          />
        ) : (
          <div className="empty">{project ? 'Upload images to start' : 'Create or select a project'}</div>
        )}
        <div className="status">{info}</div>
      </main>

      <aside className="right">
        <h2>Tools</h2>
        <div className="tools">
          {([
            ['select', 'V', 'Select / edit'],
            ['sam', 'S', 'AI click'],
            ['box', 'B', mode === 'assisted' ? 'AI box' : 'Box'],
            ['polygon', 'P', 'Polygon'],
          ] as [Tool, string, string][]).map(([t, k, label]) => (
            <button key={t} className={tool === t ? 'on' : ''} disabled={t === 'sam' && mode === 'manual'} onClick={() => setTool(t)}>
              {label} <kbd>{k}</kbd>
            </button>
          ))}
        </div>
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
        <h2>Annotations <small>{annotations.length}</small></h2>
        <ul className="anns">
          {annotations.map((a) => (
            <li key={a.id} className={a.id === selectedId ? 'cur' : ''} onClick={() => { setTool('select'); setSelectedId(a.id) }}>
              <span className="sw" style={{ background: colorOf(project?.classes ?? [], a.class_name, project?.class_colors) }} />
              {a.class_name} <small>{a.source}</small>
              <button className="x" title="Delete (Del)" onClick={(e) => { e.stopPropagation(); void onDelete(a.id) }}>×</button>
            </li>
          ))}
        </ul>
        <button className="primary" disabled={!image} onClick={markDoneAndNext}>Mark done &amp; next image</button>
        <p className="help">
          <b>AI box (recommended):</b> drag a tight box around one object, then click to add a missed part, right-click/Shift to remove a wrong part. <kbd>Enter</kbd> accept, <kbd>Backspace</kbd> undo click, <kbd>Esc</kbd> discard.
          <br /><b>AI click:</b> left = include, right/Shift = exclude.
          <br /><b>View:</b> wheel/pinch = zoom at cursor, <kbd>Space</kbd>+drag or middle-drag = pan, <kbd>0</kbd> = fit, <kbd>+</kbd>/<kbd>−</kbd> zoom.
          <br /><b>Select:</b> click a shape, drag its vertices to correct it, <kbd>Del</kbd> removes it, <kbd>1–9</kbd> changes its class.
        </p>
      </aside>
    </div>
  )
}

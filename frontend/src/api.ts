import type {
  Annotation, AnnotationIn, ClickPt, ImageRec, Insights, LabelStat, MissedObject, Project, Proposal, SegmentResult,
  SuggestResult,
} from './types'

async function req<T>(path: string, init?: RequestInit): Promise<T> {
  const res = await fetch(`/api${path}`, init)
  if (!res.ok) {
    let detail = res.statusText
    try {
      const j = await res.json()
      detail = typeof j.detail === 'string' ? j.detail : JSON.stringify(j.detail)
    } catch {
      /* body was not JSON */
    }
    throw new Error(detail)
  }
  return res.status === 204 ? (undefined as T) : ((await res.json()) as T)
}

const json = (method: string, body: unknown): RequestInit => ({
  method,
  headers: { 'Content-Type': 'application/json' },
  body: JSON.stringify(body),
})

export const api = {
  projects: () => req<Project[]>('/projects'),
  createProject: (name: string, classes: string[]) => req<Project>('/projects', json('POST', { name, classes })),
  updateClasses: (id: number, classes: string[]) => req<Project>(`/projects/${id}`, json('PATCH', { classes })),
  labelStats: (id: number) => req<LabelStat[]>(`/projects/${id}/labels`),
  addLabel: (id: number, name: string, color?: string) => req<Project>(`/projects/${id}/labels`, json('POST', { name, color })),
  updateLabel: (id: number, label: string, body: { new_name?: string; color?: string }) =>
    req<Project>(`/projects/${id}/labels/${encodeURIComponent(label)}`, json('PATCH', body)),
  deleteLabel: (id: number, label: string, opts: { reassign_to?: string; delete_annotations?: boolean } = {}) => {
    const q = new URLSearchParams()
    if (opts.reassign_to) q.set('reassign_to', opts.reassign_to)
    if (opts.delete_annotations) q.set('delete_annotations', 'true')
    return req<Project>(`/projects/${id}/labels/${encodeURIComponent(label)}?${q}`, { method: 'DELETE' })
  },
  reorderLabels: (id: number, classes: string[]) => req<Project>(`/projects/${id}/labels/order`, json('PUT', { classes })),
  images: (projectId: number) => req<ImageRec[]>(`/projects/${projectId}/images`),
  upload: (projectId: number, files: FileList) => {
    const fd = new FormData()
    Array.from(files).forEach((f) => fd.append('files', f))
    return req<ImageRec[]>(`/projects/${projectId}/images`, { method: 'POST', body: fd })
  },
  imageUrl: (imageId: number) => `/api/images/${imageId}/file`,
  setStatus: (imageId: number, status: 'todo' | 'done') => req<ImageRec>(`/images/${imageId}/status`, json('PUT', { status })),
  annotations: (imageId: number) => req<Annotation[]>(`/images/${imageId}/annotations`),
  createAnnotation: (imageId: number, a: AnnotationIn) => req<Annotation>(`/images/${imageId}/annotations`, json('POST', a)),
  updateAnnotation: (id: number, patch: Partial<Pick<Annotation, 'class_name' | 'bbox' | 'polygon' | 'extra_polygons'>>) =>
    req<Annotation>(`/annotations/${id}`, json('PATCH', patch)),
  deleteAnnotation: (id: number) => req<void>(`/annotations/${id}`, { method: 'DELETE' }),
  deleteProject: (id: number) => req<void>(`/projects/${id}`, { method: 'DELETE' }),
  segment: (imageId: number, points: ClickPt[], box?: number[]) =>
    req<SegmentResult>('/ai/segment', json('POST', { image_id: imageId, points, box: box ?? null })),
  suggest: (imageId: number, box: number[]) => req<SuggestResult>('/ai/suggest', json('POST', { image_id: imageId, box })),
  autoAnnotate: (imageId: number, threshold: number) =>
    req<{ proposals: Proposal[]; n_detected: number; n_already_annotated: number }>(
      '/ai/auto-annotate', json('POST', { image_id: imageId, threshold })),
  missed: (imageId: number) => req<{ objects: MissedObject[] }>('/ai/missed', json('POST', { image_id: imageId })),
  insights: (projectId: number) => req<Insights>(`/projects/${projectId}/insights`),
  aiHealth: () =>
    req<{ status: string; backend: string | null; device: string | null; model_id?: string | null; error?: string | null }>('/ai/health'),
  exportUrl: (projectId: number, format: 'coco' | 'yolo' | 'yolo-seg', onlyDone: boolean) =>
    `/api/projects/${projectId}/export?format=${format}&only_done=${onlyDone}`,
}

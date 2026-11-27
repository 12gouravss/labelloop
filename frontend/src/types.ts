export interface Project {
  id: number
  name: string
  classes: string[] // user-defined labels, in hotkey order
  class_colors?: Record<string, string>
}

export interface LabelStat {
  name: string
  color: string | null
  count: number
}

export interface ImageRec {
  id: number
  project_id: number
  filename: string
  width: number
  height: number
  status: 'todo' | 'done'
  n_annotations: number
  source_info?: string | null // how the upload was read/converted (e.g. "TIFF uint16, 1 band(s)")
  has_original?: boolean // true when the display copy was converted and the original file is kept
}

export interface Annotation {
  id: number
  image_id: number
  class_name: string
  bbox: number[] // [x, y, w, h]
  polygon: number[][] // [[x, y], ...] main (largest) piece
  extra_polygons: number[][][] // further pieces of an occluded object
  source: string
  score: number | null
}

export type AnnotationIn = Omit<Annotation, 'id' | 'image_id'>

export interface ClickPt {
  x: number
  y: number
  label: 0 | 1
}

export interface SegmentResult {
  polygon: number[][]
  polygons?: number[][][] // all pieces, largest first
  bbox: number[]
  score: number | null
  empty: boolean
  backend: string
  embedding_cached?: boolean
  latency_ms?: { encode: number; decode: number }
}

export type Tool = 'select' | 'sam' | 'box' | 'polygon'
export type Mode = 'manual' | 'assisted'

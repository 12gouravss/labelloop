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

export interface Effort {
  objects: number
  images: number
  minutes: number
  seconds_per_object: number
  actions_per_object: number
}

export interface Insights {
  images: { total: number; done: number }
  objects: { total: number; per_label: Record<string, number> }
  outline_source: { ai_outline: number; auto_annotate: number; drawn_by_hand: number }
  effort: { manual?: Effort; assisted?: Effort }
  saving: { time: number | null; actions: number | null } | null
  label_suggestion: { n: number; correct: number | null; blocks: { objects: string; correct: number }[]; set_by_ai: number; set_by_ai_correct: number }
  auto_annotate: { runs: number; accepted: number; rejected: number }
  missed_check: { checks_with_flags: number; flags: number; outlined_from_flag: number }
}

export interface Suggestion {
  label: string
  p: number
}

export interface SuggestResult {
  suggestions: Suggestion[]
  confident: boolean // safe to use without asking (high probability and a clear lead)
  n_exemplars: number
  calibration?: {
    method: 'names' | 'examples' | 'blend' // what the AI relies on in this project
    accuracy: Record<string, number> // checked on the project's own labels
    auto_threshold: number | null // null: never sets a label by itself (yet)
    reason: string
  }
  maybe_new_label?: boolean // no existing label fits well: perhaps add a new one
  label_match?: number | null
  exemplar_sim?: number | null
}

export interface Proposal {
  label: string
  score: number
  box: number[] // [x1, y1, x2, y2] from the detector
  bbox: number[] // [x, y, w, h] of the SAM 2 outline
  polygon: number[][]
  polygons?: number[][][]
}

export interface MissedObject {
  score: number
  label?: string // which of the project's labels it looks like
  box: number[] // [x1, y1, x2, y2]
}

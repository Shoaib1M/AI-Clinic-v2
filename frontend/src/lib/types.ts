export type Role = 'doctor' | 'frontdesk'
export type User = { id: string; username: string; full_name: string; role: Role; specialty?: string | null }
export type Status = 'scheduled' | 'checked_in' | 'in_consultation' | 'completed' | 'cancelled' | 'no_show'
export type TriageLevel = 'emergency' | 'urgent' | 'routine'

export type Patient = {
  id: string
  code: string
  full_name: string
  phone: string
  sex: 'M' | 'F'
  birth_year: number
  age: number
  email?: string | null
  allergies?: string | null
  visits?: Appointment[]
}

export type DiffItem = { condition: string; icd10?: string; severity: number; probability: number }

export type Triage = {
  level: TriageLevel
  urgent_probability: number
  critical_probability: number
  flags: { rule: string; level: TriageLevel; message: string }[]
  reason: string
}

export type TranscriptEntry =
  | { kind: 'complaint'; text: string; chief_text?: string; source: string; chief: string; positives: string[]; negatives: string[]; at: string }
  | { kind: 'answer'; group: string; prompt: string; tokens: string[]; answer_text: string; eig: number | null; at: string }

export type NoteDiff = { condition: string; probability: number; supporting: string[]; against: string[]; comment: string }
export type Fact = { id: string; text: string }

export type Intake = {
  status: 'pending' | 'in_progress' | 'completed'
  started_at?: string
  completed_at?: string
  questions_answered?: number
  complaint_text?: string
  complaint_source?: string
  transcript?: TranscriptEntry[]
  belief_trace?: { step: number; entropy: number; top: DiffItem[]; triage: TriageLevel }[]
  result?: {
    differential: DiffItem[]
    triage: Triage
    stop_reason: string
    questions: number
    entropy: number
    refer: boolean
    model: string
  }
  summary?: {
    note: { headline: string; history: string; differential: NoteDiff[]; consider_asking: string[] }
    source: string
    generated_at: string
    facts: Fact[]
    negatives: Fact[]
    knowledge: Record<string, Fact[]>
  } | null
}

export type Appointment = {
  id: string
  code: string
  starts_at: string
  duration_min: number
  visit_type: 'consultation' | 'follow_up' | 'urgent'
  reason: string
  status: Status
  triage_level: TriageLevel | null
  patient: { id: string; code: string; full_name: string; phone: string; sex: 'M' | 'F'; age: number } | null
  doctor: { id: string; full_name: string } | null
  intake_status: 'none' | 'pending' | 'in_progress' | 'completed'
  top_condition: string | null
  final_diagnosis: { condition: string | null; other_text: string | null; ai_rank: number | null } | null
  prescription_id: string | null
  intake?: Intake | null
  intake_link?: string | null
  intake_token?: string
  notes?: string
  history?: Appointment[]
}

export type QuestionField = {
  code: string
  question: string
  kind: 'yes_no' | 'scale' | 'single' | 'multi'
  options?: { value: string; label: string }[]
  searchable?: boolean
  none_value?: string
  min?: number
  max?: number
}
export type QuestionCard = {
  group: string
  kind: 'yes_no' | 'details' | 'choice'
  prompt: string
  is_history: boolean
  fields?: QuestionField[]
}
export type PublicIntake = {
  status: 'pending' | 'in_progress' | 'completed'
  first_name: string
  starts_at: string
  questions_answered: number
  max_questions: number
  complaints?: { group: string; label: string }[]
  question?: QuestionCard
  can_undo?: boolean
}

export type Metrics = { top1: number; top3: number; top5: number; nll: number; ece: number }
export type AgentSummary = Metrics & {
  mean_questions: number
  median_questions: number
  urgent_recall: number
  missed_urgent_rate: number
  over_triage_rate: number
  refer_rate: number
  top1_when_not_referred: number | null
  stop_reasons: Record<string, number>
}
export type ModelCard = {
  run: string
  arch: string
  params: number
  temperature: number
  inputs: number
  groups: number
  classes: number
  dataset: string
  validation: Record<string, { raw: Metrics; calibrated: Metrics }>
  comparison: Record<string, { full: Metrics; initial: Metrics; partial: Metrics; latency_ms: number; agent: AgentSummary }>
  conditions: { name: string; icd10: string; severity: number }[]
  evaluation: {
    patients: number
    policies: Record<string, AgentSummary>
    curves: Record<string, number[]>
  } | null
  policy: { confidence: number; max_questions: number; refer_below: number; urgent_threshold: number; critical_threshold: number }
}

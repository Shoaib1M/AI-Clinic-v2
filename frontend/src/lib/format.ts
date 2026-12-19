import type { Status, TriageLevel } from './types'

export const CLINIC_TZ = 'Asia/Kolkata'

export const pct = (v: number | null | undefined, digits = 0) =>
  v === null || v === undefined ? '—' : `${(v * 100).toFixed(digits)}%`

export const time = (iso: string) =>
  new Date(iso).toLocaleTimeString('en-IN', { hour: '2-digit', minute: '2-digit', hour12: false, timeZone: CLINIC_TZ })

export const date = (iso: string) =>
  new Date(iso).toLocaleDateString('en-IN', { day: 'numeric', month: 'short', year: 'numeric', timeZone: CLINIC_TZ })

export const dayLabel = (iso: string) =>
  new Date(iso).toLocaleDateString('en-IN', { weekday: 'short', day: 'numeric', month: 'short', timeZone: CLINIC_TZ })

export const dateTime = (iso: string) => `${dayLabel(iso)}, ${time(iso)}`

/** YYYY-MM-DD of a date in the clinic's time zone. */
export const isoDay = (d: Date) => d.toLocaleDateString('en-CA', { timeZone: CLINIC_TZ })

export const initials = (name: string) =>
  name
    .replace(/^Dr\.?\s+/i, '')
    .split(/\s+/)
    .map((p) => p[0])
    .slice(0, 2)
    .join('')
    .toUpperCase()

export const STATUS_LABEL: Record<Status, string> = {
  scheduled: 'Scheduled',
  checked_in: 'Checked in',
  in_consultation: 'In consultation',
  completed: 'Completed',
  cancelled: 'Cancelled',
  no_show: 'No-show',
}

export const STATUS_TONE: Record<Status, string> = {
  scheduled: 'outline',
  checked_in: 'blue',
  in_consultation: 'amber',
  completed: 'green',
  cancelled: '',
  no_show: '',
}

export const TRIAGE_TONE: Record<TriageLevel, string> = { emergency: 'red', urgent: 'amber', routine: 'green' }

export const STOP_REASON: Record<string, string> = {
  confident: 'Confident: top condition passed the stopping threshold',
  question_budget_reached: 'Question budget reached',
  no_informative_question: 'No remaining question was informative enough',
  emergency_red_flag: 'Stopped early: emergency red flag',
}

export const VISIT_TYPE: Record<string, string> = { consultation: 'Consultation', follow_up: 'Follow-up', urgent: 'Urgent' }

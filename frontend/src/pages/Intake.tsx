import { useMemo, useState } from 'react'
import { useParams } from 'react-router-dom'
import { useMutation, useQuery, useQueryClient } from '@tanstack/react-query'
import { ArrowLeft, Check } from 'lucide-react'
import { api, ApiError } from '../lib/api'
import { dateTime } from '../lib/format'
import type { PublicIntake, QuestionCard, QuestionField } from '../lib/types'
import { Logo } from '../components/ui'

export default function IntakePage() {
  const { token = '' } = useParams()
  const qc = useQueryClient()
  const key = ['intake', token]
  const q = useQuery({ queryKey: key, queryFn: () => api.get<PublicIntake>(`/api/intake/${token}`), retry: false })
  const set = (v: PublicIntake) => qc.setQueryData(key, v)
  const [error, setError] = useState<string | null>(null)
  const onError = (e: unknown) => setError(e instanceof ApiError ? e.message : 'Something went wrong')

  const start = useMutation({
    mutationFn: (body: { text?: string; picked?: string }) => api.post<PublicIntake>(`/api/intake/${token}/start`, body),
    onSuccess: (v) => { setError(null); set(v) },
    onError,
  })
  const answer = useMutation({
    mutationFn: (body: Record<string, unknown>) => api.post<PublicIntake>(`/api/intake/${token}/answer`, body),
    onSuccess: (v) => { setError(null); set(v) },
    onError,
  })
  const undo = useMutation({
    mutationFn: () => api.post<PublicIntake>(`/api/intake/${token}/undo`),
    onSuccess: set,
    onError,
  })

  if (q.isLoading) return <Wrap><p className="muted">Loading…</p></Wrap>
  if (q.error)
    return (
      <Wrap>
        <h1>This link is not available</h1>
        <p className="muted" style={{ marginTop: 10 }}>{(q.error as ApiError).message}</p>
      </Wrap>
    )
  const v = q.data!
  const busy = start.isPending || answer.isPending || undo.isPending
  const progress = v.status === 'completed' ? 1 : Math.min(0.95, (v.questions_answered + 1) / (v.max_questions * 0.45))

  return (
    <Wrap progress={v.status === 'pending' ? 0.03 : progress}>
      {v.status === 'pending' && <Complaint first={v.first_name} when={v.starts_at} complaints={v.complaints ?? []} busy={busy} onStart={(b) => start.mutate(b)} />}
      {v.status === 'in_progress' && v.question && (
        <>
          <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', marginBottom: 18 }}>
            <span className="eyebrow">{v.question.is_history ? 'Medical history' : 'Symptoms'} · question {v.questions_answered + 1}</span>
            {v.can_undo && (
              <button className="btn sm ghost" disabled={busy} onClick={() => undo.mutate()}>
                <ArrowLeft size={14} /> Back
              </button>
            )}
          </div>
          <Question key={v.question.group} card={v.question} busy={busy} onAnswer={(body) => answer.mutate({ group: v.question!.group, ...body })} />
        </>
      )}
      {v.status === 'completed' && (
        <div style={{ textAlign: 'center', padding: '20px 0' }}>
          <div style={{ width: 56, height: 56, borderRadius: '50%', background: 'var(--green-soft)', color: 'var(--green)', display: 'grid', placeItems: 'center', margin: '0 auto 18px' }}>
            <Check size={28} />
          </div>
          <h1>Thank you, {v.first_name}.</h1>
          <p className="muted" style={{ marginTop: 10, maxWidth: '42ch', marginInline: 'auto' }}>
            Your answers have been sent to the clinic. The doctor will review them before your visit. If you feel much
            worse while waiting, tell the front desk straight away or call your local emergency number.
          </p>
        </div>
      )}
      {error && <div className="error-box" style={{ marginTop: 16 }} role="alert">{error}</div>}
    </Wrap>
  )
}

function Wrap({ children, progress }: { children: React.ReactNode; progress?: number }) {
  return (
    <div className="intake-wrap">
      <div style={{ width: 'min(620px, 100%)', display: 'flex', justifyContent: 'space-between', alignItems: 'center', margin: '0 0 16px' }}>
        <Logo compact />
        <span className="muted" style={{ fontSize: 12 }}>Pre-visit questionnaire</span>
      </div>
      <main className="intake-card">
        {progress !== undefined && <div className="progress" style={{ marginBottom: 26 }} aria-hidden><i style={{ width: `${progress * 100}%` }} /></div>}
        {children}
      </main>
      <p className="faint" style={{ fontSize: 12, marginTop: 16, maxWidth: 560, textAlign: 'center' }}>
        This questionnaire helps your doctor prepare. It does not give a diagnosis. In an emergency call your local emergency number.
      </p>
    </div>
  )
}

function Complaint({ first, when, complaints, busy, onStart }: {
  first: string; when: string; complaints: { group: string; label: string }[]; busy: boolean
  onStart: (b: { text?: string; picked?: string }) => void
}) {
  const [text, setText] = useState('')
  const [picked, setPicked] = useState<string | null>(null)
  return (
    <form onSubmit={(e) => { e.preventDefault(); onStart(picked ? { picked } : { text }) }}>
      <span className="eyebrow">Appointment · {dateTime(when)}</span>
      <h1 style={{ marginTop: 12 }}>Hi {first}, what brings you in today?</h1>
      <p className="muted" style={{ marginTop: 8 }}>Describe your main symptom in your own words. A few short questions follow; it takes about two minutes.</p>
      <textarea
        className="textarea"
        style={{ marginTop: 18, minHeight: 110, fontSize: 15 }}
        placeholder="e.g. I've had a cough and a fever since Monday"
        value={text}
        onChange={(e) => { setText(e.target.value); setPicked(null) }}
        maxLength={600}
        aria-label="Main symptom"
      />
      <div className="eyebrow plain" style={{ margin: '20px 0 10px' }}>Or pick the closest</div>
      <div className="chips">
        {complaints.slice(0, 12).map((c) => (
          <button type="button" key={c.group} className="chip" aria-pressed={picked === c.group} onClick={() => { setPicked(c.group); setText('') }}>
            {c.label}
          </button>
        ))}
      </div>
      <button className="btn primary lg" style={{ width: '100%', marginTop: 24 }} disabled={busy || (!text.trim() && !picked)}>
        {busy ? 'Starting…' : 'Continue'}
      </button>
    </form>
  )
}

function Question({ card, busy, onAnswer }: { card: QuestionCard; busy: boolean; onAnswer: (b: Record<string, unknown>) => void }) {
  if (card.kind === 'yes_no')
    return (
      <>
        <h1>{card.prompt}</h1>
        <div className="answer-grid" style={{ marginTop: 26 }}>
          <button className="answer-btn" disabled={busy} onClick={() => onAnswer({ present: true })}>Yes</button>
          <button className="answer-btn" disabled={busy} onClick={() => onAnswer({ present: false })}>No</button>
        </div>
      </>
    )
  return <DetailForm card={card} busy={busy} onAnswer={onAnswer} />
}

function DetailForm({ card, busy, onAnswer }: { card: QuestionCard; busy: boolean; onAnswer: (b: Record<string, unknown>) => void }) {
  const [values, setValues] = useState<Record<string, unknown>>({})
  const setV = (code: string, v: unknown) => setValues((s) => ({ ...s, [code]: v }))
  return (
    <form onSubmit={(e) => { e.preventDefault(); onAnswer({ values }) }}>
      <h1>{card.prompt}</h1>
      <p className="muted" style={{ marginTop: 6 }}>Answer what applies. Skip anything you are unsure about.</p>
      <div className="grid" style={{ gap: 22, marginTop: 22 }}>
        {(card.fields ?? []).map((f) => <FieldInput key={f.code} f={f} value={values[f.code]} onChange={(v) => setV(f.code, v)} />)}
      </div>
      <button className="btn primary lg" style={{ width: '100%', marginTop: 26 }} disabled={busy}>
        {busy ? 'Saving…' : 'Continue'}
      </button>
    </form>
  )
}

function FieldInput({ f, value, onChange }: { f: QuestionField; value: unknown; onChange: (v: unknown) => void }) {
  const [filter, setFilter] = useState('')
  const options = useMemo(
    () => (f.options ?? []).filter((o) => !filter || o.label.toLowerCase().includes(filter.toLowerCase())),
    [f.options, filter],
  )
  const label = <div style={{ fontWeight: 600, marginBottom: 10 }}>{f.question}</div>
  if (f.kind === 'yes_no')
    return (
      <div>
        {label}
        <div className="segmented">
          <button type="button" aria-pressed={value === true} onClick={() => onChange(true)}>Yes</button>
          <button type="button" aria-pressed={value === false} onClick={() => onChange(false)}>No</button>
        </div>
      </div>
    )
  if (f.kind === 'scale')
    return (
      <div>
        {label}
        <div className="scale" role="group" aria-label={f.question}>
          {Array.from({ length: 11 }).map((_, i) => (
            <button type="button" key={i} aria-pressed={value === i} onClick={() => onChange(i)}>{i}</button>
          ))}
        </div>
        <div style={{ display: 'flex', justifyContent: 'space-between', fontSize: 11.5, color: 'var(--faint)', marginTop: 4 }}>
          <span>none</span><span>worst imaginable</span>
        </div>
      </div>
    )
  const multi = f.kind === 'multi'
  const selected = multi ? ((value as string[]) ?? []) : value
  const toggle = (v: string) => {
    if (!multi) return onChange(selected === v ? undefined : v)
    const arr = selected as string[]
    onChange(arr.includes(v) ? arr.filter((x) => x !== v) : [...arr, v])
  }
  return (
    <div>
      {label}
      {f.searchable && (
        <input className="input" style={{ marginBottom: 8 }} placeholder="Search…" value={filter} onChange={(e) => setFilter(e.target.value)} aria-label={`Search ${f.question}`} />
      )}
      <div className="option-list">
        {options.map((o) => {
          const on = multi ? (selected as string[]).includes(o.value) : selected === o.value
          return (
            <button type="button" key={o.value} className="chip" aria-pressed={on} onClick={() => toggle(o.value)}>
              {o.label}
            </button>
          )
        })}
      </div>
    </div>
  )
}

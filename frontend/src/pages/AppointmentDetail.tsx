import { Fragment, useEffect, useMemo, useRef, useState, type ReactNode } from 'react'
import { Link, useParams } from 'react-router-dom'
import { useMutation, useQuery, useQueryClient } from '@tanstack/react-query'
import { QRCodeSVG } from 'qrcode.react'
import { AlertTriangle, Copy, Download, RefreshCw, Send, Sparkles, Trash2 } from 'lucide-react'
import { useAuth, useToast } from '../context/AppContext'
import { api, ApiError } from '../lib/api'
import { dateTime, pct, STOP_REASON, VISIT_TYPE } from '../lib/format'
import type { Appointment, DiffItem, Fact, Intake, Status } from '../lib/types'
import { ErrorBox, Field, Loading, StatusBadge, TriageBadge } from '../components/ui'
import { IntakeBadge } from './Clinic'

export default function AppointmentDetail() {
  const { id = '' } = useParams()
  const { user } = useAuth()
  const q = useQuery({
    queryKey: ['appointment', id],
    queryFn: () => api.get<Appointment>(`/api/appointments/${id}`),
    refetchInterval: (query) => (query.state.data?.intake?.status === 'in_progress' || query.state.data?.intake?.status === 'pending' ? 5000 : false),
  })
  if (q.isLoading) return <div className="page"><Loading rows={6} /></div>
  if (q.error) return <div className="page"><ErrorBox error={q.error} /></div>
  const a = q.data!
  const doctor = user?.role === 'doctor'
  return (
    <div className="page" style={{ maxWidth: 1440 }}>
      <div className="page-head">
        <div>
          <span className="eyebrow plain">{a.code} · {VISIT_TYPE[a.visit_type]} · {a.doctor?.full_name}</span>
          <h1 style={{ marginTop: 10 }}>
            <Link to={`/app/patients/${a.patient?.id}`} style={{ textDecoration: 'none' }}>{a.patient?.full_name}</Link>
          </h1>
          <p className="sub">
            {a.patient?.sex === 'F' ? 'Female' : 'Male'} · {a.patient?.age} years · {dateTime(a.starts_at)} · {a.duration_min} min
          </p>
        </div>
        <div className="toolbar">
          {doctor && <TriageBadge level={a.triage_level} />}
          <IntakeBadge status={a.intake_status} />
          <StatusBadge status={a.status} />
          <StatusActions a={a} />
        </div>
      </div>
      {doctor ? <DoctorView a={a} /> : <FrontDeskView a={a} />}
    </div>
  )
}

/* ───────────────────────── status actions ───────────────────────── */
function StatusActions({ a }: { a: Appointment }) {
  const { user } = useAuth()
  const qc = useQueryClient()
  const { notify, fail } = useToast()
  const m = useMutation({
    mutationFn: (status: Status) => api.patch<Appointment>(`/api/appointments/${a.id}`, { status }),
    onSuccess: (v) => {
      qc.setQueryData(['appointment', a.id], (old: Appointment | undefined) => ({ ...old, ...v, history: old?.history }))
      qc.invalidateQueries({ queryKey: ['appointments'] })
      qc.invalidateQueries({ queryKey: ['stats'] })
      notify('Status updated')
    },
    onError: fail,
  })
  const btn = (to: Status, label: string, cls = 'btn') => (
    <button key={to} className={cls} disabled={m.isPending} onClick={() => m.mutate(to)}>{label}</button>
  )
  const out: ReactNode[] = []
  if (user?.role === 'frontdesk') {
    if (a.status === 'scheduled') out.push(btn('checked_in', 'Check in', 'btn primary'), btn('no_show', 'No-show', 'btn ghost'), btn('cancelled', 'Cancel', 'btn ghost danger'))
    if (a.status === 'checked_in') out.push(btn('scheduled', 'Undo check-in', 'btn ghost'), btn('cancelled', 'Cancel', 'btn ghost danger'))
    if (a.status === 'cancelled' || a.status === 'no_show') out.push(btn('scheduled', 'Reinstate'))
  } else {
    if (a.status === 'checked_in') out.push(btn('in_consultation', 'Start consultation', 'btn primary'))
    if (a.status === 'in_consultation') out.push(btn('completed', 'Complete visit', 'btn primary'))
  }
  return <>{out}</>
}

/* ───────────────────────── front desk ───────────────────────── */
function FrontDeskView({ a }: { a: Appointment }) {
  const qc = useQueryClient()
  const { notify, fail } = useToast()
  const link = useMutation({
    mutationFn: () => api.post<{ url: string }>(`/api/appointments/${a.id}/intake-link`),
    onSuccess: () => qc.invalidateQueries({ queryKey: ['appointment', a.id] }),
    onError: fail,
  })
  const url = a.intake_link
  return (
    <div className="grid cols-2">
      <section className="panel">
        <span className="eyebrow">Pre-visit intake</span>
        <h2 style={{ margin: '10px 0 6px' }}>
          {a.intake?.status === 'completed' ? 'Intake completed' : a.intake?.status === 'in_progress' ? 'Patient is answering…' : 'Waiting for the patient'}
        </h2>
        <p className="muted">
          {a.intake?.status === 'completed'
            ? 'The answers and the AI summary are with the doctor. Clinical details are only visible to doctors.'
            : `Questions answered so far: ${a.intake?.questions_answered ?? 0}. This page refreshes automatically.`}
        </p>
        {url && (
          <div style={{ display: 'flex', gap: 18, alignItems: 'center', marginTop: 18 }}>
            <div style={{ background: '#fff', padding: 8, borderRadius: 10 }}><QRCodeSVG value={url} size={120} /></div>
            <div className="grid" style={{ gap: 8 }}>
              <button className="btn sm" onClick={() => navigator.clipboard.writeText(url).then(() => notify('Link copied'))}><Copy size={14} /> Copy link</button>
              <a className="btn sm ghost" href={url} target="_blank" rel="noreferrer">Open on this device</a>
            </div>
          </div>
        )}
        {!url && a.intake?.status !== 'completed' && !['completed', 'cancelled', 'no_show'].includes(a.status) && (
          <button className="btn" style={{ marginTop: 16 }} onClick={() => link.mutate()}>Create intake link</button>
        )}
      </section>
      <section className="panel">
        <span className="eyebrow plain">Visit</span>
        <dl style={{ display: 'grid', gridTemplateColumns: '120px 1fr', gap: '10px 12px', marginTop: 14 }}>
          <dt className="muted">Patient code</dt><dd style={{ margin: 0 }} className="mono">{a.patient?.code}</dd>
          <dt className="muted">Phone</dt><dd style={{ margin: 0 }}>{a.patient?.phone}</dd>
          <dt className="muted">Reason</dt><dd style={{ margin: 0 }}>{a.reason || '—'}</dd>
          <dt className="muted">Prescription</dt>
          <dd style={{ margin: 0 }}>{a.prescription_id ? <a className="btn sm" href={api.url(`/api/prescriptions/${a.prescription_id}/pdf`)}><Download size={14} /> Download PDF</a> : 'Not yet'}</dd>
        </dl>
      </section>
    </div>
  )
}

/* ───────────────────────── doctor ───────────────────────── */
function DoctorView({ a }: { a: Appointment }) {
  const intake = a.intake
  const res = intake?.result
  return (
    <div className="split">
      <div className="grid" style={{ gap: 18 }}>
        {res && <TriageBanner triage={res.triage} />}
        {!intake || intake.status !== 'completed' ? (
          <section className="panel">
            <span className="eyebrow">Intake {intake?.status === 'in_progress' ? 'in progress' : 'not started'}</span>
            <p className="muted" style={{ marginTop: 8 }}>
              {intake?.status === 'in_progress'
                ? 'The patient is answering now. The differential and note appear here when the agent stops.'
                : 'The patient has not opened their intake link yet. The front desk can resend it.'}
            </p>
            {intake?.belief_trace && intake.belief_trace.length > 0 && (
              <div style={{ marginTop: 14 }}><Differential items={intake.belief_trace[intake.belief_trace.length - 1].top} provisional /></div>
            )}
          </section>
        ) : (
          <>
            <AiNote a={a} intake={intake} />
            <Transcript intake={intake} />
          </>
        )}
      </div>
      <div className="grid" style={{ gap: 18, position: 'sticky', top: 76 }}>
        {res && (
          <section className="card" style={{ padding: 20 }}>
            <div className="section-title">
              <h3>Model differential</h3>
              <span className="badge outline">{res.questions} questions</span>
            </div>
            {res.refer && <div className="note-box" style={{ marginBottom: 10 }}>Low confidence: the model could not settle on one condition. Treat as unresolved.</div>}
            <Differential items={res.differential} />
            <p className="faint" style={{ fontSize: 12, marginTop: 10 }}>
              {STOP_REASON[res.stop_reason] ?? res.stop_reason}. Calibrated probabilities from a model trained on synthetic DDXPlus data.
            </p>
            {intake?.belief_trace && intake.belief_trace.length > 1 && <BeliefChart trace={intake.belief_trace} />}
          </section>
        )}
        {intake && (intake.status === 'completed' || intake.status === 'in_progress') && <Copilot id={a.id} intake={intake} />}
        <Diagnosis a={a} />
        {(a.status === 'in_consultation' || a.status === 'completed') && <Prescription a={a} />}
      </div>
    </div>
  )
}

function TriageBanner({ triage }: { triage: NonNullable<Intake['result']>['triage'] }) {
  const title = { emergency: 'Emergency: see immediately', urgent: 'Urgent: prioritise', routine: 'Routine' }[triage.level]
  return (
    <div className={`triage-banner ${triage.level}`} role={triage.level === 'emergency' ? 'alert' : undefined}>
      <AlertTriangle size={20} style={{ flex: 'none', marginTop: 1 }} />
      <div>
        <strong>{title}</strong>
        <p>{triage.reason}</p>
        {triage.flags.length > 0 && (
          <p style={{ marginTop: 4 }}>Red flags: {triage.flags.map((f) => f.message).join(' · ')}</p>
        )}
        <p style={{ marginTop: 4, fontSize: 12 }}>
          Urgent-condition probability {pct(triage.urgent_probability)} · critical {pct(triage.critical_probability)} · decided by fixed rules, not the LLM
        </p>
      </div>
    </div>
  )
}

export function Differential({ items, provisional }: { items: DiffItem[]; provisional?: boolean }) {
  return (
    <div>
      {items.map((d, i) => (
        <div key={d.condition} className={`prob-row ${i === 0 ? 'lead' : ''}`}>
          <div style={{ minWidth: 0 }}>
            <div style={{ fontWeight: i === 0 ? 650 : 500, overflow: 'hidden', textOverflow: 'ellipsis', whiteSpace: 'nowrap' }}>{d.condition}</div>
            <div className="sev">{d.icd10 ? `${d.icd10} · ` : ''}severity {d.severity}/5{d.severity <= 2 ? ' · urgent class' : ''}</div>
          </div>
          <div className="prob-bar"><i style={{ width: `${Math.max(2, d.probability * 100)}%` }} /></div>
          <div className="pct num">{pct(d.probability)}</div>
        </div>
      ))}
      {provisional && <p className="faint" style={{ fontSize: 12, marginTop: 6 }}>Provisional: updates after each answer.</p>}
    </div>
  )
}

function BeliefChart({ trace }: { trace: NonNullable<Intake['belief_trace']> }) {
  const w = 300, h = 90, pad = 4
  const n = trace.length
  const x = (i: number) => pad + (i / Math.max(1, n - 1)) * (w - pad * 2)
  const top = trace.map((t) => t.top[0]?.probability ?? 0)
  const maxH = Math.max(...trace.map((t) => t.entropy), 0.01)
  return (
    <div style={{ marginTop: 14 }}>
      <div className="eyebrow plain" style={{ marginBottom: 6 }}>How the belief sharpened</div>
      <svg viewBox={`0 0 ${w} ${h}`} width="100%" height={h} preserveAspectRatio="none" role="img" aria-label="Top probability and uncertainty after each question">
        <line x1={pad} x2={w - pad} y1={h - pad} y2={h - pad} stroke="var(--line)" />
        <polyline fill="none" stroke="var(--faint)" strokeDasharray="3 3" strokeWidth="1.6" points={trace.map((t, i) => `${x(i)},${h - pad - (t.entropy / maxH) * (h - pad * 2)}`).join(' ')} />
        <polyline fill="none" stroke="var(--accent)" strokeWidth="2.2" points={top.map((p, i) => `${x(i)},${h - pad - p * (h - pad * 2)}`).join(' ')} />
        {top.map((p, i) => <circle key={i} cx={x(i)} cy={h - pad - p * (h - pad * 2)} r="2.6" fill="var(--accent)" />)}
      </svg>
      <div style={{ display: 'flex', gap: 14, fontSize: 11.5, color: 'var(--muted)' }}>
        <span><i style={{ display: 'inline-block', width: 12, height: 2, background: 'var(--accent)', verticalAlign: 3 }} /> top probability</span>
        <span><i style={{ display: 'inline-block', width: 12, height: 0, borderTop: '2px dashed var(--faint)', verticalAlign: 3 }} /> uncertainty (entropy)</span>
      </div>
    </div>
  )
}

/* ───────────────────────── AI note with citations ───────────────────────── */
function useFactIndex(intake: Intake) {
  return useMemo(() => {
    const m = new Map<string, Fact>()
    const s = intake.summary
    s?.facts.forEach((f) => m.set(f.id, f))
    s?.negatives.forEach((f) => m.set(f.id, f))
    Object.values(s?.knowledge ?? {}).flat().forEach((f) => m.set(f.id, f))
    return m
  }, [intake])
}

function Cited({ text, facts }: { text: string; facts: Map<string, Fact> }) {
  const parts = text.split(/(\[[FNK]\d+(?:\s*,\s*[FNK]\d+)*\])/g)
  return (
    <>
      {parts.map((p, i) =>
        /^\[[FNK]/.test(p) ? (
          <Fragment key={i}>
            {p.slice(1, -1).split(',').map((id) => id.trim()).map((id) => <CiteChip key={id} id={id} facts={facts} />)}
          </Fragment>
        ) : (
          <Fragment key={i}>{p}</Fragment>
        ),
      )}
    </>
  )
}

function CiteChip({ id, facts }: { id: string; facts: Map<string, Fact> }) {
  const cls = id.startsWith('N') ? 'neg' : id.startsWith('K') ? 'kb' : ''
  const prefix = id.startsWith('N') ? 'Denied: ' : id.startsWith('K') ? 'DDXPlus knowledge: ' : 'Patient: '
  return <span className={`cite ${cls}`} title={prefix + (facts.get(id)?.text ?? 'unknown')}>{id}</span>
}

function AiNote({ a, intake }: { a: Appointment; intake: Intake }) {
  const qc = useQueryClient()
  const { fail, notify } = useToast()
  const facts = useFactIndex(intake)
  const regen = useMutation({
    mutationFn: () => api.post(`/api/appointments/${a.id}/summary`),
    onSuccess: () => { qc.invalidateQueries({ queryKey: ['appointment', a.id] }); notify('Note regenerated') },
    onError: fail,
  })
  const s = intake.summary
  if (!s) return <section className="panel"><span className="eyebrow">Pre-visit note</span><p className="muted" style={{ marginTop: 8 }}>Generating…</p></section>
  const n = s.note
  return (
    <section className="panel">
      <div className="section-title">
        <span className="eyebrow"><Sparkles size={12} style={{ marginRight: -2 }} /> Pre-visit note</span>
        <div style={{ display: 'flex', gap: 8, alignItems: 'center' }}>
          <span className="badge outline">{s.source === 'template' ? 'Template (no LLM)' : s.source}</span>
          <button className="btn sm" disabled={regen.isPending} onClick={() => regen.mutate()}>
            <RefreshCw size={13} className={regen.isPending ? 'spin' : ''} /> {regen.isPending ? 'Writing…' : 'Regenerate'}
          </button>
        </div>
      </div>
      <h2 style={{ fontSize: 19 }}>{n.headline}</h2>
      {intake.complaint_text && <p className="muted" style={{ marginTop: 6, fontStyle: 'italic' }}>“{intake.complaint_text}”</p>}
      <p style={{ marginTop: 12, lineHeight: 1.65 }}><Cited text={n.history} facts={facts} /></p>
      {n.differential.length > 0 && (
        <div className="grid" style={{ gap: 10, marginTop: 16 }}>
          {n.differential.map((d) => (
            <div key={d.condition} className="card" style={{ padding: '12px 14px' }}>
              <div style={{ display: 'flex', justifyContent: 'space-between', gap: 10 }}>
                <b>{d.condition}</b><span className="num muted">{pct(d.probability)}</span>
              </div>
              {d.comment && <p style={{ marginTop: 4, fontSize: 13 }} className="muted"><Cited text={d.comment} facts={facts} /></p>}
              <div style={{ display: 'flex', gap: 14, marginTop: 6, fontSize: 12, flexWrap: 'wrap' }}>
                {d.supporting.length > 0 && <span>For {d.supporting.map((id) => <CiteChip key={id} id={id} facts={facts} />)}</span>}
                {d.against.length > 0 && <span>Against {d.against.map((id) => <CiteChip key={id} id={id} facts={facts} />)}</span>}
              </div>
            </div>
          ))}
        </div>
      )}
      {n.consider_asking.length > 0 && (
        <>
          <div className="eyebrow plain" style={{ margin: '18px 0 8px' }}>Consider asking</div>
          <ul style={{ margin: 0, paddingLeft: 18 }}>{n.consider_asking.map((q, i) => <li key={i}><Cited text={q} facts={facts} /></li>)}</ul>
        </>
      )}
      <p className="faint" style={{ fontSize: 11.5, marginTop: 14 }}>
        Every claim cites the intake (F = reported, N = denied) or the DDXPlus knowledge base (K). Hover a chip to see the source. Probabilities come from the model, never from the LLM.
      </p>
    </section>
  )
}

function Transcript({ intake }: { intake: Intake }) {
  const t = intake.transcript ?? []
  return (
    <section className="card" style={{ padding: 20 }}>
      <div className="section-title"><h3>Interview</h3><span className="muted" style={{ fontSize: 12.5 }}>why each question was asked</span></div>
      <ol className="timeline">
        {t.map((e, i) =>
          e.kind === 'complaint' ? (
            <li key={i} className="yes">
              <div className="q">Chief complaint ({e.source === 'gemini' ? 'parsed by Gemini' : e.source === 'picked' ? 'picked from list' : 'keyword parser'})</div>
              <div className="a">{e.text || e.chief_text || e.chief}</div>
              {(e.positives.length > 0 || e.negatives.length > 0) && (
                <div className="meta">also extracted: {e.positives.length} reported, {e.negatives.length} denied</div>
              )}
            </li>
          ) : (
            <li key={i} className={e.tokens.length ? 'yes' : ''}>
              <div className="q">{e.prompt}</div>
              <div className="a">{e.answer_text}</div>
              <div className="meta">
                {e.group.endsWith('~detail') ? 'Follow-up details after a “yes”' : e.eig != null ? `Expected information gain ${e.eig.toFixed(3)} nats` : ''}
              </div>
            </li>
          ),
        )}
      </ol>
    </section>
  )
}

/* ───────────────────────── copilot ───────────────────────── */
type Msg = { role: 'user' | 'assistant'; text: string; trace?: { tool: string; args: Record<string, unknown>; ok: boolean }[]; meta?: string }

const PROMPTS = ['What should I ask next to separate the top two?', 'Explain why the leading condition fits', 'What if the patient also had a fever?']

function Copilot({ id, intake }: { id: string; intake: Intake }) {
  const facts = useFactIndex(intake)
  const [msgs, setMsgs] = useState<Msg[]>([])
  const [text, setText] = useState('')
  const end = useRef<HTMLDivElement>(null)
  const m = useMutation({
    mutationFn: (history: Msg[]) =>
      api.post<{ text: string; trace: Msg['trace']; model: string; latency_ms: number }>(`/api/appointments/${id}/copilot`, {
        messages: history.map((x) => ({ role: x.role, text: x.text })),
      }),
    onSuccess: (r) => setMsgs((s) => [...s, { role: 'assistant', text: r.text, trace: r.trace, meta: `${r.model} · ${(r.latency_ms / 1000).toFixed(1)} s` }]),
    onError: (e) => setMsgs((s) => [...s, { role: 'assistant', text: e instanceof ApiError ? e.message : 'The copilot is unavailable.' }]),
  })
  useEffect(() => {
    end.current?.scrollIntoView({ block: 'nearest' })
  }, [msgs, m.isPending])
  const send = (t: string) => {
    if (!t.trim() || m.isPending) return
    const next = [...msgs, { role: 'user' as const, text: t.trim() }]
    setMsgs(next)
    setText('')
    m.mutate(next)
  }
  return (
    <section className="panel">
      <div className="section-title">
        <span className="eyebrow"><Sparkles size={12} /> Copilot</span>
        {msgs.length > 0 && <button className="btn sm ghost" onClick={() => setMsgs([])}><Trash2 size={13} /> Clear</button>}
      </div>
      <div className="chat" aria-live="polite">
        {msgs.length === 0 && (
          <div className="grid" style={{ gap: 6 }}>
            <p className="muted" style={{ fontSize: 13 }}>A Gemini agent that looks things up with tools (differential, comparisons, what-if re-scoring) instead of guessing.</p>
            {PROMPTS.map((p) => <button key={p} className="btn sm" style={{ justifyContent: 'flex-start' }} onClick={() => send(p)}>{p}</button>)}
          </div>
        )}
        {msgs.map((x, i) => (
          <div key={i} className={`msg ${x.role}`}>
            {x.role === 'assistant' ? <Cited text={x.text.replace(/`([^`]+)`/g, '$1').replace(/\*\*([^*]+)\*\*/g, '$1')} facts={facts} /> : x.text}
            {x.trace && x.trace.length > 0 && (
              <div className="trace">
                {x.trace.map((t, j) => <code key={j} title={JSON.stringify(t.args)}>{t.ok ? '' : '✕ '}{t.tool}</code>)}
                {x.meta && <span>{x.meta}</span>}
              </div>
            )}
          </div>
        ))}
        {m.isPending && <div className="msg assistant muted">Thinking with tools…</div>}
        <div ref={end} />
      </div>
      <form onSubmit={(e) => { e.preventDefault(); send(text) }} style={{ display: 'flex', gap: 8, marginTop: 12 }}>
        <input className="input" value={text} onChange={(e) => setText(e.target.value)} placeholder="Ask about this patient…" aria-label="Ask the copilot" />
        <button className="btn primary icon-btn" disabled={m.isPending || !text.trim()} aria-label="Send"><Send size={15} /></button>
      </form>
    </section>
  )
}

/* ───────────────────────── diagnosis ───────────────────────── */
function Diagnosis({ a }: { a: Appointment }) {
  const qc = useQueryClient()
  const { notify, fail } = useToast()
  const conditions = useQuery({ queryKey: ['conditions'], queryFn: () => api.get<{ name: string; icd10: string }[]>('/api/conditions'), staleTime: Infinity })
  const [cond, setCond] = useState(a.final_diagnosis?.condition ?? '')
  const [other, setOther] = useState(a.final_diagnosis?.other_text ?? '')
  const m = useMutation({
    mutationFn: () => api.post<Appointment>(`/api/appointments/${a.id}/diagnosis`, { condition: cond || null, other_text: cond ? null : other }),
    onSuccess: () => { qc.invalidateQueries({ queryKey: ['appointment', a.id] }); notify('Diagnosis recorded') },
    onError: fail,
  })
  const editable = ['checked_in', 'in_consultation', 'completed'].includes(a.status)
  const fd = a.final_diagnosis
  return (
    <section className="card" style={{ padding: 20 }}>
      <div className="section-title"><h3>Doctor's diagnosis</h3>{fd?.ai_rank && <span className="badge blue">AI ranked it #{fd.ai_rank}</span>}</div>
      {!editable ? (
        <p className="muted">{fd ? fd.condition ?? fd.other_text : 'Start the consultation to record a diagnosis.'}</p>
      ) : (
        <div className="grid" style={{ gap: 10 }}>
          <Field label="Condition" hint="Used to monitor how often the model agrees with doctors">
            <select className="select" value={cond} onChange={(e) => setCond(e.target.value)}>
              <option value="">Other / not in the list</option>
              {conditions.data?.map((c) => <option key={c.name} value={c.name}>{c.name}{c.icd10 ? ` (${c.icd10})` : ''}</option>)}
            </select>
          </Field>
          {!cond && <Field label="Describe"><input className="input" value={other} onChange={(e) => setOther(e.target.value)} placeholder="e.g. Viral conjunctivitis" /></Field>}
          <button className="btn" disabled={m.isPending || (!cond && !other.trim())} onClick={() => m.mutate()}>{fd ? 'Update diagnosis' : 'Record diagnosis'}</button>
        </div>
      )}
    </section>
  )
}

/* ───────────────────────── prescription ───────────────────────── */
type Med = { name: string; dose: string; frequency: string; duration: string; notes: string }
type Label = { available: boolean; message?: string; generic_name?: string; classes?: string[]; boxed_warning?: string | null; contraindications?: string | null; warnings?: string | null; interactions?: string | null; allergy_alerts?: string[] }

function Prescription({ a }: { a: Appointment }) {
  const qc = useQueryClient()
  const { notify, fail } = useToast()
  const recorded = a.final_diagnosis?.condition ?? a.final_diagnosis?.other_text ?? ''
  const [diagnosis, setDiagnosis] = useState(recorded)
  const [diagnosisEdited, setDiagnosisEdited] = useState(false)
  // follow the recorded diagnosis (often recorded after this panel appears) until the doctor edits the field
  useEffect(() => {
    if (!diagnosisEdited) setDiagnosis(recorded)
  }, [recorded, diagnosisEdited])
  const [meds, setMeds] = useState<Med[]>([{ name: '', dose: '', frequency: '', duration: '', notes: '' }])
  const [advice, setAdvice] = useState('')
  const [follow, setFollow] = useState('')
  const [errors, setErrors] = useState<Record<string, string>>({})
  const [inspect, setInspect] = useState<string | null>(null)
  const m = useMutation({
    mutationFn: () => api.post<{ id: string; code: string }>('/api/prescriptions', {
      appointment_id: a.id, diagnosis, medications: meds.filter((x) => x.name.trim()), advice, follow_up_days: follow ? Number(follow) : null,
    }),
    onSuccess: (rx) => { qc.invalidateQueries({ queryKey: ['appointment', a.id] }); notify(`Prescription ${rx.code} saved`) },
    onError: (e) => { if (e instanceof ApiError && e.status === 422) setErrors(e.fieldErrors()); else fail(e) },
  })
  if (a.prescription_id)
    return (
      <section className="card" style={{ padding: 20 }}>
        <div className="section-title"><h3>Prescription</h3><span className="badge green">Saved</span></div>
        <a className="btn" href={api.url(`/api/prescriptions/${a.prescription_id}/pdf`)}><Download size={15} /> Download PDF</a>
      </section>
    )
  const setMed = (i: number, k: keyof Med, v: string) => setMeds((s) => s.map((x, j) => (j === i ? { ...x, [k]: v } : x)))
  return (
    <section className="card" style={{ padding: 20 }}>
      <div className="section-title"><h3>Prescription</h3><span className="muted" style={{ fontSize: 12 }}>written by you; AI never adds drugs</span></div>
      <div className="grid" style={{ gap: 12 }}>
        <Field label="Diagnosis" error={errors.diagnosis}><input className="input" value={diagnosis} onChange={(e) => { setDiagnosis(e.target.value); setDiagnosisEdited(true) }} /></Field>
        {meds.map((x, i) => (
          <div key={i} className="panel" style={{ padding: 12, borderRadius: 14 }}>
            <DrugInput value={x.name} onChange={(v) => setMed(i, 'name', v)} onInspect={() => x.name.trim().length > 1 && setInspect(x.name)} />
            <div className="grid cols-3" style={{ gap: 8, marginTop: 8 }}>
              <input className="input" placeholder="Dose" value={x.dose} onChange={(e) => setMed(i, 'dose', e.target.value)} aria-label="Dose" />
              <input className="input" placeholder="Frequency" value={x.frequency} onChange={(e) => setMed(i, 'frequency', e.target.value)} aria-label="Frequency" />
              <input className="input" placeholder="Duration" value={x.duration} onChange={(e) => setMed(i, 'duration', e.target.value)} aria-label="Duration" />
            </div>
          </div>
        ))}
        <button className="btn sm ghost" style={{ justifySelf: 'start' }} onClick={() => setMeds((s) => [...s, { name: '', dose: '', frequency: '', duration: '', notes: '' }])}>+ Add medicine</button>
        <Field label="Advice"><textarea className="textarea" value={advice} onChange={(e) => setAdvice(e.target.value)} /></Field>
        <Field label="Follow-up in (days)"><input className="input" inputMode="numeric" value={follow} onChange={(e) => setFollow(e.target.value.replace(/\D/g, ''))} /></Field>
        <button className="btn primary" disabled={m.isPending || diagnosis.trim().length < 2} onClick={() => m.mutate()}>Save prescription</button>
      </div>
      {inspect && <DrugLabel name={inspect} appointmentId={a.id} onClose={() => setInspect(null)} />}
    </section>
  )
}

function DrugInput({ value, onChange, onInspect }: { value: string; onChange: (v: string) => void; onInspect: () => void }) {
  const [open, setOpen] = useState(false)
  const q = useQuery({
    queryKey: ['drugs', value],
    queryFn: () => api.get<{ source: string; results: string[] }>('/api/drugs/search', { q: value }),
    enabled: open && value.trim().length >= 3,
    staleTime: 3600_000,
  })
  return (
    <div style={{ position: 'relative', display: 'flex', gap: 8 }}>
      <input className="input" placeholder="Medicine (RxNorm names)" value={value} onFocus={() => setOpen(true)} onBlur={() => setTimeout(() => setOpen(false), 150)}
        onChange={(e) => { onChange(e.target.value); setOpen(true) }} aria-label="Medicine" />
      <button type="button" className="btn sm" style={{ height: 40 }} onClick={onInspect} disabled={value.trim().length < 2}>Label</button>
      {open && (q.data?.results.length ?? 0) > 0 && (
        <div className="card" style={{ position: 'absolute', top: 44, left: 0, right: 70, zIndex: 4, padding: 4, boxShadow: 'var(--shadow)' }}>
          {q.data!.results.map((r) => (
            <button key={r} type="button" className="btn ghost sm" style={{ width: '100%', justifyContent: 'flex-start' }} onMouseDown={() => { onChange(r); setOpen(false) }}>{r}</button>
          ))}
          <div className="faint" style={{ fontSize: 11, padding: '4px 10px' }}>Source: {q.data!.source === 'rxnorm' ? 'NLM RxNorm' : 'offline list'}</div>
        </div>
      )}
    </div>
  )
}

function DrugLabel({ name, appointmentId, onClose }: { name: string; appointmentId: string; onClose: () => void }) {
  const q = useQuery({ queryKey: ['label', name, appointmentId], queryFn: () => api.get<Label>('/api/drugs/label', { name, appointment_id: appointmentId }) })
  const d = q.data
  return (
    <div className="overlay" onMouseDown={(e) => e.target === e.currentTarget && onClose()}>
      <div className="modal" role="dialog" aria-label={`FDA label for ${name}`} style={{ width: 'min(620px, 100%)' }}>
        <div className="modal-head"><h2>{name}</h2><button className="btn ghost sm" onClick={onClose}>Close</button></div>
        <div className="modal-body" style={{ maxHeight: '65vh', overflow: 'auto' }}>
          {q.isLoading && <Loading rows={3} />}
          {d && !d.available && <p className="muted">{d.message}</p>}
          {d?.available && (
            <>
              {d.allergy_alerts?.map((x) => <div key={x} className="error-box"><b>Allergy alert.</b> {x}</div>)}
              <p className="muted">{d.generic_name} · {d.classes?.join(', ') || 'class not listed'}</p>
              {[['Boxed warning', d.boxed_warning], ['Contraindications', d.contraindications], ['Warnings', d.warnings], ['Interactions', d.interactions]].map(([k, v]) =>
                v ? <div key={k as string}><div className="eyebrow plain" style={{ marginBottom: 4 }}>{k}</div><p style={{ fontSize: 13, lineHeight: 1.55 }}>{v}</p></div> : null,
              )}
              <p className="faint" style={{ fontSize: 11.5 }}>Source: openFDA drug label. Reference only; check the full label.</p>
            </>
          )}
        </div>
      </div>
    </div>
  )
}

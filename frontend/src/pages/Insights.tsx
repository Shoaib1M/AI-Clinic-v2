import { useState } from 'react'
import { useQuery } from '@tanstack/react-query'
import { api } from '../lib/api'
import { dateTime, pct, STOP_REASON } from '../lib/format'
import { Empty, ErrorBox, Loading, Stat } from '../components/ui'

type Insights = {
  intakes_completed: number
  labelled: number
  agreement_top1: number | null
  agreement_top3: number | null
  mean_questions: number | null
  question_histogram: [number, number][]
  triage: Record<string, number>
  stop_reasons: Record<string, number>
  weekly_agreement: { week: string; n: number; top3: number }[]
  most_missed: [string, number][]
}

export function InsightsPage() {
  const q = useQuery({ queryKey: ['insights'], queryFn: () => api.get<Insights>('/api/insights') })
  if (q.isLoading) return <div className="page"><Loading rows={5} /></div>
  if (q.error) return <div className="page"><ErrorBox error={q.error} /></div>
  const d = q.data!
  const maxQ = Math.max(1, ...d.question_histogram.map(([, c]) => c))
  const triTotal = Object.values(d.triage).reduce((a, b) => a + b, 0) || 1
  return (
    <div className="page">
      <div className="page-head">
        <div>
          <span className="eyebrow">Post-deployment monitoring</span>
          <h1 style={{ marginTop: 10 }}>Live agreement</h1>
          <p className="sub">How the intake model compares with the diagnoses doctors record in this clinic. Offline test scores are on the model card.</p>
        </div>
      </div>
      <div className="grid cols-4" style={{ marginBottom: 22 }}>
        <Stat label="Completed intakes" value={d.intakes_completed} />
        <Stat label="Doctor in AI top-3" value={pct(d.agreement_top3, 1)} hint={`${d.labelled} visits with a recorded diagnosis`} />
        <Stat label="Doctor = AI top-1" value={pct(d.agreement_top1, 1)} />
        <Stat label="Questions per intake" value={d.mean_questions?.toFixed(1) ?? '—'} hint="mean, after the chief complaint" />
      </div>
      <div className="grid cols-2">
        <section className="panel">
          <h3>Weekly top-3 agreement</h3>
          {d.weekly_agreement.length === 0 ? <Empty title="No diagnosed visits yet" /> : (
            <div style={{ display: 'flex', alignItems: 'flex-end', gap: 10, height: 170, marginTop: 18 }}>
              {d.weekly_agreement.map((w) => (
                <div key={w.week} style={{ flex: 1, display: 'grid', gap: 6, justifyItems: 'center' }} title={`${w.week}: ${pct(w.top3, 1)} of ${w.n}`}>
                  <span className="num" style={{ fontSize: 12, fontWeight: 600 }}>{pct(w.top3)}</span>
                  <div style={{ width: '100%', maxWidth: 56, height: `${w.top3 * 120}px`, background: 'var(--accent)', borderRadius: 8 }} />
                  <span className="faint" style={{ fontSize: 11 }}>{w.week.split('-')[1]} · n={w.n}</span>
                </div>
              ))}
            </div>
          )}
        </section>
        <section className="panel">
          <h3>Questions asked per intake</h3>
          <div style={{ display: 'flex', alignItems: 'flex-end', gap: 4, height: 170, marginTop: 18 }}>
            {d.question_histogram.map(([n, c]) => (
              <div key={n} style={{ flex: 1, display: 'grid', gap: 4, justifyItems: 'center' }} title={`${c} intakes with ${n} questions`}>
                <div style={{ width: '100%', height: `${(c / maxQ) * 130}px`, background: 'var(--ink)', borderRadius: 5, opacity: 0.85 }} />
                <span className="faint" style={{ fontSize: 11 }}>{n}</span>
              </div>
            ))}
          </div>
        </section>
        <section className="panel">
          <h3>Triage mix</h3>
          <div style={{ display: 'flex', height: 12, borderRadius: 6, overflow: 'hidden', margin: '18px 0 12px' }}>
            {(['emergency', 'urgent', 'routine'] as const).map((k) => (
              <i key={k} style={{ width: `${((d.triage[k] ?? 0) / triTotal) * 100}%`, background: k === 'emergency' ? 'var(--red)' : k === 'urgent' ? 'var(--amber)' : 'var(--green)' }} />
            ))}
          </div>
          {(['emergency', 'urgent', 'routine'] as const).map((k) => (
            <div key={k} style={{ display: 'flex', justifyContent: 'space-between', padding: '4px 0' }}>
              <span style={{ textTransform: 'capitalize' }}>{k}</span>
              <span className="num">{d.triage[k] ?? 0} · {pct((d.triage[k] ?? 0) / triTotal)}</span>
            </div>
          ))}
        </section>
        <section className="panel">
          <h3>Why intakes stopped</h3>
          <div className="grid" style={{ gap: 6, marginTop: 14 }}>
            {Object.entries(d.stop_reasons).map(([k, v]) => (
              <div key={k} style={{ display: 'flex', justifyContent: 'space-between', gap: 12 }}>
                <span className="muted">{STOP_REASON[k] ?? k}</span><span className="num">{v}</span>
              </div>
            ))}
          </div>
          {d.most_missed.length > 0 && (
            <>
              <div className="eyebrow plain" style={{ margin: '18px 0 8px' }}>Diagnoses the model missed most</div>
              {d.most_missed.map(([c, n]) => <div key={c} style={{ display: 'flex', justifyContent: 'space-between' }}><span>{c}</span><span className="num">{n}</span></div>)}
            </>
          )}
        </section>
      </div>
    </div>
  )
}

type AuditRow = { at: string; action: string; username: string | null; role: string; entity: string | null; entity_id: string | null; meta: Record<string, unknown> }

export function AuditPage() {
  const [page, setPage] = useState(1)
  const [action, setAction] = useState('')
  const q = useQuery({ queryKey: ['audit', page, action], queryFn: () => api.page<AuditRow[]>('/api/audit', { page, action, page_size: 50 }), placeholderData: (p) => p })
  const total = q.data?.meta?.total ?? 0
  return (
    <div className="page">
      <div className="page-head">
        <div><h1>Audit log</h1><p className="sub">Append-only record of sign-ins, bookings, intake events and AI use. No symptoms or free text are stored here.</p></div>
        <select className="select" style={{ width: 220 }} value={action} onChange={(e) => { setAction(e.target.value); setPage(1) }} aria-label="Filter action">
          <option value="">All actions</option>
          {['auth', 'appointment', 'intake', 'copilot', 'prescription', 'patient'].map((a) => <option key={a} value={a}>{a}</option>)}
        </select>
      </div>
      <section className="card">
        {q.isLoading ? <div style={{ padding: 16 }}><Loading /></div> : (
          <table className="table">
            <thead><tr><th>When</th><th>Action</th><th>Who</th><th className="hide-sm">Entity</th><th className="hide-sm">Details</th></tr></thead>
            <tbody>
              {q.data?.data.map((r, i) => (
                <tr key={i} style={{ cursor: 'default' }}>
                  <td className="num">{dateTime(r.at)}</td>
                  <td className="mono">{r.action}</td>
                  <td>{r.username ?? <span className="muted">{r.role}</span>}</td>
                  <td className="hide-sm mono muted">{r.entity ? `${r.entity}/${r.entity_id?.slice(-6) ?? ''}` : '—'}</td>
                  <td className="hide-sm muted" style={{ fontSize: 12 }}>{Object.entries(r.meta).map(([k, v]) => `${k}=${Array.isArray(v) ? v.join('+') : v}`).join(' · ')}</td>
                </tr>
              ))}
            </tbody>
          </table>
        )}
      </section>
      <div style={{ display: 'flex', justifyContent: 'flex-end', gap: 8, marginTop: 14, alignItems: 'center' }}>
        <span className="muted">{total} events</span>
        <button className="btn sm" disabled={page <= 1} onClick={() => setPage(page - 1)}>Previous</button>
        <button className="btn sm" disabled={page * 50 >= total} onClick={() => setPage(page + 1)}>Next</button>
      </div>
    </div>
  )
}

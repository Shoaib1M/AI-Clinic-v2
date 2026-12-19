import { useState } from 'react'
import { Link, useNavigate, useParams, useSearchParams } from 'react-router-dom'
import { useMutation, useQuery, useQueryClient } from '@tanstack/react-query'
import { Plus } from 'lucide-react'
import { useAuth, useToast } from '../context/AppContext'
import { api, ApiError } from '../lib/api'
import { date, dateTime, isoDay, pct, STATUS_LABEL, time, VISIT_TYPE } from '../lib/format'
import type { Appointment, Patient, Status } from '../lib/types'
import { Empty, ErrorBox, Field, Loading, Modal, Segmented, Stat, StatusBadge, TriageBadge } from '../components/ui'

type Stats = {
  today_total: number
  by_status: Record<Status, number>
  waiting_emergency: number
  waiting_urgent: number
  intake_completed_today: number
}

export function Dashboard() {
  const { user } = useAuth()
  const doctor = user?.role === 'doctor'
  const today = isoDay(new Date())
  const stats = useQuery({ queryKey: ['stats'], queryFn: () => api.get<Stats>('/api/appointments/stats'), refetchInterval: 30_000 })
  const list = useQuery({
    queryKey: ['appointments', 'today', doctor],
    queryFn: () =>
      api.get<Appointment[]>('/api/appointments', {
        date_from: today, date_to: today, sort: doctor ? 'triage' : 'time', page_size: 100, mine: doctor || undefined,
      }),
    refetchInterval: 20_000,
  })
  const s = stats.data
  const active = (list.data ?? []).filter((a) => !['completed', 'cancelled', 'no_show'].includes(a.status))
  const done = (list.data ?? []).filter((a) => ['completed', 'cancelled', 'no_show'].includes(a.status))
  return (
    <div className="page">
      <div className="page-head">
        <div>
          <span className="eyebrow">{new Date().toLocaleDateString('en-IN', { weekday: 'long', day: 'numeric', month: 'long' })}</span>
          <h1 style={{ marginTop: 10 }}>{doctor ? 'Triage queue' : 'Today at the front desk'}</h1>
          <p className="sub">
            {doctor
              ? 'Your patients for today, ordered by rule-based urgency, then appointment time.'
              : 'Check patients in, send intake links and keep the day on schedule.'}
          </p>
        </div>
        {!doctor && (
          <Link to="/app/calendar?book=1" className="btn primary"><Plus size={16} /> Book appointment</Link>
        )}
      </div>
      <div className="grid cols-4" style={{ marginBottom: 22 }}>
        <Stat label="Appointments today" value={s?.today_total ?? '—'} />
        <Stat label="Waiting · emergency" value={s?.waiting_emergency ?? '—'} alert={!!s?.waiting_emergency} hint="red-flag rules" />
        <Stat label="Waiting · urgent" value={s?.waiting_urgent ?? '—'} hint="high risk of urgent condition" />
        <Stat label="Intakes completed" value={s?.intake_completed_today ?? '—'} hint={`${s?.by_status.completed ?? 0} visits done`} />
      </div>
      <section className="card">
        {list.isLoading ? <div style={{ padding: 16 }}><Loading /></div> : list.error ? <div style={{ padding: 16 }}><ErrorBox error={list.error} /></div> : (
          <AppointmentTable rows={active} doctor={doctor} empty="No one is waiting." />
        )}
      </section>
      {done.length > 0 && (
        <>
          <h3 style={{ margin: '26px 0 10px' }} className="muted">Finished today</h3>
          <section className="card"><AppointmentTable rows={done} doctor={doctor} /></section>
        </>
      )}
    </div>
  )
}

export function AppointmentTable({ rows, doctor, empty = 'No appointments match.' }: { rows: Appointment[]; doctor: boolean; empty?: string }) {
  const nav = useNavigate()
  if (!rows.length) return <Empty title={empty} />
  return (
    <div style={{ overflowX: 'auto' }}>
      <table className="table">
        <thead>
          <tr>
            <th>Time</th><th>Patient</th>
            <th>Triage</th>
            {doctor && <th className="hide-sm">Leading AI suggestion</th>}
            <th className="hide-sm">Intake</th><th>Status</th>
            {!doctor && <th className="hide-sm">Doctor</th>}
          </tr>
        </thead>
        <tbody>
          {rows.map((a) => (
            <tr key={a.id} onClick={() => nav(`/app/appointments/${a.id}`)}>
              <td className="num">
                <div style={{ fontWeight: 600 }}>{time(a.starts_at)}</div>
                <div className="faint" style={{ fontSize: 12 }}>{date(a.starts_at)}</div>
              </td>
              <td>
                <div style={{ fontWeight: 600 }}>{a.patient?.full_name}</div>
                <div className="muted" style={{ fontSize: 12 }}>{a.patient?.sex} · {a.patient?.age} y · {VISIT_TYPE[a.visit_type]}</div>
              </td>
              <td><TriageBadge level={a.triage_level} /></td>
              {doctor && <td className="hide-sm">{a.top_condition ?? <span className="faint">—</span>}</td>}
              <td className="hide-sm"><IntakeBadge status={a.intake_status} /></td>
              <td><StatusBadge status={a.status} /></td>
              {!doctor && <td className="hide-sm muted">{a.doctor?.full_name}</td>}
            </tr>
          ))}
        </tbody>
      </table>
    </div>
  )
}

export function IntakeBadge({ status }: { status: Appointment['intake_status'] }) {
  const map = { none: ['', 'No link'], pending: ['outline', 'Link sent'], in_progress: ['amber', 'In progress'], completed: ['green', 'Done'] } as const
  const [tone, label] = map[status] ?? map.none
  return <span className={`badge ${tone}`}>{label}</span>
}

export function AppointmentsPage() {
  const { user } = useAuth()
  const [params, setParams] = useSearchParams()
  const set = (k: string, v: string) => {
    const p = new URLSearchParams(params)
    if (v) p.set(k, v); else p.delete(k)
    if (k !== 'page') p.delete('page')
    setParams(p, { replace: true })
  }
  const q = params.get('q') ?? ''
  const status = params.get('status') ?? ''
  const sort = params.get('sort') ?? '-time'
  const page = Number(params.get('page') ?? 1)
  const res = useQuery({
    queryKey: ['appointments', q, status, sort, page],
    queryFn: () => api.page<Appointment[]>('/api/appointments', { q, status, sort, page, page_size: 25 }),
    placeholderData: (prev) => prev,
  })
  const total = res.data?.meta?.total ?? 0
  return (
    <div className="page">
      <div className="page-head">
        <div><h1>Appointments</h1><p className="sub">{total.toLocaleString()} total · filters are kept in the URL</p></div>
        <div className="toolbar">
          <input className="input" style={{ width: 240 }} placeholder="Search name, phone, code" defaultValue={q}
            onChange={(e) => set('q', e.target.value)} aria-label="Search appointments" />
          <select className="select" style={{ width: 170 }} value={status} onChange={(e) => set('status', e.target.value)} aria-label="Status">
            <option value="">All statuses</option>
            {Object.entries(STATUS_LABEL).map(([k, v]) => <option key={k} value={k}>{v}</option>)}
          </select>
          <Segmented label="Sort" value={sort} onChange={(v) => set('sort', v)}
            options={[{ value: '-time', label: 'Newest' }, { value: 'time', label: 'Oldest' }, ...(user?.role === 'doctor' ? [{ value: 'triage', label: 'Urgency' }] : [])]} />
        </div>
      </div>
      <section className="card">
        {res.isLoading ? <div style={{ padding: 16 }}><Loading /></div> : res.error ? <div style={{ padding: 16 }}><ErrorBox error={res.error} /></div> :
          <AppointmentTable rows={res.data?.data ?? []} doctor={user?.role === 'doctor'} />}
      </section>
      {total > 25 && (
        <div style={{ display: 'flex', justifyContent: 'flex-end', gap: 8, marginTop: 14, alignItems: 'center' }}>
          <span className="muted">Page {page} of {Math.ceil(total / 25)}</span>
          <button className="btn sm" disabled={page <= 1} onClick={() => set('page', String(page - 1))}>Previous</button>
          <button className="btn sm" disabled={page * 25 >= total} onClick={() => set('page', String(page + 1))}>Next</button>
        </div>
      )}
    </div>
  )
}

export function PatientsPage() {
  const [q, setQ] = useState('')
  const [creating, setCreating] = useState(false)
  const nav = useNavigate()
  const res = useQuery({ queryKey: ['patients', q], queryFn: () => api.get<Patient[]>('/api/patients', { q, limit: 50 }), placeholderData: (p) => p })
  return (
    <div className="page">
      <div className="page-head">
        <div><h1>Patients</h1><p className="sub">Search by name, phone or patient code.</p></div>
        <div className="toolbar">
          <input className="input" style={{ width: 260 }} placeholder="Search patients" value={q} onChange={(e) => setQ(e.target.value)} aria-label="Search patients" />
          <button className="btn primary" onClick={() => setCreating(true)}><Plus size={16} /> New patient</button>
        </div>
      </div>
      <section className="card">
        {res.isLoading ? <div style={{ padding: 16 }}><Loading /></div> : !res.data?.length ? <Empty title="No patients found" /> : (
          <table className="table">
            <thead><tr><th>Name</th><th>Code</th><th>Sex / age</th><th className="hide-sm">Phone</th><th className="hide-sm">Allergies</th></tr></thead>
            <tbody>
              {res.data.map((p) => (
                <tr key={p.id} onClick={() => nav(`/app/patients/${p.id}`)}>
                  <td style={{ fontWeight: 600 }}>{p.full_name}</td>
                  <td className="mono muted">{p.code}</td>
                  <td>{p.sex} · {p.age} y</td>
                  <td className="hide-sm num">{p.phone}</td>
                  <td className="hide-sm">{p.allergies ? <span className="badge red">{p.allergies}</span> : <span className="faint">None recorded</span>}</td>
                </tr>
              ))}
            </tbody>
          </table>
        )}
      </section>
      {creating && <PatientForm onClose={() => setCreating(false)} onCreated={(p) => nav(`/app/patients/${p.id}`)} />}
    </div>
  )
}

export function PatientForm({ onClose, onCreated, initialName = '' }: { onClose: () => void; onCreated: (p: Patient) => void; initialName?: string }) {
  const qc = useQueryClient()
  const { fail } = useToast()
  const [form, setForm] = useState({ full_name: initialName, phone: '', sex: 'F', birth_year: '', allergies: '' })
  const [errors, setErrors] = useState<Record<string, string>>({})
  const m = useMutation({
    mutationFn: () => api.post<Patient>('/api/patients', { ...form, birth_year: Number(form.birth_year) || 0, allergies: form.allergies || null }),
    onSuccess: (p) => { qc.invalidateQueries({ queryKey: ['patients'] }); onCreated(p); onClose() },
    onError: (e) => { if (e instanceof ApiError && e.status === 422) setErrors(e.fieldErrors()); else fail(e) },
  })
  const f = (k: keyof typeof form) => ({ value: form[k], onChange: (e: { target: { value: string } }) => setForm({ ...form, [k]: e.target.value }) })
  return (
    <Modal title="New patient" onClose={onClose} footer={<><button className="btn" onClick={onClose}>Cancel</button><button className="btn primary" disabled={m.isPending} onClick={() => m.mutate()}>Save patient</button></>}>
      <Field label="Full name" error={errors.full_name}><input className="input" {...f('full_name')} aria-invalid={!!errors.full_name} /></Field>
      <div className="grid cols-2">
        <Field label="Phone" error={errors.phone}><input className="input" {...f('phone')} placeholder="+91 98765 43210" aria-invalid={!!errors.phone} /></Field>
        <Field label="Birth year" error={errors.birth_year}><input className="input" inputMode="numeric" {...f('birth_year')} placeholder="1990" aria-invalid={!!errors.birth_year} /></Field>
      </div>
      <Field label="Sex (as used by the model)" error={errors.sex}>
        <Segmented label="Sex" value={form.sex} onChange={(v) => setForm({ ...form, sex: v })} options={[{ value: 'F', label: 'Female' }, { value: 'M', label: 'Male' }]} />
      </Field>
      <Field label="Known allergies" hint="Checked against drug labels when prescribing"><input className="input" {...f('allergies')} placeholder="e.g. Penicillin" /></Field>
    </Modal>
  )
}

export function PatientDetail() {
  const { id = '' } = useParams()
  const { user } = useAuth()
  const res = useQuery({ queryKey: ['patient', id], queryFn: () => api.get<Patient>(`/api/patients/${id}`) })
  if (res.isLoading) return <div className="page"><Loading /></div>
  if (res.error) return <div className="page"><ErrorBox error={res.error} /></div>
  const p = res.data!
  const labelled = (p.visits ?? []).filter((v) => v.final_diagnosis?.condition)
  return (
    <div className="page">
      <div className="page-head">
        <div>
          <span className="eyebrow plain">{p.code}</span>
          <h1 style={{ marginTop: 10 }}>{p.full_name}</h1>
          <p className="sub">{p.sex === 'F' ? 'Female' : 'Male'} · {p.age} years · {p.phone}</p>
        </div>
        {user?.role === 'frontdesk' && <Link className="btn primary" to={`/app/calendar?book=1&patient=${p.id}`}><Plus size={16} /> Book visit</Link>}
      </div>
      <div className="grid cols-3" style={{ marginBottom: 22 }}>
        <Stat label="Visits" value={p.visits?.length ?? 0} />
        <Stat label="Allergies" value={<span style={{ fontSize: 18 }}>{p.allergies || 'None recorded'}</span>} />
        <Stat label="AI top-3 matched doctor" value={labelled.length ? pct(labelled.filter((v) => (v.final_diagnosis?.ai_rank ?? 99) <= 3).length / labelled.length) : '—'} hint={`${labelled.length} diagnosed visits`} />
      </div>
      <h3 style={{ marginBottom: 10 }}>Visit history</h3>
      <section className="card">
        {!p.visits?.length ? <Empty title="No visits yet" /> : (
          <table className="table">
            <thead><tr><th>Date</th><th>Doctor</th><th>Status</th>{user?.role === 'doctor' && <th>Doctor's diagnosis</th>}{user?.role === 'doctor' && <th>AI rank</th>}</tr></thead>
            <tbody>
              {p.visits.map((v) => (
                <tr key={v.id} onClick={() => (window.location.href = `/app/appointments/${v.id}`)}>
                  <td className="num">{dateTime(v.starts_at)}</td>
                  <td className="muted">{v.doctor?.full_name}</td>
                  <td><StatusBadge status={v.status} /></td>
                  {user?.role === 'doctor' && <td>{v.final_diagnosis?.condition ?? v.final_diagnosis?.other_text ?? <span className="faint">—</span>}</td>}
                  {user?.role === 'doctor' && <td className="num">{v.final_diagnosis?.ai_rank ? `#${v.final_diagnosis.ai_rank}` : <span className="faint">—</span>}</td>}
                </tr>
              ))}
            </tbody>
          </table>
        )}
      </section>
    </div>
  )
}

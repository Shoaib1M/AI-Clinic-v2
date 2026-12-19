import { useMemo, useState } from 'react'
import { useNavigate, useSearchParams } from 'react-router-dom'
import { useMutation, useQuery, useQueryClient } from '@tanstack/react-query'
import { QRCodeSVG } from 'qrcode.react'
import { ChevronLeft, ChevronRight, Copy, Plus } from 'lucide-react'
import { useAuth, useToast } from '../context/AppContext'
import { api, ApiError } from '../lib/api'
import { CLINIC_TZ, isoDay, time } from '../lib/format'
import type { Appointment, Patient, User } from '../lib/types'
import { Field, Modal, Segmented } from '../components/ui'
import { PatientForm } from './Clinic'

const START_H = 9
const END_H = 17
const SLOT = 15
const ROWS = ((END_H - START_H) * 60) / SLOT

function addDays(day: string, n: number) {
  const d = new Date(`${day}T12:00:00Z`)
  d.setUTCDate(d.getUTCDate() + n)
  return d.toISOString().slice(0, 10)
}
function weekStart(day: string) {
  const d = new Date(`${day}T12:00:00Z`)
  const dow = (d.getUTCDay() + 6) % 7
  return addDays(day, -dow)
}
/** Minutes since 09:00 clinic time for an ISO instant. */
function minutesFromOpen(iso: string) {
  const [h, m] = time(iso).split(':').map(Number)
  return (h - START_H) * 60 + m
}
/** ISO instant for a clinic-local day + minute offset (clinic is UTC+05:30, no DST). */
function slotIso(day: string, minutes: number) {
  const h = START_H + Math.floor(minutes / 60)
  const m = minutes % 60
  return `${day}T${String(h).padStart(2, '0')}:${String(m).padStart(2, '0')}:00+05:30`
}

export default function CalendarPage() {
  const { user } = useAuth()
  const nav = useNavigate()
  const [params, setParams] = useSearchParams()
  const today = isoDay(new Date())
  const [anchor, setAnchor] = useState(weekStart(today))
  const [doctorId, setDoctorId] = useState<string>('')
  const [booking, setBooking] = useState<{ day?: string; iso?: string } | null>(params.get('book') ? {} : null)
  const days = Array.from({ length: 6 }, (_, i) => addDays(anchor, i)) // Mon–Sat
  const doctors = useQuery({ queryKey: ['doctors'], queryFn: () => api.get<User[]>('/api/users/doctors') })
  const appts = useQuery({
    queryKey: ['appointments', 'week', anchor, doctorId],
    queryFn: () => api.get<Appointment[]>('/api/appointments', { date_from: days[0], date_to: days[5], doctor_id: doctorId, page_size: 200 }),
  })
  const byDay = useMemo(() => {
    const m: Record<string, Appointment[]> = {}
    for (const a of appts.data ?? []) {
      const d = new Date(a.starts_at).toLocaleDateString('en-CA', { timeZone: CLINIC_TZ })
      ;(m[d] ??= []).push(a)
    }
    return m
  }, [appts.data])
  const canBook = user?.role === 'frontdesk'
  const now = Date.now()

  return (
    <div className="page" style={{ maxWidth: 1500 }}>
      <div className="page-head">
        <div>
          <h1>Calendar</h1>
          <p className="sub">Clinic hours 09:00–17:00 (IST). {canBook ? 'Click a free slot to book; clashing slots cannot be booked.' : ''}</p>
        </div>
        <div className="toolbar">
          <select className="select" style={{ width: 200 }} value={doctorId} onChange={(e) => setDoctorId(e.target.value)} aria-label="Doctor">
            <option value="">All doctors</option>
            {doctors.data?.map((d) => <option key={d.id} value={d.id}>{d.full_name}</option>)}
          </select>
          <button className="btn icon-btn" onClick={() => setAnchor(addDays(anchor, -7))} aria-label="Previous week"><ChevronLeft size={16} /></button>
          <button className="btn" onClick={() => setAnchor(weekStart(today))}>This week</button>
          <button className="btn icon-btn" onClick={() => setAnchor(addDays(anchor, 7))} aria-label="Next week"><ChevronRight size={16} /></button>
          {canBook && <button className="btn primary" onClick={() => setBooking({})}><Plus size={16} /> Book</button>}
        </div>
      </div>
      <div className="cal" style={{ ['--days' as string]: 6 }}>
        <div />
        {days.map((d) => (
          <div key={d} className={`cal-head ${d === today ? 'today' : ''}`}>
            {new Date(`${d}T12:00:00Z`).toLocaleDateString('en-IN', { weekday: 'short' })}
            <small>{new Date(`${d}T12:00:00Z`).toLocaleDateString('en-IN', { day: 'numeric', month: 'short' })} · {(byDay[d] ?? []).filter((a) => a.status !== 'cancelled').length} booked</small>
          </div>
        ))}
        <div>
          {Array.from({ length: ROWS }).map((_, r) => (
            <div key={r} style={{ height: 22 }} className="cal-time">{r % 4 === 0 ? `${START_H + r / 4}:00` : ''}</div>
          ))}
        </div>
        {days.map((d) => (
          <div key={d} className="cal-col">
            {Array.from({ length: ROWS }).map((_, r) => {
              const iso = slotIso(d, r * SLOT)
              const past = new Date(iso).getTime() < now
              return (
                <div key={r} className={`cal-slot ${r % 4 === 0 ? 'hour' : ''} ${past ? 'past' : ''}`}
                  onClick={() => canBook && !past && setBooking({ day: d, iso })}
                  title={canBook && !past ? `Book ${iso.slice(11, 16)}` : undefined} />
              )
            })}
            {(byDay[d] ?? []).map((a) => {
              const top = (minutesFromOpen(a.starts_at) / SLOT) * 22
              const h = (a.duration_min / SLOT) * 22 - 2
              return (
                <div key={a.id} className={`cal-event ${a.triage_level ?? ''} ${a.status === 'cancelled' ? 'cancelled' : ''}`}
                  style={{ top, height: h }} onClick={() => nav(`/app/appointments/${a.id}`)}
                  title={`${time(a.starts_at)} ${a.patient?.full_name} · ${a.doctor?.full_name}`}>
                  <b>{time(a.starts_at)} {a.patient?.full_name}</b>
                  {h > 30 && <span className="muted">{a.doctor?.full_name}</span>}
                </div>
              )
            })}
          </div>
        ))}
      </div>
      {booking && (
        <BookingModal
          initialDay={booking.day ?? today}
          initialIso={booking.iso}
          initialDoctor={doctorId}
          initialPatient={params.get('patient') ?? undefined}
          onClose={() => { setBooking(null); params.delete('book'); params.delete('patient'); setParams(params, { replace: true }) }}
        />
      )}
    </div>
  )
}

type Slot = { starts_at: string; local: string; available: boolean }

export function BookingModal({ initialDay, initialIso, initialDoctor, initialPatient, onClose }: {
  initialDay: string; initialIso?: string; initialDoctor?: string; initialPatient?: string; onClose: () => void
}) {
  const qc = useQueryClient()
  const { notify, fail } = useToast()
  const [patient, setPatient] = useState<Patient | null>(null)
  const [search, setSearch] = useState('')
  const [newPatient, setNewPatient] = useState(false)
  const doctors = useQuery({ queryKey: ['doctors'], queryFn: () => api.get<User[]>('/api/users/doctors') })
  const [doctorId, setDoctorId] = useState(initialDoctor ?? '')
  const [day, setDay] = useState(initialDay)
  const [slot, setSlot] = useState<string | null>(initialIso ? new Date(initialIso).toISOString() : null)
  const [duration, setDuration] = useState('15')
  const [visitType, setVisitType] = useState('consultation')
  const [reason, setReason] = useState('')
  const [done, setDone] = useState<Appointment | null>(null)
  const doctor = doctorId || doctors.data?.[0]?.id || ''

  useQuery({
    queryKey: ['patient-prefill', initialPatient],
    enabled: !!initialPatient,
    queryFn: async () => { const p = await api.get<Patient>(`/api/patients/${initialPatient}`); setPatient(p); return p },
  })
  const matches = useQuery({
    queryKey: ['patients', 'typeahead', search],
    queryFn: () => api.get<Patient[]>('/api/patients', { q: search, limit: 6 }),
    enabled: search.trim().length >= 2 && !patient,
  })
  const slots = useQuery({
    queryKey: ['slots', doctor, day],
    queryFn: () => api.get<Slot[]>('/api/appointments/slots', { doctor_id: doctor, day }),
    enabled: !!doctor,
  })
  const book = useMutation({
    mutationFn: () => api.post<Appointment>('/api/appointments', {
      patient_id: patient!.id, doctor_id: doctor, starts_at: slot, duration_min: Number(duration), visit_type: visitType, reason,
    }),
    onSuccess: (a) => {
      setDone(a)
      notify(`Booked ${a.code}`)
      qc.invalidateQueries({ queryKey: ['appointments'] })
      qc.invalidateQueries({ queryKey: ['stats'] })
    },
    onError: (e) => {
      if (e instanceof ApiError && e.code === 'SLOT_TAKEN') qc.invalidateQueries({ queryKey: ['slots'] })
      fail(e)
    },
  })

  if (done) {
    const link = done.intake_link ?? ''
    return (
      <Modal title="Appointment booked" onClose={onClose} footer={<button className="btn primary" onClick={onClose}>Done</button>}>
        <p>{done.code} · {done.patient?.full_name} · {new Date(done.starts_at).toLocaleString('en-IN', { timeZone: CLINIC_TZ, dateStyle: 'medium', timeStyle: 'short' })}</p>
        <div className="panel" style={{ display: 'flex', gap: 18, alignItems: 'center' }}>
          <div style={{ background: '#fff', padding: 8, borderRadius: 10 }}><QRCodeSVG value={link} size={112} /></div>
          <div style={{ minWidth: 0 }}>
            <span className="eyebrow">Pre-visit intake</span>
            <p style={{ margin: '8px 0', fontSize: 13 }}>Share this link or let the patient scan the code. The intake takes about two minutes and needs no account.</p>
            <div style={{ display: 'flex', gap: 8 }}>
              <button className="btn sm" onClick={() => navigator.clipboard.writeText(link).then(() => notify('Link copied'))}><Copy size={14} /> Copy link</button>
              <a className="btn sm ghost" href={link} target="_blank" rel="noreferrer">Open</a>
            </div>
          </div>
        </div>
      </Modal>
    )
  }

  return (
    <>
      <Modal title="Book appointment" onClose={onClose} width={640}
        footer={<><button className="btn" onClick={onClose}>Cancel</button><button className="btn primary" disabled={!patient || !slot || book.isPending} onClick={() => book.mutate()}>{book.isPending ? 'Booking…' : 'Book appointment'}</button></>}>
        <Field label="Patient">
          {patient ? (
            <div className="panel" style={{ padding: '10px 14px', display: 'flex', alignItems: 'center', justifyContent: 'space-between' }}>
              <span><b>{patient.full_name}</b> <span className="muted">· {patient.code} · {patient.phone}</span></span>
              <button className="btn sm ghost" onClick={() => setPatient(null)}>Change</button>
            </div>
          ) : (
            <div style={{ position: 'relative' }}>
              <input className="input" placeholder="Type a name or phone number" value={search} onChange={(e) => setSearch(e.target.value)} aria-label="Find patient" />
              {search.trim().length >= 2 && (
                <div className="card" style={{ position: 'absolute', left: 0, right: 0, top: 44, zIndex: 3, boxShadow: 'var(--shadow)', padding: 4 }}>
                  {(matches.data ?? []).map((p) => (
                    <button key={p.id} className="btn ghost" style={{ width: '100%', justifyContent: 'space-between', borderRadius: 10 }} onClick={() => setPatient(p)}>
                      <span>{p.full_name}</span><span className="muted">{p.phone}</span>
                    </button>
                  ))}
                  <button className="btn ghost" style={{ width: '100%', justifyContent: 'flex-start', borderRadius: 10, color: 'var(--accent)' }} onClick={() => setNewPatient(true)}>
                    <Plus size={14} /> New patient “{search.trim()}”
                  </button>
                </div>
              )}
            </div>
          )}
        </Field>
        <div className="grid cols-2">
          <Field label="Doctor">
            <select className="select" value={doctor} onChange={(e) => { setDoctorId(e.target.value); setSlot(null) }}>
              {doctors.data?.map((d) => <option key={d.id} value={d.id}>{d.full_name}{d.specialty ? ` · ${d.specialty}` : ''}</option>)}
            </select>
          </Field>
          <Field label="Day">
            <input className="input" type="date" value={day} min={isoDay(new Date())} onChange={(e) => { setDay(e.target.value); setSlot(null) }} />
          </Field>
        </div>
        <Field label="Time" hint="Struck-through times are booked, past or outside hours">
          <div className="slots">
            {slots.data?.map((s) => (
              <button key={s.starts_at} type="button" disabled={!s.available} aria-pressed={slot === new Date(s.starts_at).toISOString()} onClick={() => setSlot(new Date(s.starts_at).toISOString())}>
                {s.local}
              </button>
            ))}
            {slots.data && !slots.data.some((s) => s.available) && <span className="muted">No free slots on this day.</span>}
          </div>
        </Field>
        <div className="grid cols-2">
          <Field label="Visit type">
            <Segmented label="Visit type" value={visitType} onChange={setVisitType} options={[{ value: 'consultation', label: 'Consult' }, { value: 'follow_up', label: 'Follow-up' }, { value: 'urgent', label: 'Urgent' }]} />
          </Field>
          <Field label="Length">
            <Segmented label="Length" value={duration} onChange={setDuration} options={[{ value: '15', label: '15 min' }, { value: '30', label: '30 min' }]} />
          </Field>
        </div>
        <Field label="Reason (optional, front-desk note)"><input className="input" value={reason} onChange={(e) => setReason(e.target.value)} maxLength={200} /></Field>
      </Modal>
      {newPatient && <PatientForm initialName={search.trim()} onClose={() => setNewPatient(false)} onCreated={(p) => { setPatient(p); setSearch('') }} />}
    </>
  )
}

import { useEffect, useMemo, useRef, useState, type ReactNode } from 'react'
import { NavLink, Navigate, Outlet, useLocation, useNavigate } from 'react-router-dom'
import { useQuery } from '@tanstack/react-query'
import {
  Activity, BarChart3, CalendarDays, ClipboardList, FileClock, LayoutGrid, LogOut, Moon, Search, Sun, Users, Cpu,
} from 'lucide-react'
import { useAuth, useTheme } from '../context/AppContext'
import { api } from '../lib/api'
import { initials } from '../lib/format'
import type { Appointment, Patient } from '../lib/types'
import { Logo } from './ui'

export function RequireAuth({ children }: { children: ReactNode }) {
  const { user, loading } = useAuth()
  const loc = useLocation()
  if (loading) return <div className="page muted">Loading…</div>
  if (!user) return <Navigate to="/login" replace state={{ from: loc.pathname }} />
  return <>{children}</>
}

export function Shell() {
  const { user, logout } = useAuth()
  const { theme, toggle } = useTheme()
  const [palette, setPalette] = useState(false)
  const nav = useNavigate()
  const stats = useQuery({
    queryKey: ['stats'],
    queryFn: () => api.get<{ waiting_emergency: number; waiting_urgent: number }>('/api/appointments/stats'),
    refetchInterval: 30_000,
  })

  useEffect(() => {
    const onKey = (e: KeyboardEvent) => {
      if ((e.ctrlKey || e.metaKey) && e.key.toLowerCase() === 'k') {
        e.preventDefault()
        setPalette((p) => !p)
      }
    }
    window.addEventListener('keydown', onKey)
    return () => window.removeEventListener('keydown', onKey)
  }, [])

  if (!user) return null
  const doctor = user.role === 'doctor'
  const waiting = (stats.data?.waiting_emergency ?? 0) + (stats.data?.waiting_urgent ?? 0)

  return (
    <div className="shell">
      <aside className="sidebar">
        <NavLink to="/app" className="brand" end>
          <Logo compact />
        </NavLink>
        <div className="nav-label">Clinic</div>
        <NavLink to="/app" end className="nav-link">
          <LayoutGrid /> {doctor ? 'Triage queue' : 'Today'}
          {doctor && waiting > 0 && <span className="badge red count">{waiting}</span>}
        </NavLink>
        <NavLink to="/app/calendar" className="nav-link">
          <CalendarDays /> Calendar
        </NavLink>
        <NavLink to="/app/appointments" className="nav-link">
          <ClipboardList /> Appointments
        </NavLink>
        <NavLink to="/app/patients" className="nav-link">
          <Users /> Patients
        </NavLink>
        {doctor && (
          <>
            <div className="nav-label">AI</div>
            <NavLink to="/app/insights" className="nav-link">
              <BarChart3 /> Live agreement
            </NavLink>
            <NavLink to="/model" className="nav-link">
              <Cpu /> Model card
            </NavLink>
            <NavLink to="/app/audit" className="nav-link">
              <FileClock /> Audit log
            </NavLink>
          </>
        )}
        <div className="sidebar-foot">
          <div className="me">
            <span className="avatar">{initials(user.full_name)}</span>
            <div style={{ minWidth: 0 }}>
              <div style={{ fontWeight: 600, fontSize: 13 }}>{user.full_name}</div>
              <div className="muted" style={{ fontSize: 12 }}>
                {doctor ? user.specialty ?? 'Doctor' : 'Front desk'}
              </div>
            </div>
          </div>
          <div style={{ display: 'flex', gap: 6 }}>
            <button className="btn sm ghost" onClick={toggle} aria-label="Toggle dark mode">
              {theme === 'dark' ? <Sun size={15} /> : <Moon size={15} />}
              {theme === 'dark' ? 'Light' : 'Dark'}
            </button>
            <button
              className="btn sm ghost"
              onClick={async () => {
                await logout()
                nav('/login')
              }}
            >
              <LogOut size={15} /> Sign out
            </button>
          </div>
        </div>
      </aside>
      <div className="main">
        <header className="topbar">
          <button className="search-trigger" onClick={() => setPalette(true)} aria-label="Search (Ctrl+K)">
            <Search size={16} />
            <span className="label">Search patients, appointments, pages…</span>
            <span className="kbd">Ctrl</span>
            <span className="kbd">K</span>
          </button>
          <div style={{ marginLeft: 'auto', display: 'flex', gap: 8, alignItems: 'center' }}>
            <span className="badge outline">
              <Activity size={12} /> Research demo · not for clinical use
            </span>
          </div>
        </header>
        <Outlet />
      </div>
      {palette && <CommandPalette onClose={() => setPalette(false)} />}
    </div>
  )
}

type Item = { id: string; label: string; kind: string; go: () => void }

export function CommandPalette({ onClose }: { onClose: () => void }) {
  const [q, setQ] = useState('')
  const [sel, setSel] = useState(0)
  const nav = useNavigate()
  const { user } = useAuth()
  const { toggle } = useTheme()
  const inputRef = useRef<HTMLInputElement>(null)
  useEffect(() => {
    inputRef.current?.focus()
  }, [])

  const term = q.trim()
  const patients = useQuery({
    queryKey: ['palette-patients', term],
    queryFn: () => api.get<Patient[]>('/api/patients', { q: term, limit: 5 }),
    enabled: term.length >= 2,
  })
  const appts = useQuery({
    queryKey: ['palette-appts', term],
    queryFn: () => api.get<Appointment[]>('/api/appointments', { q: term, page_size: 5, sort: '-time' }),
    enabled: term.length >= 2,
  })

  const items = useMemo<Item[]>(() => {
    const go = (path: string) => () => {
      nav(path)
      onClose()
    }
    const pages: Item[] = [
      { id: 'p-home', label: user?.role === 'doctor' ? 'Triage queue' : 'Today', kind: 'Page', go: go('/app') },
      { id: 'p-cal', label: 'Calendar', kind: 'Page', go: go('/app/calendar') },
      { id: 'p-appts', label: 'All appointments', kind: 'Page', go: go('/app/appointments') },
      { id: 'p-pat', label: 'Patients', kind: 'Page', go: go('/app/patients') },
      ...(user?.role === 'frontdesk'
        ? [{ id: 'a-book', label: 'Book an appointment', kind: 'Action', go: go('/app/calendar?book=1') }]
        : [
            { id: 'p-ins', label: 'Live agreement (model vs doctors)', kind: 'Page', go: go('/app/insights') },
            { id: 'p-model', label: 'Model card', kind: 'Page', go: go('/model') },
            { id: 'p-audit', label: 'Audit log', kind: 'Page', go: go('/app/audit') },
          ]),
      { id: 'a-theme', label: 'Toggle light / dark theme', kind: 'Action', go: () => { toggle(); onClose() } },
    ]
    const low = term.toLowerCase()
    const matched = pages.filter((p) => !low || p.label.toLowerCase().includes(low))
    const ps = (patients.data ?? []).map((p) => ({
      id: `pt-${p.id}`, label: `${p.full_name} · ${p.code} · ${p.phone}`, kind: 'Patient', go: go(`/app/patients/${p.id}`),
    }))
    const as = (appts.data ?? []).map((a) => ({
      id: `ap-${a.id}`, label: `${a.code} · ${a.patient?.full_name ?? ''} · ${new Date(a.starts_at).toLocaleDateString()}`,
      kind: 'Appointment', go: go(`/app/appointments/${a.id}`),
    }))
    return [...ps, ...as, ...matched]
  }, [term, patients.data, appts.data, nav, onClose, user, toggle])

  useEffect(() => {
    setSel(0)
  }, [term])

  return (
    <div className="overlay" onMouseDown={(e) => e.target === e.currentTarget && onClose()}>
      <div className="palette" role="dialog" aria-label="Command palette">
        <input
          ref={inputRef}
          value={q}
          placeholder="Type a patient name, phone, APT- code or a page…"
          onChange={(e) => setQ(e.target.value)}
          onKeyDown={(e) => {
            if (e.key === 'Escape') onClose()
            if (e.key === 'ArrowDown') { e.preventDefault(); setSel((s) => Math.min(s + 1, items.length - 1)) }
            if (e.key === 'ArrowUp') { e.preventDefault(); setSel((s) => Math.max(s - 1, 0)) }
            if (e.key === 'Enter' && items[sel]) items[sel].go()
          }}
          aria-label="Search"
        />
        <ul role="listbox">
          {items.length === 0 && <li className="muted">No results</li>}
          {items.map((it, i) => (
            <li key={it.id} role="option" aria-selected={i === sel} onMouseEnter={() => setSel(i)} onClick={it.go}>
              {it.label}
              <span className="kind">{it.kind}</span>
            </li>
          ))}
        </ul>
      </div>
    </div>
  )
}

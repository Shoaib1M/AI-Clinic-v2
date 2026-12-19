import { screen, waitFor, within } from '@testing-library/react'
import userEvent from '@testing-library/user-event'
import { Route, Routes } from 'react-router-dom'
import { api, ApiError, csrfToken } from '../lib/api'
import { pct } from '../lib/format'
import IntakePage from '../pages/Intake'
import { Differential } from '../pages/AppointmentDetail'
import { AppRoutes } from '../App'
import { mockFetch, renderApp, route } from './utils'

beforeEach(() => {
  document.cookie = 'aic_csrf=; expires=Thu, 01 Jan 1970 00:00:00 GMT'
  localStorage.clear()
  vi.unstubAllGlobals()
})

describe('api client', () => {
  it('sends the CSRF cookie as a header on writes, not on reads', async () => {
    document.cookie = 'aic_csrf=tok123'
    const calls = mockFetch([route('GET', '/api/x', { data: 1 }), route('POST', '/api/y', { data: 2 })])
    await api.get('/api/x')
    await api.post('/api/y', { a: 1 })
    expect(csrfToken()).toBe('tok123')
    expect((calls[0].init?.headers as Record<string, string>)['X-CSRF-Token']).toBeUndefined()
    expect((calls[1].init?.headers as Record<string, string>)['X-CSRF-Token']).toBe('tok123')
    expect(calls[1].init?.credentials).toBe('include')
  })

  it('maps error envelopes to ApiError with field details', async () => {
    mockFetch([route('POST', '/api/patients', { error: { code: 'VALIDATION_ERROR', message: 'Some fields are invalid', details: { phone: 'bad' } } }, 422)])
    const err = (await api.post('/api/patients', {}).catch((e) => e)) as ApiError
    expect(err).toBeInstanceOf(ApiError)
    expect(err.status).toBe(422)
    expect(err.fieldErrors()).toEqual({ phone: 'bad' })
  })

  it('reports network failures clearly', async () => {
    vi.stubGlobal('fetch', vi.fn().mockRejectedValue(new TypeError('offline')))
    const err = (await api.get('/api/x').catch((e) => e)) as ApiError
    expect(err.code).toBe('NETWORK_ERROR')
  })
})

describe('format', () => {
  it('formats probabilities', () => {
    expect(pct(0.9567, 1)).toBe('95.7%')
    expect(pct(null)).toBe('—')
  })
})

const pending = { status: 'pending', first_name: 'Riya', starts_at: '2026-12-21T05:00:00Z', questions_answered: 0, max_questions: 20, complaints: [{ group: 'E_201', label: 'Cough' }] }
const yesNo = { ...pending, status: 'in_progress', complaints: undefined, can_undo: false, question: { group: 'E_91', kind: 'yes_no', prompt: 'Do you have a fever?', is_history: false } }
const details = {
  ...yesNo, questions_answered: 1, can_undo: true,
  question: {
    group: 'E_53~detail', kind: 'details', prompt: 'Tell us more about the pain', is_history: false,
    fields: [
      { code: 'E_56', question: 'How intense is the pain?', kind: 'scale', min: 0, max: 10 },
      { code: 'E_55', question: 'Where is the pain?', kind: 'multi', searchable: true, options: [{ value: 'V_29', label: 'lower chest' }, { value: 'V_101', label: 'forehead' }] },
    ],
  },
}

describe('patient intake', () => {
  it('runs complaint -> yes/no -> details -> thank you, sending the right payloads', async () => {
    const user = userEvent.setup()
    let state: unknown = pending
    const calls = mockFetch([
      { match: (u, i) => (i?.method ?? 'GET') === 'GET' && u.pathname === '/api/intake/tok', body: { get data() { return state } } },
      { match: (u) => u.pathname === '/api/intake/tok/start', body: { get data() { state = yesNo; return state } } },
      { match: (u, i) => u.pathname === '/api/intake/tok/answer' && String(i?.body).includes('E_91'), body: { get data() { state = details; return state } } },
      { match: (u) => u.pathname === '/api/intake/tok/answer', body: { get data() { state = { ...pending, status: 'completed' }; return state } } },
    ])
    renderApp(<Routes><Route path="/intake/:token" element={<IntakePage />} /></Routes>, { path: '/intake/tok' })

    expect(await screen.findByText(/Hi Riya/)).toBeInTheDocument()
    expect(screen.queryByText(/probability|differential/i)).not.toBeInTheDocument()
    await user.type(screen.getByLabelText('Main symptom'), 'bad cough for three days')
    await user.click(screen.getByRole('button', { name: 'Continue' }))

    expect(await screen.findByText('Do you have a fever?')).toBeInTheDocument()
    await user.click(screen.getByRole('button', { name: 'Yes' }))

    expect(await screen.findByText('Tell us more about the pain')).toBeInTheDocument()
    await user.click(within(screen.getByRole('group', { name: 'How intense is the pain?' })).getByRole('button', { name: '7' }))
    await user.type(screen.getByLabelText('Search Where is the pain?'), 'chest')
    expect(screen.queryByRole('button', { name: 'forehead' })).not.toBeInTheDocument()
    await user.click(screen.getByRole('button', { name: 'lower chest' }))
    await user.click(screen.getByRole('button', { name: 'Continue' }))

    expect(await screen.findByText(/Thank you, Riya/)).toBeInTheDocument()
    const bodies = calls.filter((c) => c.init?.method === 'POST').map((c) => JSON.parse(String(c.init?.body)))
    expect(bodies[0]).toEqual({ text: 'bad cough for three days' })
    expect(bodies[1]).toEqual({ group: 'E_91', present: true })
    expect(bodies[2]).toEqual({ group: 'E_53~detail', values: { E_56: 7, E_55: ['V_29'] } })
  })

  it('shows a friendly error for an expired link', async () => {
    mockFetch([route('GET', '/api/intake/old', { error: { code: 'INTAKE_EXPIRED', message: 'This link has expired.' } }, 410)])
    renderApp(<Routes><Route path="/intake/:token" element={<IntakePage />} /></Routes>, { path: '/intake/old' })
    expect(await screen.findByText('This link has expired.')).toBeInTheDocument()
  })
})

describe('differential', () => {
  it('renders calibrated probabilities in order with severity', () => {
    renderApp(<Differential items={[
      { condition: 'Pneumonia', icd10: 'J18', severity: 3, probability: 0.82 },
      { condition: 'Bronchitis', icd10: 'J40', severity: 4, probability: 0.11 },
    ]} />)
    const rows = screen.getAllByText(/Pneumonia|Bronchitis/)
    expect(rows[0]).toHaveTextContent('Pneumonia')
    expect(screen.getByText('82%')).toBeInTheDocument()
    expect(screen.getByText(/J18 · severity 3\/5/)).toBeInTheDocument()
  })
})

describe('routing and auth', () => {
  it('redirects signed-out users from the workspace to sign-in', async () => {
    mockFetch([
      route('GET', '/api/auth/me', { error: { code: 'UNAUTHORIZED', message: 'Please sign in' } }, 401),
      route('GET', '/api/auth/demo-accounts', { data: [] }),
    ])
    renderApp(<AppRoutes />, { path: '/app/insights' })
    expect(await screen.findByRole('heading', { name: 'Sign in' })).toBeInTheDocument()
  })

  it('keeps front-desk users out of doctor-only pages', async () => {
    mockFetch([
      route('GET', '/api/auth/me', { data: { id: '1', username: 'desk', full_name: 'Priya Nair', role: 'frontdesk' } }),
      route('GET', '/api/appointments/stats', { data: { today_total: 0, by_status: { completed: 0 }, waiting_emergency: 0, waiting_urgent: 0, intake_completed_today: 0 } }),
      route('GET', '/api/appointments', { data: [], meta: { total: 0 } }),
    ])
    renderApp(<AppRoutes />, { path: '/app/audit' })
    expect(await screen.findByRole('heading', { name: 'Today at the front desk' })).toBeInTheDocument()
    expect(screen.queryByText('Audit log')).not.toBeInTheDocument()
  })

  it('signs in and shows the error message on bad credentials', async () => {
    const user = userEvent.setup()
    mockFetch([
      route('GET', '/api/auth/me', { error: { code: 'UNAUTHORIZED', message: 'x' } }, 401),
      route('GET', '/api/auth/demo-accounts', { data: [{ username: 'dr.mehta', role: 'doctor', password: null }] }),
      route('POST', '/api/auth/login', { error: { code: 'INVALID_CREDENTIALS', message: 'Incorrect username or password' } }, 401),
    ])
    renderApp(<AppRoutes />, { path: '/login' })
    await user.click(await screen.findByRole('button', { name: /dr.mehta/ }))
    expect(screen.getByLabelText('Username')).toHaveValue('dr.mehta')
    await user.type(screen.getByLabelText('Password'), 'wrong')
    await user.click(screen.getByRole('button', { name: 'Sign in' }))
    await waitFor(() => expect(screen.getByRole('alert')).toHaveTextContent('Incorrect username or password'))
  })
})

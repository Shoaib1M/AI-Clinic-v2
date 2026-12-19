import { useState, type FormEvent } from 'react'
import { Link, Navigate, useLocation, useNavigate } from 'react-router-dom'
import { useQuery } from '@tanstack/react-query'
import { ArrowRight, Moon, Sun } from 'lucide-react'
import { useAuth, useTheme } from '../context/AppContext'
import { api, ApiError } from '../lib/api'
import { pct } from '../lib/format'
import type { ModelCard } from '../lib/types'
import { Field, Logo } from '../components/ui'

function PublicNav() {
  const { theme, toggle } = useTheme()
  const { user } = useAuth()
  return (
    <nav className="public-nav">
      <Link to="/" style={{ textDecoration: 'none' }}>
        <Logo compact />
      </Link>
      <div style={{ display: 'flex', gap: 8 }}>
        <Link to="/model" className="btn ghost">Model card</Link>
        <button className="btn ghost icon-btn" onClick={toggle} aria-label="Toggle dark mode">
          {theme === 'dark' ? <Sun size={16} /> : <Moon size={16} />}
        </button>
        <Link to={user ? '/app' : '/login'} className="btn primary">
          {user ? 'Open workspace' : 'Staff sign in'}
        </Link>
      </div>
    </nav>
  )
}

export function useModelCard() {
  return useQuery({ queryKey: ['model'], queryFn: () => api.get<ModelCard>('/api/model'), staleTime: 600_000 })
}

export function Home() {
  const model = useModelCard()
  const ev = model.data?.evaluation?.policies
  const agent = ev?.['eig_stop@0.85']
  const base = ev?.initial_only
  const rand = ev?.['random@20']
  return (
    <div className="public">
      <PublicNav />
      <section className="hero">
        <span className="eyebrow">Adaptive symptom intake · research demo</span>
        <h1 style={{ marginTop: 18 }}>An intake that asks the right next question.</h1>
        <p className="lede">
          Patients describe their main symptom. A model trained on 1.3 million DDXPlus cases picks each follow-up
          question by expected information gain, stops when it is confident, and escalates red flags with fixed rules.
          The doctor gets a triaged queue and a cited pre-visit note from Gemini, and makes every diagnosis.
        </p>
        <div style={{ display: 'flex', gap: 10, marginTop: 28, flexWrap: 'wrap' }}>
          <Link to="/login" className="btn primary lg">
            <span className="dot" /> Open the clinic demo
          </Link>
          <Link to="/model" className="btn lg">
            How it is evaluated <ArrowRight size={16} />
          </Link>
        </div>
      </section>

      <section className="public-section">
        <div className="figure">
          <div className="stat">
            <div className="label">Top-3 accuracy after intake</div>
            <div className="value num">{pct(agent?.top3, 1)}</div>
            <div className="hint">vs {pct(base?.top3, 1)} from the chief complaint alone</div>
          </div>
          <div className="stat">
            <div className="label">Questions asked (mean)</div>
            <div className="value num">{agent ? agent.mean_questions.toFixed(1) : '—'}</div>
            <div className="hint">20 random questions reach only {pct(rand?.top3, 0)} top-3</div>
          </div>
          <div className="stat">
            <div className="label">Urgent cases flagged</div>
            <div className="value num">{pct(agent?.urgent_recall, 1)}</div>
            <div className="hint">rule-based triage, severity 1–2 conditions</div>
          </div>
          <div className="stat">
            <div className="label">Calibration error (ECE)</div>
            <div className="value num">{agent ? agent.ece.toFixed(3) : '—'}</div>
            <div className="hint">temperature-scaled probabilities</div>
          </div>
        </div>
        <p className="muted" style={{ fontSize: 12.5, marginTop: 10 }}>
          Simulated interviews on {model.data?.evaluation?.patients.toLocaleString() ?? '…'} held-out DDXPlus test
          patients. DDXPlus is synthetic; these numbers do not describe real patients.
        </p>
      </section>

      <section className="public-section">
        <div className="grid cols-4">
          {[
            ['01', 'Chief complaint', 'Free text or a tap. Gemini maps the words to a closed list of symptoms; a keyword parser takes over offline.'],
            ['02', 'Adaptive questions', 'Each turn scores every unasked question by expected entropy reduction over the calibrated differential.'],
            ['03', 'Safe stopping', 'Stops when confident, out of budget or out of useful questions. Red-flag rules end the interview at once.'],
            ['04', 'Doctor in the loop', 'Triage queue, a cited note, a tool-using copilot and a recorded final diagnosis to monitor agreement.'],
          ].map(([n, t, d]) => (
            <div key={n} className="panel">
              <span className="mono muted">{n}</span>
              <h3 style={{ marginTop: 18, fontSize: 17 }}>{t}</h3>
              <p className="muted" style={{ marginTop: 8 }}>{d}</p>
            </div>
          ))}
        </div>
      </section>
      <footer className="public-section muted" style={{ fontSize: 12.5, paddingBottom: 40 }}>
        Educational research project. Not a medical device, not clinically validated, no real patient data.
      </footer>
    </div>
  )
}

export function Login() {
  const { user, login } = useAuth()
  const nav = useNavigate()
  const loc = useLocation() as { state?: { from?: string } }
  const [username, setUsername] = useState('')
  const [password, setPassword] = useState('')
  const [error, setError] = useState<string | null>(null)
  const [busy, setBusy] = useState(false)
  const demo = useQuery({
    queryKey: ['demo-accounts'],
    queryFn: () => api.get<{ username: string; role: string; password: string | null }[]>('/api/auth/demo-accounts'),
  })
  if (user) return <Navigate to={loc.state?.from ?? '/app'} replace />

  async function submit(e: FormEvent) {
    e.preventDefault()
    setBusy(true)
    setError(null)
    try {
      await login(username, password)
      nav(loc.state?.from ?? '/app', { replace: true })
    } catch (err) {
      setError(err instanceof ApiError ? err.message : 'Sign in failed')
    } finally {
      setBusy(false)
    }
  }

  return (
    <div className="public">
      <PublicNav />
      <div style={{ display: 'grid', placeItems: 'center', flex: 1, padding: '24px 16px 64px' }}>
        <div style={{ width: 'min(420px, 100%)' }}>
          <span className="eyebrow">Staff workspace</span>
          <h1 style={{ margin: '14px 0 24px' }}>Sign in</h1>
          <form onSubmit={submit} className="grid" style={{ gap: 14 }}>
            <Field label="Username">
              <input className="input" value={username} onChange={(e) => setUsername(e.target.value)} autoComplete="username" required />
            </Field>
            <Field label="Password">
              <input className="input" type="password" value={password} onChange={(e) => setPassword(e.target.value)} autoComplete="current-password" required />
            </Field>
            {error && <div className="error-box" role="alert">{error}</div>}
            <button className="btn primary lg" disabled={busy}>{busy ? 'Signing in…' : 'Sign in'}</button>
          </form>
          {!!demo.data?.length && (
            <div className="panel" style={{ marginTop: 22, padding: 16 }}>
              <div className="eyebrow plain" style={{ marginBottom: 10 }}>Demo accounts</div>
              <div className="grid" style={{ gap: 8 }}>
                {demo.data.map((d) => (
                  <button
                    key={d.username}
                    type="button"
                    className="btn"
                    style={{ justifyContent: 'space-between' }}
                    onClick={() => {
                      setUsername(d.username)
                      if (d.password) setPassword(d.password)
                    }}
                  >
                    <span>{d.username}</span>
                    <span className="muted">{d.role === 'doctor' ? 'Doctor' : 'Front desk'}</span>
                  </button>
                ))}
              </div>
            </div>
          )}
        </div>
      </div>
    </div>
  )
}

const MODEL_LABEL: Record<string, string> = {
  naive_bayes: 'Naive Bayes (no learning)', logreg: 'Logistic regression', rf: 'Random forest (v1)', xgb: 'XGBoost (GPU)', lgbm: 'LightGBM',
  mlp: 'Residual MLP', transformer: 'Set transformer',
}

export function ModelCardPage() {
  const { data, isLoading } = useModelCard()
  if (isLoading || !data) return <div className="public"><PublicNav /><div className="public-section muted">Loading…</div></div>
  const pol = data.evaluation?.policies ?? {}
  const rows = Object.entries(data.comparison)
  const best = rows.reduce((b, [k, v]) => (v.agent.top1 > (data.comparison[b]?.agent.top1 ?? 0) ? k : b), rows[0]?.[0])
  const curves = data.evaluation?.curves ?? {}
  const taus = Object.entries(pol).filter(([k]) => k.startsWith('eig_stop@')).sort()
  return (
    <div className="public">
      <PublicNav />
      <section className="hero" style={{ paddingBottom: 24 }}>
        <span className="eyebrow">Model card</span>
        <h1 style={{ marginTop: 16, maxWidth: '18ch' }}>How the intake model was chosen and tested.</h1>
        <p className="lede">
          Six models were trained on the same simulated partial interviews from the {data.dataset}. Each was scored
          on held-out patients, both as a plain classifier and inside the question-asking agent. The selected model
          is a <b>{MODEL_LABEL[data.arch] ?? data.arch}</b> with {data.params.toLocaleString()} parameters,
          calibrated with temperature {data.temperature.toFixed(2)}, served with ONNX Runtime.
        </p>
      </section>

      <section className="public-section">
        <div className="section-title"><h2>Model comparison</h2><span className="muted">test split · higher is better except NLL, ECE</span></div>
        <div className="card" style={{ overflowX: 'auto' }}>
          <table className="table">
            <thead>
              <tr>
                <th>Model</th><th>Full evidence top-1</th><th>Complaint only top-3</th><th>Partial top-1</th>
                <th>Partial NLL</th><th>ECE</th><th>Agent top-1</th><th>Agent top-3</th><th>Questions</th><th>Missed urgent</th>
              </tr>
            </thead>
            <tbody>
              {rows.map(([k, v]) => (
                <tr key={k} style={{ cursor: 'default', fontWeight: k === best ? 600 : undefined }}>
                  <td>{MODEL_LABEL[k] ?? k} {k === data.run && <span className="badge blue">served</span>}</td>
                  <td className="num">{pct(v.full.top1, 2)}</td>
                  <td className="num">{pct(v.initial.top3, 1)}</td>
                  <td className="num">{pct(v.partial.top1, 1)}</td>
                  <td className="num">{v.partial.nll.toFixed(3)}</td>
                  <td className="num">{v.partial.ece.toFixed(3)}</td>
                  <td className="num">{pct(v.agent.top1, 1)}</td>
                  <td className="num">{pct(v.agent.top3, 1)}</td>
                  <td className="num">{v.agent.mean_questions.toFixed(1)}</td>
                  <td className="num">{pct(v.agent.missed_urgent_rate, 1)}</td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      </section>

      <section className="public-section">
        <div className="grid cols-2">
          <div className="panel">
            <h3>Top-3 accuracy by questions asked</h3>
            <p className="muted" style={{ marginTop: 4, fontSize: 13 }}>Information gain vs random question order</p>
            <LineChart series={[
              { name: 'Information gain', color: 'var(--accent)', values: curves.eig ?? [] },
              { name: 'Random', color: 'var(--faint)', values: curves.random ?? [] },
            ]} />
          </div>
          <div className="panel">
            <h3>Stopping threshold trade-off</h3>
            <p className="muted" style={{ marginTop: 4, fontSize: 13 }}>Stop once the top condition reaches τ</p>
            <table className="table" style={{ marginTop: 10 }}>
              <thead><tr><th>τ</th><th>Top-1</th><th>Top-3</th><th>Questions</th><th>Missed urgent</th></tr></thead>
              <tbody>
                {taus.map(([k, v]) => (
                  <tr key={k} style={{ cursor: 'default', fontWeight: Number(k.split('@')[1]) === data.policy.confidence ? 650 : 400 }}>
                    <td className="num">{k.split('@')[1]}</td>
                    <td className="num">{pct(v.top1, 1)}</td>
                    <td className="num">{pct(v.top3, 1)}</td>
                    <td className="num">{v.mean_questions.toFixed(1)}</td>
                    <td className="num">{pct(v.missed_urgent_rate, 1)}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </div>
      </section>

      <section className="public-section">
        <div className="grid cols-3">
          <div className="panel">
            <span className="eyebrow plain">Intended use</span>
            <p style={{ marginTop: 10 }}>Research and teaching demo of adaptive intake and decision support. A clinician reviews every output.</p>
          </div>
          <div className="panel">
            <span className="eyebrow plain">Limitations</span>
            <p style={{ marginTop: 10 }}>DDXPlus is synthetic, covers 49 mostly respiratory conditions and has no "healthy" or out-of-scope class. Real patients answer less consistently than simulated ones.</p>
          </div>
          <div className="panel">
            <span className="eyebrow plain">Safety design</span>
            <p style={{ marginTop: 10 }}>Urgency comes from deterministic rules. The LLM never sets probabilities, cites every claim and cannot add conditions. Patients never see predictions.</p>
          </div>
        </div>
      </section>
      <footer className="public-section muted" style={{ fontSize: 12.5, paddingBottom: 40 }}>
        DDXPlus: Fansi Tchango et al., NeurIPS 2022 Datasets and Benchmarks Track, CC-BY 4.0.
      </footer>
    </div>
  )
}

export function LineChart({ series, height = 220 }: { series: { name: string; color: string; values: number[] }[]; height?: number }) {
  const n = Math.max(1, ...series.map((s) => s.values.length))
  const w = 520
  const pad = { l: 34, r: 10, t: 10, b: 26 }
  const all = series.flatMap((s) => s.values)
  const min = Math.floor(Math.min(0.5, ...all) * 10) / 10
  const x = (i: number) => pad.l + (i / Math.max(1, n - 1)) * (w - pad.l - pad.r)
  const y = (v: number) => pad.t + (1 - (v - min) / (1 - min)) * (height - pad.t - pad.b)
  const ticks = [min, (min + 1) / 2, 1]
  return (
    <figure style={{ margin: '14px 0 0' }}>
      <svg viewBox={`0 0 ${w} ${height}`} width="100%" role="img" aria-label="Accuracy by number of questions">
        {ticks.map((t) => (
          <g key={t}>
            <line x1={pad.l} x2={w - pad.r} y1={y(t)} y2={y(t)} stroke="var(--line)" />
            <text x={pad.l - 6} y={y(t) + 4} textAnchor="end" fontSize="10" fill="var(--muted)">{Math.round(t * 100)}%</text>
          </g>
        ))}
        {[0, Math.floor((n - 1) / 2), n - 1].map((i) => (
          <text key={i} x={x(i)} y={height - 8} textAnchor="middle" fontSize="10" fill="var(--muted)">{i}</text>
        ))}
        {series.map((s) => (
          <polyline key={s.name} fill="none" stroke={s.color} strokeWidth="2.2" strokeLinejoin="round"
            points={s.values.map((v, i) => `${x(i)},${y(v)}`).join(' ')} />
        ))}
      </svg>
      <figcaption style={{ display: 'flex', gap: 16, fontSize: 12, color: 'var(--muted)' }}>
        {series.map((s) => (
          <span key={s.name} style={{ display: 'inline-flex', gap: 6, alignItems: 'center' }}>
            <i style={{ width: 14, height: 2.5, background: s.color, display: 'inline-block' }} /> {s.name}
          </span>
        ))}
        <span style={{ marginLeft: 'auto' }}>questions after the chief complaint →</span>
      </figcaption>
    </figure>
  )
}

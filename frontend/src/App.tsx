import { lazy, Suspense } from 'react'
import { BrowserRouter, Link, Navigate, Route, Routes } from 'react-router-dom'
import { QueryClient, QueryClientProvider } from '@tanstack/react-query'
import { AuthProvider, ThemeProvider, ToastProvider, useAuth } from './context/AppContext'
import { RequireAuth, Shell } from './components/Shell'
import { Home, Login, ModelCardPage } from './pages/Public'
import { AppointmentsPage, Dashboard, PatientDetail, PatientsPage } from './pages/Clinic'
import { ApiError } from './lib/api'

const IntakePage = lazy(() => import('./pages/Intake'))
const CalendarPage = lazy(() => import('./pages/Calendar'))
const AppointmentDetail = lazy(() => import('./pages/AppointmentDetail'))
const InsightsPage = lazy(() => import('./pages/Insights').then((m) => ({ default: m.InsightsPage })))
const AuditPage = lazy(() => import('./pages/Insights').then((m) => ({ default: m.AuditPage })))

export function makeQueryClient() {
  return new QueryClient({
    defaultOptions: {
      queries: {
        staleTime: 15_000,
        refetchOnWindowFocus: false,
        retry: (n, e) => !(e instanceof ApiError && e.status < 500) && n < 2,
      },
    },
  })
}

function DoctorOnly({ children }: { children: React.ReactNode }) {
  const { user } = useAuth()
  return user?.role === 'doctor' ? <>{children}</> : <Navigate to="/app" replace />
}

function NotFound() {
  return (
    <div className="page" style={{ textAlign: 'center', paddingTop: 80 }}>
      <span className="eyebrow">404</span>
      <h1 style={{ margin: '12px 0' }}>Page not found</h1>
      <Link className="btn" to="/">Go home</Link>
    </div>
  )
}

export function AppRoutes() {
  return (
    <Suspense fallback={<div className="page muted">Loading…</div>}>
      <Routes>
        <Route path="/" element={<Home />} />
        <Route path="/login" element={<Login />} />
        <Route path="/model" element={<ModelCardPage />} />
        <Route path="/intake/:token" element={<IntakePage />} />
        <Route path="/app" element={<RequireAuth><Shell /></RequireAuth>}>
          <Route index element={<Dashboard />} />
          <Route path="calendar" element={<CalendarPage />} />
          <Route path="appointments" element={<AppointmentsPage />} />
          <Route path="appointments/:id" element={<AppointmentDetail />} />
          <Route path="patients" element={<PatientsPage />} />
          <Route path="patients/:id" element={<PatientDetail />} />
          <Route path="insights" element={<DoctorOnly><InsightsPage /></DoctorOnly>} />
          <Route path="audit" element={<DoctorOnly><AuditPage /></DoctorOnly>} />
        </Route>
        <Route path="*" element={<NotFound />} />
      </Routes>
    </Suspense>
  )
}

export default function App() {
  return (
    <QueryClientProvider client={makeQueryClient()}>
      <ThemeProvider>
        <ToastProvider>
          <BrowserRouter>
            <AuthProvider>
              <AppRoutes />
            </AuthProvider>
          </BrowserRouter>
        </ToastProvider>
      </ThemeProvider>
    </QueryClientProvider>
  )
}

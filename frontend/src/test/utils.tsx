import { render } from '@testing-library/react'
import { MemoryRouter } from 'react-router-dom'
import { QueryClient, QueryClientProvider } from '@tanstack/react-query'
import type { ReactNode } from 'react'
import { AuthProvider, ThemeProvider, ToastProvider } from '../context/AppContext'

type Route = { match: (url: URL, init?: RequestInit) => boolean; status?: number; body: unknown }

/** Minimal fetch mock: first matching route wins; records every call. */
export function mockFetch(routes: Route[]) {
  const calls: { url: URL; init?: RequestInit }[] = []
  const fn = vi.fn(async (input: RequestInfo | URL, init?: RequestInit) => {
    const url = new URL(String(input), 'http://localhost')
    calls.push({ url, init })
    const r = routes.find((x) => x.match(url, init))
    const status = r?.status ?? (r ? 200 : 404)
    const body = r ? r.body : { error: { code: 'NOT_FOUND', message: 'not mocked: ' + url.pathname } }
    return new Response(JSON.stringify(body), { status, headers: { 'content-type': 'application/json' } })
  })
  vi.stubGlobal('fetch', fn)
  return calls
}

export const route = (method: string, path: string | RegExp, body: unknown, status = 200): Route => ({
  match: (url, init) =>
    (init?.method ?? 'GET') === method && (typeof path === 'string' ? url.pathname === path : path.test(url.pathname)),
  body,
  status,
})

export function renderApp(ui: ReactNode, { path = '/' } = {}) {
  const qc = new QueryClient({ defaultOptions: { queries: { retry: false }, mutations: { retry: false } } })
  return render(
    <QueryClientProvider client={qc}>
      <ThemeProvider>
        <ToastProvider>
          <MemoryRouter initialEntries={[path]}>
            <AuthProvider>{ui}</AuthProvider>
          </MemoryRouter>
        </ToastProvider>
      </ThemeProvider>
    </QueryClientProvider>,
  )
}

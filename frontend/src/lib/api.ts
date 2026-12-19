/** Typed fetch wrapper. Sessions live in an HttpOnly cookie; writes echo the CSRF cookie in a header. */

const BASE = (import.meta.env.VITE_API_URL as string | undefined)?.replace(/\/$/, '') ?? ''

export class ApiError extends Error {
  status: number
  code: string
  details?: Record<string, string> | unknown
  constructor(status: number, code: string, message: string, details?: unknown) {
    super(message)
    this.status = status
    this.code = code
    this.details = details as Record<string, string>
  }
  fieldErrors(): Record<string, string> {
    return this.details && typeof this.details === 'object' && !Array.isArray(this.details)
      ? (this.details as Record<string, string>)
      : {}
  }
}

export function csrfToken(): string | undefined {
  return document.cookie
    .split('; ')
    .find((c) => c.startsWith('aic_csrf='))
    ?.split('=')[1]
}

type Opts = { method?: string; body?: unknown; params?: Record<string, string | number | boolean | undefined | null> }

export async function request<T>(path: string, opts: Opts = {}): Promise<{ data: T; meta?: Record<string, number> }> {
  const method = opts.method ?? 'GET'
  const url = new URL(BASE + path, window.location.origin)
  for (const [k, v] of Object.entries(opts.params ?? {})) {
    if (v !== undefined && v !== null && v !== '') url.searchParams.set(k, String(v))
  }
  const headers: Record<string, string> = { Accept: 'application/json' }
  if (opts.body !== undefined) headers['Content-Type'] = 'application/json'
  if (method !== 'GET') {
    const t = csrfToken()
    if (t) headers['X-CSRF-Token'] = t
  }
  let res: Response
  try {
    res = await fetch(url, {
      method,
      headers,
      credentials: 'include',
      body: opts.body !== undefined ? JSON.stringify(opts.body) : undefined,
    })
  } catch {
    throw new ApiError(0, 'NETWORK_ERROR', 'Cannot reach the server. Check your connection.')
  }
  const isJson = res.headers.get('content-type')?.includes('application/json')
  const payload = isJson ? await res.json().catch(() => null) : null
  if (!res.ok) {
    const e = payload?.error
    if (res.status === 401 && path !== '/api/auth/login' && path !== '/api/auth/me') {
      window.dispatchEvent(new CustomEvent('auth:expired'))
    }
    throw new ApiError(res.status, e?.code ?? 'HTTP_ERROR', e?.message ?? `Request failed (${res.status})`, e?.details)
  }
  return payload
}

export const api = {
  get: <T>(path: string, params?: Opts['params']) => request<T>(path, { params }).then((r) => r.data),
  page: <T>(path: string, params?: Opts['params']) => request<T>(path, { params }),
  post: <T>(path: string, body?: unknown) => request<T>(path, { method: 'POST', body: body ?? {} }).then((r) => r.data),
  patch: <T>(path: string, body: unknown) => request<T>(path, { method: 'PATCH', body }).then((r) => r.data),
  url: (path: string) => BASE + path,
}

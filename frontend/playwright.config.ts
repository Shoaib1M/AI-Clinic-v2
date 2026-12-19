import { defineConfig, devices } from '@playwright/test'

/** Full-stack E2E: FastAPI (in-memory MongoDB, auto-seeded demo clinic) + Vite. */
export default defineConfig({
  testDir: './e2e',
  timeout: 90_000,
  retries: process.env.CI ? 1 : 0,
  reporter: process.env.CI ? 'github' : 'list',
  use: { baseURL: 'http://localhost:5173', trace: 'retain-on-failure' },
  projects: [{ name: 'chromium', use: { ...devices['Desktop Chrome'] } }],
  webServer: [
    {
      command: process.platform === 'win32'
        ? '..\\backend\\.venv\\Scripts\\python -m uvicorn app.main:app --app-dir ../backend --port 8000'
        : '../backend/.venv/bin/python -m uvicorn app.main:app --app-dir ../backend --port 8000',
      url: 'http://127.0.0.1:8000/api/health',
      reuseExistingServer: !process.env.CI,
      timeout: 180_000,
      env: {
        APP_ENV: 'development', MONGODB_URI: 'mongomock://', GEMINI_API_KEY: '',
        DEMO_DOCTOR_PASSWORD: 'doctor-demo-1', DEMO_FRONTDESK_PASSWORD: 'desk-demo-1',
        JWT_SECRET: 'e2e-secret-' + 'x'.repeat(40),
      },
    },
    { command: 'npm run dev', url: 'http://localhost:5173', reuseExistingServer: !process.env.CI, timeout: 60_000 },
  ],
})

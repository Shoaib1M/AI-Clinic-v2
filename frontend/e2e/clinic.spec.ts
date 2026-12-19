import { expect, test, type APIRequestContext } from '@playwright/test'

const DOCTOR_PW = process.env.DEMO_DOCTOR_PASSWORD ?? 'doctor-demo-1'
const DESK_PW = process.env.DEMO_FRONTDESK_PASSWORD ?? 'desk-demo-1'

async function apiLogin(request: APIRequestContext, username: string, password: string) {
  const r = await request.post('/api/auth/login', { data: { username, password } })
  expect(r.ok()).toBeTruthy()
  return (await r.json()).data.csrf_token as string
}

function nextWorkingDay() {
  const d = new Date(Date.now() + 86400_000)
  if (d.getDay() === 0) d.setDate(d.getDate() + 1)
  return d.toLocaleDateString('en-CA', { timeZone: 'Asia/Kolkata' })
}

test('front desk books, patient completes intake, doctor sees a triaged differential', async ({ page, request, browser }) => {
  // 1. Front desk books a visit through the API (clash detection etc. is covered by backend tests)
  const csrf = await apiLogin(request, 'frontdesk', DESK_PW)
  const headers = { 'X-CSRF-Token': csrf }
  const doctors = (await (await request.get('/api/users/doctors')).json()).data
  const dr = doctors.find((d: { username: string }) => d.username === 'dr.mehta')
  const patient = (await (await request.post('/api/patients', { headers, data: {
    full_name: `Esha Test ${Date.now() % 100000}`.replace(/\d/g, (c) => 'abcdefghij'[+c]), phone: '+91 90000 12345', sex: 'F', birth_year: 1985,
  } })).json()).data
  const day = nextWorkingDay()
  const slots = (await (await request.get('/api/appointments/slots', { params: { doctor_id: dr.id, day } })).json()).data
  const slot = slots.find((s: { available: boolean }) => s.available)
  const booked = await request.post('/api/appointments', { headers, data: { patient_id: patient.id, doctor_id: dr.id, starts_at: slot.starts_at, duration_min: 15 } })
  expect(booked.status()).toBe(201)
  const appt = (await booked.json()).data
  const clash = await request.post('/api/appointments', { headers, data: { patient_id: patient.id, doctor_id: dr.id, starts_at: slot.starts_at } })
  expect(clash.status()).toBe(409)

  // 2. Patient opens the link on a phone-sized screen and answers
  const phone = await browser.newPage({ viewport: { width: 390, height: 844 } })
  await phone.goto(new URL(appt.intake_link).pathname)
  await expect(phone.getByRole('heading', { name: /what brings you in/ })).toBeVisible()
  await phone.getByLabel('Main symptom').fill('I have had a cough and fever for three days')
  await phone.getByRole('button', { name: 'Continue' }).click()
  const thanks = phone.getByRole('heading', { name: /Thank you/ })
  const no = phone.getByRole('button', { name: 'No', exact: true })
  const cont = phone.getByRole('button', { name: 'Continue' })
  for (let i = 0; i < 30; i++) {
    await expect(thanks.or(no.first()).or(cont)).toBeVisible({ timeout: 45_000 }) // wait for the next screen
    if (await thanks.isVisible()) break
    const before = await phone.getByRole('heading', { level: 1 }).textContent()
    if (await no.first().isVisible()) await no.first().click()
    else await cont.click()
    await expect(phone.getByRole('heading', { level: 1 })).not.toHaveText(before ?? '', { timeout: 45_000 })
  }
  await expect(phone.getByRole('heading', { name: /Thank you/ })).toBeVisible()
  await expect(phone.getByText(/%/)).toHaveCount(0) // no predictions shown to patients

  // 3. Doctor signs in through the UI and reviews the case
  await page.goto('/login')
  await page.getByLabel('Username').fill('dr.mehta')
  await page.getByLabel('Password').fill(DOCTOR_PW)
  await page.getByRole('button', { name: 'Sign in' }).click()
  await expect(page.getByRole('heading', { name: 'Triage queue' })).toBeVisible()
  await page.goto(`/app/appointments/${appt.id}`)
  await expect(page.getByRole('heading', { name: 'Model differential' })).toBeVisible()
  await expect(page.getByText('Pre-visit note')).toBeVisible()
  await expect(page.getByText(/Chief complaint/)).toBeVisible()
  await expect(page.getByText(/I have had a cough and fever/).first()).toBeVisible()

  // 4. Ctrl+K finds the patient
  await page.keyboard.press('Control+k')
  await page.getByRole('dialog', { name: 'Command palette' }).getByLabel('Search').fill(patient.full_name.slice(0, 8))
  await expect(page.getByRole('option', { name: new RegExp(patient.code) })).toBeVisible()
})

test('public model card renders the comparison', async ({ page }) => {
  await page.goto('/model')
  await expect(page.getByRole('heading', { name: /How the intake model was chosen/ })).toBeVisible()
  await expect(page.getByRole('heading', { name: 'Model comparison' })).toBeVisible()
})

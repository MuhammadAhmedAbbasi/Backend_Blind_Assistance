import { expect, test } from '@playwright/test'
import AxeBuilder from '@axe-core/playwright'

async function enter(page: import('@playwright/test').Page) {
  await page.goto('/#/login')
  await page.getByRole('button', { name: 'Continue as a demo guest' }).click()
  await expect(
    page.getByRole('heading', { name: 'Hello, Alex.' }),
  ).toBeVisible()
}

const result = {
  audio: null,
  text_command: '前方有椅子，请停下并确认路况。',
  imp_image_info: [{ id: 1, label: 'chair', zone: 'left Near', depth: 2 }],
  other_image_info: [],
  resized_image: null,
  mode_selection: 'detection',
  medicine_info: null,
}
const png = Buffer.from(
  'iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAQAAAC1HAwCAAAAC0lEQVR42mP8/x8AAwMCAO+a5u0AAAAASUVORK5CYII=',
  'base64',
)

test('product experience loads local assets and demo login opens workspace', async ({
  page,
}) => {
  const errors: string[] = []
  page.on('pageerror', (error) => errors.push(error.message))
  await page.goto('/')
  await expect(
    page.getByRole('heading', { name: /The world.*Beyond sight/ }),
  ).toBeVisible()
  await expect(page.getByAltText('PICO 4 headset, front view')).toBeVisible()
  for (const image of await page.locator('img').all()) {
    await image.scrollIntoViewIfNeeded()
    await expect
      .poll(() =>
        image.evaluate(
          (item) =>
            (item as HTMLImageElement).complete &&
            (item as HTMLImageElement).naturalWidth > 0,
        ),
      )
      .toBe(true)
  }
  await page.evaluate(() => window.scrollTo(0, 0))
  await page
    .getByRole('button', { name: 'Enter workspace', exact: true })
    .click()
  await page.getByLabel('Your name').fill('Jordan Lee')
  await page.getByLabel('Email address').fill('jordan@example.com')
  await page.getByRole('button', { name: 'Enter my workspace' }).click()
  await expect(
    page.getByRole('heading', { name: 'Hello, Jordan.' }),
  ).toBeVisible()
  await page.reload()
  await expect(
    page.getByRole('heading', { name: 'Hello, Jordan.' }),
  ).toBeVisible()
  expect(errors).toEqual([])
})

test('showcase runs, switches scenes, pauses, saves summary and signs out', async ({
  page,
}) => {
  await enter(page)
  await page.getByRole('button', { name: 'Start session', exact: true }).click()
  await expect(page.locator('.spoken-text')).toContainText('行人')
  await expect(page.locator('.session-mode-label')).toContainText('SIMULATED')
  await page.getByRole('button', { name: /Indoor awareness/ }).click()
  await expect(page.locator('.spoken-text')).toContainText('椅子和桌子')
  await page.getByRole('button', { name: 'Pause session', exact: true }).click()
  await expect(
    page.getByRole('button', { name: 'Resume session' }),
  ).toBeVisible()
  await page.getByRole('button', { name: 'End session', exact: true }).click()
  await page
    .getByRole('button', { name: 'Session history', exact: true })
    .click()
  await expect(
    page.getByRole('heading', { name: 'Showcase session' }),
  ).toBeVisible()
  await expect(
    page.getByText('No camera images or audio recordings are stored.', {
      exact: false,
    }),
  ).toBeVisible()
  await page.getByRole('button', { name: 'Leave workspace' }).click()
  await expect(
    page.getByRole('heading', { name: /The world.*Beyond sight/ }),
  ).toBeVisible()
})

test('upload preserves multipart contract and renders a real-shaped response', async ({
  page,
}) => {
  let body = ''
  await page.route('**/algorithm/api/blind/detect/', async (route) => {
    body = route.request().postDataBuffer()?.toString() || ''
    await route.fulfill({ json: result })
  })
  await enter(page)
  await page.getByRole('button', { name: 'Upload image', exact: true }).click()
  await page
    .getByLabel('Choose scene image')
    .setInputFiles({ name: 'scene.png', mimeType: 'image/png', buffer: png })
  await page.getByRole('button', { name: 'Analyze image', exact: true }).click()
  await expect(page.locator('.spoken-text')).toHaveText(result.text_command)
  await expect(page.locator('.session-mode-label')).toContainText('REAL AI')
  expect(body).toContain('name="glasses_mode"')
  expect(body).toContain('detection')
  expect(body).toContain('name="file"; filename="scene.png"')
  await expect(page.locator('.detected-objects')).toContainText('chair')
  await page.getByRole('button', { name: 'Showcase', exact: true }).click()
  await expect(page.locator('.spoken-text')).toHaveText(
    'Let the world tell you a little more.',
  )
  await expect(page.locator('.detected-objects')).not.toContainText('chair')
})

test('upload errors are actionable and recoverable', async ({ page }) => {
  await enter(page)
  await page.getByRole('button', { name: 'Upload image', exact: true }).click()
  await page.getByLabel('Choose scene image').setInputFiles({
    name: 'invalid.txt',
    mimeType: 'text/plain',
    buffer: Buffer.from('invalid'),
  })
  await expect(page.getByRole('alert')).toContainText('JPEG, PNG, or WebP')
  await expect(
    page.getByRole('button', { name: 'Analyze image', exact: true }),
  ).toBeDisabled()
  await page
    .getByLabel('Choose scene image')
    .setInputFiles({ name: 'scene.png', mimeType: 'image/png', buffer: png })
  await page.route('**/algorithm/api/blind/detect/', (route) =>
    route.fulfill({
      status: 503,
      json: { detail: 'Inference capacity reached; retry later' },
    }),
  )
  await page.getByRole('button', { name: 'Analyze image', exact: true }).click()
  await expect(page.getByRole('alert')).toContainText(
    'Inference capacity reached',
  )
  await expect(
    page.getByRole('button', { name: 'Analyze image', exact: true }),
  ).toBeEnabled()
})

test('preferences validate the WebSocket port and persist accessible display controls', async ({
  page,
}) => {
  await enter(page)
  await page.getByRole('button', { name: 'Preferences', exact: true }).click()
  await page.getByLabel('Guidance WebSocket').fill('ws://localhost:8888/')
  await page.getByRole('button', { name: 'Save preferences' }).click()
  await expect(page.getByRole('status')).toContainText('Use port 8766')
  await page.getByLabel('Guidance WebSocket').fill('ws://localhost:8766/')
  await page.getByRole('switch', { name: /Larger instruction text/ }).check()
  await page.getByRole('switch', { name: /Stronger contrast/ }).check()
  await page.getByLabel('Showcase language').selectOption('EN')
  await page.getByRole('button', { name: 'Save preferences' }).click()
  await expect(page.getByRole('status')).toContainText('Preferences saved')
  await expect(page.locator('.large-text.high-contrast')).toBeVisible()
  await page.getByRole('button', { name: 'Live session', exact: true }).click()
  await page.getByRole('button', { name: 'Start session', exact: true }).click()
  await expect(page.locator('.spoken-text')).toContainText('A pedestrian')
})

test('camera sends existing protocol, ignores heartbeat, displays result and closes on pause', async ({
  page,
}) => {
  const frames: Record<string, unknown>[] = []
  await page.routeWebSocket('ws://127.0.0.1:8766/', (socket) => {
    socket.send(JSON.stringify({ mode_selection: 'Heartbeat', audio: null }))
    socket.onMessage((message) => {
      frames.push(JSON.parse(String(message)))
      socket.send(JSON.stringify(result))
    })
  })
  await enter(page)
  await page.getByRole('button', { name: 'Live camera', exact: true }).click()
  await page.getByRole('button', { name: 'Start session', exact: true }).click()
  await expect(page.locator('.spoken-text')).toHaveText(result.text_command)
  expect(frames.length).toBeGreaterThan(0)
  expect(Object.keys(frames[0]).sort()).toEqual(['image', 'mode', 'send_time'])
  expect(frames[0].mode).toBe('detection')
  expect(typeof frames[0].image).toBe('string')
  await page.getByRole('button', { name: 'Pause session', exact: true }).click()
  const state = await page
    .locator('video')
    .evaluate((video) =>
      (video as HTMLVideoElement).srcObject instanceof MediaStream
        ? ((video as HTMLVideoElement).srcObject as MediaStream)
            .getTracks()
            .every((track) => track.readyState === 'ended')
        : true,
    )
  expect(state).toBe(true)
  await page
    .getByRole('button', { name: 'Resume session', exact: true })
    .click()
  await expect(page.locator('.spoken-text')).toHaveText(result.text_command)
  await page.getByRole('button', { name: 'Preferences', exact: true }).click()
  await page.getByRole('button', { name: 'Live session', exact: true }).click()
  await expect(
    page.getByRole('button', { name: 'Resume session', exact: true }),
  ).toBeVisible()
})

test('desktop, tablet and mobile have no horizontal overflow or runtime errors', async ({
  page,
}) => {
  const errors: string[] = []
  page.on('pageerror', (error) => errors.push(error.message))
  for (const width of [1440, 900, 390]) {
    await page.setViewportSize({ width, height: 900 })
    await page.goto('/')
    await expect(
      page.getByRole('heading', { name: /The world.*Beyond sight/ }),
    ).toBeVisible()
    expect(
      await page.evaluate(
        () => document.documentElement.scrollWidth <= window.innerWidth,
      ),
    ).toBe(true)
    await page
      .getByAltText('A city street used as an illustrative showcase scene')
      .scrollIntoViewIfNeeded()
    await expect
      .poll(() =>
        page
          .getByAltText('A city street used as an illustrative showcase scene')
          .evaluate((image) => (image as HTMLImageElement).complete),
      )
      .toBe(true)
    await page.evaluate(() => window.scrollTo(0, 0))
    await page.screenshot({
      path: `test-results/home-${width}.png`,
      fullPage: true,
      animations: 'disabled',
    })
    await enter(page)
    await page
      .getByRole('button', { name: 'Start session', exact: true })
      .click()
    await expect(page.locator('.spoken-text')).toContainText('行人')
    expect(
      await page.evaluate(
        () => document.documentElement.scrollWidth <= window.innerWidth,
      ),
    ).toBe(true)
    await page.screenshot({
      path: `test-results/workspace-${width}.png`,
      fullPage: true,
      animations: 'disabled',
    })
  }
  expect(errors).toEqual([])
})

test('keyboard entry, service status, and camera denial have usable outcomes', async ({
  page,
}) => {
  await page.goto('/')
  await page.keyboard.press('Tab')
  await expect(
    page.getByRole('link', { name: 'Skip to content' }),
  ).toBeFocused()
  await page.keyboard.press('Enter')
  await enter(page)
  await page.route('**/backend/openapi.json', (route) =>
    route.fulfill({ status: 502 }),
  )
  await page
    .getByRole('button', { name: 'Device & connection', exact: true })
    .click()
  await page.getByRole('button', { name: 'Check AI service' }).click()
  await expect(
    page.getByText('HTTP service unavailable', { exact: true }),
  ).toBeVisible()
  await page.getByRole('button', { name: 'Live session', exact: true }).click()
  await page.evaluate(() => {
    navigator.mediaDevices.getUserMedia = async () => {
      throw new DOMException('Camera permission was denied.', 'NotAllowedError')
    }
  })
  await page.getByRole('button', { name: 'Live camera', exact: true }).click()
  await page.getByRole('button', { name: 'Start session', exact: true }).click()
  await expect(page.getByRole('alert')).toContainText(
    'Camera permission was denied',
  )
  await expect(
    page.getByRole('button', { name: 'Start session', exact: true }),
  ).toBeEnabled()
})

test('mobile navigation and demo entry stay usable with reduced motion', async ({
  page,
}) => {
  await page.setViewportSize({ width: 360, height: 800 })
  await page.emulateMedia({ reducedMotion: 'reduce' })
  await page.goto('/')
  await page.getByRole('button', { name: 'Open navigation' }).click()
  await expect(page.getByRole('link', { name: 'The wearable' })).toBeVisible()
  await page.getByRole('link', { name: 'The wearable' }).click()
  await expect(
    page.getByRole('button', { name: 'Open navigation' }),
  ).toBeVisible()
  await enter(page)
  await page.getByRole('button', { name: 'Preferences', exact: true }).click()
  await expect(
    page.getByRole('heading', { name: 'A personal perspective.' }),
  ).toBeVisible()
  expect(
    await page.evaluate(
      () => document.documentElement.scrollWidth <= innerWidth,
    ),
  ).toBe(true)
})

test('home, demo login and workspace pass automated WCAG AA checks', async ({
  page,
}) => {
  for (const path of ['/', '/#/login']) {
    await page.goto(path)
    const results = await new AxeBuilder({ page })
      .withTags(['wcag2a', 'wcag2aa', 'wcag21aa'])
      .analyze()
    expect(
      results.violations.map(({ id, nodes }) => ({
        id,
        targets: nodes.map((node) => node.target),
      })),
    ).toEqual([])
  }
  await enter(page)
  await page.getByRole('button', { name: 'Start session', exact: true }).click()
  const results = await new AxeBuilder({ page })
    .withTags(['wcag2a', 'wcag2aa', 'wcag21aa'])
    .analyze()
  expect(
    results.violations.map(({ id, nodes }) => ({
      id,
      targets: nodes.map((node) => node.target),
    })),
  ).toEqual([])
})

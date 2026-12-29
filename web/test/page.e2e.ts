/** The whole story in a real browser, on the finished build: fail, find the wrong turn, learn, get better. */
import { expect, test, type Page } from '@playwright/test'

const own = ['blob:', 'data:', 'http://localhost']

/** How many red points a picture has, on a black ground. A Mac once showed no lines at all, while every text on the page was right. */
async function red(page: Page, png: string): Promise<number> {
  return page.evaluate(async (data) => {
    const image = await createImageBitmap(new Blob([Uint8Array.from(atob(data), (c) => c.charCodeAt(0))]))
    const canvas = Object.assign(document.createElement('canvas'), { width: image.width, height: image.height })
    const c = canvas.getContext('2d')!
    c.fillRect(0, 0, image.width, image.height)
    c.drawImage(image, 0, 0)
    const { data: points } = c.getImageData(0, 0, image.width, image.height)
    let count = 0
    for (let i = 0; i < points.length; i += 4) if (points[i] > 90 && points[i] > 1.5 * points[i + 2]) count++
    return count / (image.width / document.querySelector('.stage canvas')!.clientWidth) ** 2
  }, png)
}

const onScreen = async (page: Page) => (await page.locator('.stage canvas').screenshot()).toString('base64')

/** The drawing with its own alpha. It can only be read in the frame that draws it, so this asks for a new frame first. */
const inCanvas = (page: Page) =>
  page.evaluate(() => new Promise<string>((done) => {
    dispatchEvent(new Event('resize'))
    requestAnimationFrame(() => done(document.querySelector<HTMLCanvasElement>('.stage canvas')!.toDataURL().split(',')[1]))
  }))

test('fails, finds the wrong turn, learns from it, and never talks to another server', async ({ page }) => {
  const outside: string[] = []
  const problems: string[] = []
  page.on('request', (r) => {
    if (!own.some((start) => r.url().startsWith(start))) outside.push(r.url())
  })
  page.on('pageerror', (e) => problems.push(e.message))
  page.on('console', (m) => {
    if (m.type() === 'error') problems.push(m.text())
  })

  await page.goto('/')
  await expect(page.locator('.run.failed')).toBeVisible({ timeout: 60_000 })
  await expect(page.getByRole('button', { name: 'Find the wrong turn' })).toHaveCSS('font-weight', '550') // the CSS minifier once dropped this
  await page.getByRole('button', { name: 'Find the wrong turn' }).click()
  await expect(page.locator('.run.found')).toBeVisible({ timeout: 60_000 })
  await expect(page.locator('.steps .wrong')).toHaveCount(1)
  await expect.poll(async () => red(page, await onScreen(page)), { timeout: 15_000 }).toBeGreaterThan(800) // the beam on that step. Without it: 340
  await expect.poll(async () => red(page, await inCanvas(page)), { timeout: 15_000 }).toBeGreaterThan(500) // Safari on a Mac shows light only if it has alpha. Without alpha: 0
  await expect(async () => { // one honest try per click, and the best move saves this run in 99 of 100
    await page.getByRole('button', { name: 'Take the other turn' }).click()
    await expect(page.locator('.run.saved')).toBeVisible({ timeout: 5_000 })
  }).toPass({ timeout: 60_000 })

  await page.getByRole('button', { name: 'Start learning' }).click()
  await expect(page.locator('.run').getByRole('button', { name: 'Waiting for the learning below' })).toBeDisabled() // one engine, one job
  await expect(page.locator('.learn.done')).toBeVisible({ timeout: 300_000 })
  const [before, after] = (await page.locator('.learn h2').innerText()).match(/\d+/g)!.map(Number)
  expect(after).toBeGreaterThan(before + 15)

  await page.getByRole('button', { name: 'Send it back to the first incident' }).click()
  await expect(page.locator('.run')).toHaveClass(/solved|failed/, { timeout: 60_000 })
  const [, old, trained] = (await page.locator('.run .say p').innerText()).match(/the old model solved this incident (\d+) times and the one you just trained (\d+) times/)!.map(Number)
  expect(trained).toBeGreaterThan(old)

  await page.getByRole('button', { name: 'Undo the training' }).click()
  await expect(page.locator('.learn.idle')).toBeVisible()
  expect(outside).toEqual([])
  expect(problems).toEqual([])
})

/** The whole story in a real browser, on the finished build: fail, find the wrong turn, learn, get better. */
import { expect, test, type Page } from '@playwright/test'

const own = ['blob:', 'data:', 'http://localhost']

/** How many red points the picture shows. A Mac once showed no lines at all, while every text on the page was right. */
async function red(page: Page): Promise<number> {
  const shot = (await page.locator('.stage canvas').screenshot()).toString('base64')
  return page.evaluate(async (png) => {
    const image = await createImageBitmap(new Blob([Uint8Array.from(atob(png), (c) => c.charCodeAt(0))]))
    const canvas = Object.assign(document.createElement('canvas'), { width: image.width, height: image.height })
    const c = canvas.getContext('2d')!
    c.drawImage(image, 0, 0)
    const { data } = c.getImageData(0, 0, image.width, image.height)
    let count = 0
    for (let i = 0; i < data.length; i += 4) if (data[i] > 90 && data[i] > 1.5 * data[i + 2]) count++
    return count / devicePixelRatio ** 2
  }, shot)
}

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
  await expect.poll(() => red(page), { timeout: 15_000 }).toBeGreaterThan(800) // the beam on that step. Without the picture it is 340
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

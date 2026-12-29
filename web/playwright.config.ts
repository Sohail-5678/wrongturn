import { defineConfig, devices } from '@playwright/test'

const software = ['--use-angle=swiftshader', '--enable-unsafe-swiftshader'] // draws WebGL without a graphics card

export default defineConfig({
  testDir: 'test',
  testMatch: '*.e2e.ts',
  timeout: 420_000, // the test really trains the model, on software graphics and few cores
  use: { baseURL: 'http://localhost:4173' },
  projects: [
    { name: 'chrome', use: { browserName: 'chromium', launchOptions: { executablePath: process.env.CHROMIUM || undefined, args: software } } },
    { name: 'firefox', use: { browserName: 'firefox' } },
    { name: 'safari', use: { browserName: 'webkit' } },
    { name: 'iphone', use: devices['iPhone 15'] },
  ],
  webServer: { command: 'npx vite preview --port 4173 --strictPort', url: 'http://localhost:4173', reuseExistingServer: !process.env.CI },
})

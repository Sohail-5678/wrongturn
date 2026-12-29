import react from '@vitejs/plugin-react'
import { defineConfig } from 'vite'

const host = process.env.VERCEL_PROJECT_PRODUCTION_URL // link previews need the full address, the page itself does not

export default defineConfig({
  base: './', // works at any address, also in a sub-folder
  plugins: [react(), { name: 'site-address', transformIndexHtml: (html) => html.replaceAll('%SITE%', host ? `https://${host}/` : './') }],
  server: { fs: { allow: ['..'] } }, // the results are read from the folder next door
  worker: { format: 'es' },
  build: { target: 'es2022', assetsInlineLimit: 0 },
})

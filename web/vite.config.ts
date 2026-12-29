import react from '@vitejs/plugin-react'
import { defineConfig } from 'vite'

const site = process.env.SITE_URL ?? './' // link previews need the full address, the page itself does not

export default defineConfig({
  base: './', // works at any address: GitHub Pages, a sub-folder, or a local file server
  plugins: [react(), { name: 'site-address', transformIndexHtml: (html) => html.replaceAll('%SITE%', site) }],
  server: { fs: { allow: ['..'] } }, // the results are read from the folder next door
  worker: { format: 'es' },
  build: { target: 'es2022', assetsInlineLimit: 0 },
})

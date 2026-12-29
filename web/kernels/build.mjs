// Compiles kernels.ts to WebAssembly and stores it as text, so workers can load it without a request.
import { execFileSync } from 'node:child_process'
import { readFileSync, writeFileSync } from 'node:fs'
import { dirname, join } from 'node:path'
import { fileURLToPath } from 'node:url'

const here = dirname(fileURLToPath(import.meta.url))
const wasm = join(here, 'kernels.wasm')
const asc = join(here, '..', 'node_modules', 'assemblyscript', 'bin', 'asc.js')
execFileSync('node', [asc, join(here, 'kernels.ts'), '-o', wasm, '-O3', '--converge', '--noAssert', '--runtime', 'stub', '--enable', 'simd', '--importMemory'], { stdio: 'inherit' })
const bytes = readFileSync(wasm)
writeFileSync(join(here, '..', 'src', 'engine', 'kernels.gen.ts'), `// Built by kernels/build.mjs from kernels/kernels.ts. Do not edit.\nexport default '${bytes.toString('base64')}'\n`)
console.log(`kernels: ${bytes.length} bytes`)

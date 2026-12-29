/** Downloads the model, shows it arriving, and starts one copy of the engine per spare core. */
import EngineWorker from '../engine/worker?worker&inline'
import { Lab } from '../engine/lab'
import { matrixShapes, type Config } from '../engine/model'
import { Pool } from '../engine/pool'
import type { Vocabulary } from '../engine/tokenizer'
import type { Scene } from './scene'

const file = (name: string) => new URL(name, document.baseURI).href

export async function boot(scene: Scene): Promise<Lab> {
  const about = await fetch(file('model.json'))
  if (!about.ok) throw new Error(`model.json: ${about.status}`)
  const { config, vocabulary } = (await about.json()) as { config: Config; vocabulary: Vocabulary }
  const cloud = scene.openCloud(config)
  const shapes = matrixShapes(config)
  const scales = shapes.reduce((n, [rows]) => n + rows, 0) * 4 // these come first in the file
  const bytes = new Uint8Array(scales + shapes.reduce((n, [rows, columns]) => n + rows * columns, 0))

  const response = await fetch(file('model.bin'))
  if (!response.ok || !response.body) throw new Error(`model.bin: ${response.status}`)
  const reader = response.body.getReader()
  let at = 0
  for (;;) {
    const { done, value } = await reader.read()
    if (done) break
    if (at + value.length > bytes.length) throw new Error('the model file is too long')
    bytes.set(value, at)
    const from = Math.max(0, at - scales)
    at += value.length
    if (at > scales) {
      cloud?.add(from, bytes.subarray(scales + from, at))
      scene.arrive(at - scales)
    }
  }
  if (at !== bytes.length) throw new Error('the model file was cut short')

  const cores = navigator.hardwareConcurrency || 4
  const pool = await Pool.open(() => new EngineWorker(), config, vocabulary, bytes.buffer, Math.max(1, Math.min(8, cores - 1)))
  return new Lab(pool, config, (Math.random() * 2 ** 32) >>> 0)
}

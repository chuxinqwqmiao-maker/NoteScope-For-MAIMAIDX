import assert from 'node:assert/strict'
import {existsSync, mkdirSync, mkdtempSync, readFileSync, rmSync, writeFileSync} from 'node:fs'
import {tmpdir} from 'node:os'
import {join} from 'node:path'
import {tasksRoot, usageRoot} from './legacy_migration.mjs'

const root = mkdtempSync(join(tmpdir(), 'ns-legacy-'))
const prior = {
  HOME: process.env.HOME,
  USERPROFILE: process.env.USERPROFILE,
  DSH_HOME: process.env.DSH_HOME,
  CODEX_HOME: process.env.CODEX_HOME,
  NOTESCOPE_TASK_HOME: process.env.NOTESCOPE_TASK_HOME,
}
function put(path, text) {
  mkdirSync(join(path, '..'), {recursive: true})
  writeFileSync(path, text)
}
try {
  const data = join(root, 'data')
  const dsh = join(root, 'dsh')
  const codex = join(root, 'codex')
  process.env.HOME = data
  process.env.USERPROFILE = data
  process.env.DSH_HOME = dsh
  process.env.CODEX_HOME = codex
  delete process.env.NOTESCOPE_TASK_HOME
  put(join(dsh, 'notescope', 'tasks', 'one', 'task.json'), 'dsh')
  put(join(codex, 'notescope', 'tasks', 'two', 'task.json'), 'codex')
  put(join(dsh, 'notescope', 'usage', 'meter.json'), 'usage')
  put(join(dsh, 'notescope', 'usage', 'refs', 'ref.json'), 'ref')
  const target = join(data, '.notescope')
  assert.equal(tasksRoot('DSH'), join(target, 'tasks', 'dsh'))
  assert.equal(tasksRoot('Codex'), join(target, 'tasks', 'codex'))
  assert.equal(usageRoot(), join(target, 'usage'))
  assert.equal(readFileSync(join(target, 'tasks', 'dsh', 'one', 'task.json'), 'utf8'), 'dsh')
  assert.equal(readFileSync(join(target, 'tasks', 'codex', 'two', 'task.json'), 'utf8'), 'codex')
  assert.equal(readFileSync(join(target, 'usage', 'meter.json'), 'utf8'), 'usage')
  assert.equal(readFileSync(join(target, 'usage', 'refs', 'ref.json'), 'utf8'), 'ref')
  assert(!existsSync(join(dsh, 'notescope', 'tasks')))
  assert(!existsSync(join(codex, 'notescope', 'tasks')))
  assert(!existsSync(join(dsh, 'notescope', 'usage')))

  put(join(dsh, 'notescope', 'tasks', 'same', 'task.json'), 'old')
  put(join(dsh, 'notescope', 'tasks', 'same', 'extra.json'), 'extra')
  put(join(target, 'tasks', 'dsh', 'same', 'task.json'), 'new')
  assert.equal(tasksRoot('DSH'), join(target, 'tasks', 'dsh'))
  assert.equal(readFileSync(join(target, 'tasks', 'dsh', 'same', 'task.json'), 'utf8'), 'new')
  assert.equal(readFileSync(join(target, 'tasks', 'dsh', 'same', 'extra.json'), 'utf8'), 'extra')
  assert.equal(readFileSync(join(dsh, 'notescope', 'tasks', 'same', 'task.json'), 'utf8'), 'old')

  put(join(dsh, 'notescope', 'tasks', 'other', 'task.json'), 'old')
  process.env.NOTESCOPE_TASK_HOME = join(root, 'custom')
  assert.equal(tasksRoot('DSH'), join(root, 'custom', 'dsh'))
  assert(existsSync(join(dsh, 'notescope', 'tasks', 'other', 'task.json')))
} finally {
  for (const [key, value] of Object.entries(prior)) {
    if (value === undefined) delete process.env[key]
    else process.env[key] = value
  }
  rmSync(root, {recursive: true, force: true})
}
console.log('PASS legacy task and usage migration')

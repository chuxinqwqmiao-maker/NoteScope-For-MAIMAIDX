import assert from 'node:assert/strict'
import {existsSync, mkdirSync, mkdtempSync, readFileSync, rmSync, writeFileSync} from 'node:fs'
import {tmpdir} from 'node:os'
import {join} from 'node:path'
import {locateTask, tasksRoot, usageRoot} from './legacy_migration.mjs'
import {home} from './paths.mjs'
import {taskPath} from './workers.mjs'

const root = mkdtempSync(join(tmpdir(), 'ns-legacy-'))
const prior = {
  HOME: process.env.HOME,
  USERPROFILE: process.env.USERPROFILE,
  DSH_HOME: process.env.DSH_HOME,
  CODEX_HOME: process.env.CODEX_HOME,
  NOTESCOPE_TASK_HOME: process.env.NOTESCOPE_TASK_HOME,
  NOTESCOPE_HOME: process.env.NOTESCOPE_HOME,
  XDG_DATA_HOME: process.env.XDG_DATA_HOME,
  APPDATA: process.env.APPDATA,
  LOCALAPPDATA: process.env.LOCALAPPDATA,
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
  delete process.env.XDG_DATA_HOME
  delete process.env.APPDATA
  delete process.env.LOCALAPPDATA
  process.env.NOTESCOPE_HOME = join(data, 'home')
  const dshId = '11111111-1111-4111-8111-111111111111'
  const codexId = '22222222-2222-4222-8222-222222222222'
  put(join(dsh, 'notescope', 'tasks', dshId, 'task.json'), '{}')
  put(join(codex, 'notescope', 'tasks', codexId, 'task.json'), '{}')
  put(join(dsh, 'notescope', 'usage', 'meter.json'), 'usage')
  put(join(dsh, 'notescope', 'usage', 'refs', 'ref.json'), 'ref')
  const target = join(data, 'home')
  assert.equal(tasksRoot('DSH'), join(target, 'tasks', 'dsh'))
  assert.equal(locateTask('DSH', dshId), join(dsh, 'notescope', 'tasks', dshId))
  assert.equal(locateTask('Codex', codexId), join(codex, 'notescope', 'tasks', codexId))
  assert.equal(taskPath(dshId), join(dsh, 'notescope', 'tasks', dshId))
  assert(existsSync(join(dsh, 'notescope', 'tasks', dshId, 'task.json')))
  assert(!existsSync(join(target, 'tasks', 'dsh')))
  assert.equal(usageRoot(), join(target, 'usage'))
  assert.equal(readFileSync(join(target, 'usage', 'meter.json'), 'utf8'), 'usage')
  assert.equal(readFileSync(join(target, 'usage', 'refs', 'ref.json'), 'utf8'), 'ref')
  assert(!existsSync(join(dsh, 'notescope', 'usage')))
  process.env.NOTESCOPE_TASK_HOME = join(root, 'custom')
  assert.equal(tasksRoot('DSH'), join(root, 'custom', 'dsh'))
  assert.equal(locateTask('DSH', dshId), null)
  delete process.env.NOTESCOPE_HOME
  const platformHome = home()
  assert.notEqual(platformHome, target)
  const legacy = join(data, '.notescope')
  mkdirSync(join(legacy, 'models'), {recursive: true})
  writeFileSync(join(legacy, 'models', 'marker'), 'old')
  mkdirSync(join(platformHome, 'tasks', 'dsh'), {recursive: true})
  writeFileSync(join(platformHome, 'desktop.ini'), 'system')
  writeFileSync(join(platformHome, 'tasks', 'Thumbs.db'), 'system')
  assert.equal(home(), legacy)
  writeFileSync(join(platformHome, 'unknown.bin'), 'new')
  assert.throws(() => home(), /NOTESCOPE_HOME/)
  process.env.NOTESCOPE_HOME = join(data, 'chosen')
  assert.equal(home(), join(data, 'chosen'))
} finally {
  for (const [key, value] of Object.entries(prior)) {
    if (value === undefined) delete process.env[key]
    else process.env[key] = value
  }
  rmSync(root, {recursive: true, force: true})
}
console.log('PASS legacy task lookup and usage migration')

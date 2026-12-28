/** NoteScope user-data paths, matching notescope_paths.py. */
import {lstatSync, readdirSync} from 'node:fs'
import {homedir} from 'node:os'
import {isAbsolute, join, resolve} from 'node:path'

const envName = name => String(process.env[name] ?? '').trim()

function expandHome(value) {
  if (value === '~') return homedir()
  if (value.startsWith('~/') || value.startsWith('~\\')) return join(homedir(), value.slice(2))
  return value
}

const SYSTEM_FILES = new Set(['desktop.ini', 'thumbs.db', '.ds_store', '.directory'])

function inspectionError(path) {
  return new Error(`无法检查 NoteScope 数据目录：${path}。请检查权限，或设置 NOTESCOPE_HOME 指定数据目录。`)
}

function hasData(path) {
  let info
  try {
    info = lstatSync(path)
  } catch (error) {
    if (error.code === 'ENOENT') return false
    throw inspectionError(path)
  }
  if (info.isSymbolicLink() || !info.isDirectory()) return true
  const folders = [path]
  while (folders.length) {
    const folder = folders.pop()
    let entries
    try {
      entries = readdirSync(folder, {withFileTypes: true})
    } catch {
      throw inspectionError(folder)
    }
    for (const entry of entries) {
      if (entry.isSymbolicLink()) return true
      if (entry.isDirectory()) {
        folders.push(join(folder, entry.name))
      } else if (!(entry.isFile() && SYSTEM_FILES.has(entry.name.toLowerCase()))) {
        return true
      }
    }
  }
  return false
}

export function home() {
  const override = envName('NOTESCOPE_HOME')
  if (override) return resolve(expandHome(override))
  let base
  if (process.platform === 'win32') {
    const appdata = envName('LOCALAPPDATA')
    base = appdata && isAbsolute(appdata) ? appdata : join(homedir(), 'AppData', 'Local')
  } else if (process.platform === 'darwin') {
    base = join(homedir(), 'Library', 'Application Support')
  } else {
    const xdg = envName('XDG_DATA_HOME')
    base = xdg && isAbsolute(xdg) ? xdg : join(homedir(), '.local', 'share')
  }
  const defaultHome = resolve(join(base, 'notescope'))
  const legacy = resolve(join(homedir(), '.notescope'))
  if (legacy === defaultHome) return defaultHome
  const newHas = hasData(defaultHome)
  const oldHas = hasData(legacy)
  if (newHas && oldHas) {
    throw new Error(
      'NoteScope 同时检测到新旧两个数据目录中存在数据：\n' +
      `  新目录：${defaultHome}\n  旧目录：${legacy}\n` +
      '请设置 NOTESCOPE_HOME 指定要使用的目录。')
  }
  if (oldHas && !newHas) return legacy
  return defaultHome
}

export function usageRoot() {
  return join(home(), 'usage')
}

export function taskRoot(host) {
  const override = envName('NOTESCOPE_TASK_HOME')
  const base = override ? resolve(expandHome(override)) : join(home(), 'tasks')
  return join(base, host.toLowerCase())
}

/** NoteScope user-data paths, matching notescope_paths.py. */
import {homedir} from 'node:os'
import {isAbsolute, join, resolve} from 'node:path'

const envName = name => String(process.env[name] ?? '').trim()

function expandHome(value) {
  if (value === '~') return homedir()
  if (value.startsWith('~/') || value.startsWith('~\\')) return join(homedir(), value.slice(2))
  return value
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
  return resolve(join(base, 'NoteScope'))
}

export function usageRoot() {
  return join(home(), 'usage')
}

export function taskRoot(host) {
  const override = envName('NOTESCOPE_TASK_HOME')
  const base = override ? resolve(expandHome(override)) : join(home(), 'tasks')
  return join(base, host.toLowerCase())
}

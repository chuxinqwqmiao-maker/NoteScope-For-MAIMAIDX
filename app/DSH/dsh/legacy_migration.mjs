/**
 * Move legacy host-scoped NoteScope tasks and usage into the NoteScope home.
 * Temporary migration helper; remove after the migration period.
 */
import {cpSync, existsSync, lstatSync, mkdirSync, readdirSync, renameSync, rmSync} from 'node:fs'
import {homedir} from 'node:os'
import {dirname, join, resolve, sep} from 'node:path'

function home() {
  return resolve(homedir(), '.notescope')
}

function hostHome(name, fallback) {
  const value = String(process.env[name] || '').trim()
  return resolve(value || join(homedir(), fallback))
}

function isRealDir(path) {
  try {
    return lstatSync(path).isDirectory()
  } catch {
    return false
  }
}

function move(source, target) {
  if (!isRealDir(source)) return
  if (target === source || target.startsWith(source + sep) || source.startsWith(target + sep)) return
  if (!existsSync(target)) {
    try {
      mkdirSync(dirname(target), {recursive: true})
      renameSync(source, target)
      return
    } catch {
      try {
        mkdirSync(target, {recursive: true})
      } catch {
        return
      }
    }
  }
  if (!isRealDir(target)) return
  try {
    for (const name of readdirSync(source)) {
      const from = join(source, name)
      const to = join(target, name)
      if (!existsSync(to)) {
        try {
          renameSync(from, to)
          continue
        } catch {
          try {
            cpSync(from, to, {recursive: true, errorOnExist: true, force: false})
            rmSync(from, {recursive: true, force: true})
          } catch {}
        }
      } else if (isRealDir(from) && isRealDir(to)) {
        move(from, to)
      }
    }
    if (readdirSync(source).length === 0) rmSync(source, {recursive: true, force: true})
  } catch {}
}

function migrateTasks(host) {
  if (String(process.env.NOTESCOPE_TASK_HOME || '').trim()) return
  const source = join(hostHome(host === 'DSH' ? 'DSH_HOME' : 'CODEX_HOME',
    host === 'DSH' ? '.dsh' : '.codex'), 'notescope', 'tasks')
  move(source, join(home(), 'tasks', host.toLowerCase()))
}

function migrateUsage() {
  move(join(hostHome('DSH_HOME', '.dsh'), 'notescope', 'usage'), join(home(), 'usage'))
}

export function tasksRoot(host) {
  const override = String(process.env.NOTESCOPE_TASK_HOME || '').trim()
  if (override) return resolve(override, host.toLowerCase())
  migrateTasks(host)
  return join(home(), 'tasks', host.toLowerCase())
}

export function usageRoot() {
  migrateUsage()
  return join(home(), 'usage')
}

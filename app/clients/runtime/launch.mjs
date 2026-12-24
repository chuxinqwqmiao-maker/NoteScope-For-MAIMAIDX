/** Resolve the user-selected interpreter without a shell. Shared by DSHA and Antigravity. */
import {existsSync} from 'node:fs'
import {homedir} from 'node:os'
import {dirname,join,resolve} from 'node:path'
import {fileURLToPath} from 'node:url'
import {spawn} from 'node:child_process'

export const root=dirname(fileURLToPath(import.meta.url))
const windows=process.platform==='win32'
const venv=join(homedir(),'.notescope','clients-venv',windows?'Scripts':'bin',windows?'python.exe':'python')
export const python=process.env.NOTESCOPE_PYTHON || (existsSync(venv)?venv:windows?'python':'python3')
export const args=client=>['-B','-X','utf8',join(root,'runtime.py'),client]

if(process.argv[1] && resolve(process.argv[1])===fileURLToPath(import.meta.url)){
  const client=process.argv[2] || 'Antigravity'
  const env={...process.env}
  delete env.PYTHONPATH
  delete env.PYTHONHOME
  const child=spawn(python,[...args(client),...process.argv.slice(3)],
    {cwd:root,stdio:'inherit',env,windowsHide:true})
  for(const signal of ['SIGTERM','SIGINT'])process.once(signal,()=>child.kill(signal))
  child.once('error',()=>{
    console.error('NoteScope 找不到 Python。请安装 Python 3.10+ 或将 NOTESCOPE_PYTHON 指向解释器。')
    process.exitCode=1
  })
  child.once('exit',(code,signal)=>{process.exitCode=code??(signal?1:0)})
}

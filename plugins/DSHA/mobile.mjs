/** DSHA uses a relocatable user bundle. Resolve its entry after the app moves it. */
import {execFile} from 'node:child_process'
import {realpathSync} from 'node:fs'
import {createRequire} from 'node:module'
import {homedir} from 'node:os'
import {join} from 'node:path'
import {pathToFileURL} from 'node:url'
import {promisify} from 'node:util'
import * as commands from './command.mjs'
import {args,python,root} from './launch.mjs'

export const name='notescope-android'
export const inject=commands.inject
const tool='mcp__notescope__notescope_ready'
const help='NoteScope · DSHA\n/ns doctor 检查环境\n/ns test 附上手元或填写 Ubuntu 内的绝对路径，本地判定后看待核局部图。\n也可直接附上视频说“分析手元”，或只用 /ns。默认按 /ns test 分析，保留手元原声。'
const audio=' 在 DSHA 上保留手元原声。仅在用户提供本地音频且明确要求时，核对后传 reference 和 audio_offset。不要搜索、下载或补造音频。'
const shellQuote=value=>"'"+value.replaceAll("'","'\\''")+"'"

// Use the MCP client belonging to this DSH runtime. No second Cordis instance
// or web-profile path baked into the bundle, and no dependency installation.
async function hostBridge(){
  const anchors=[import.meta.url]
  if(process.argv[1]){
    try {anchors.push(pathToFileURL(realpathSync(process.argv[1])))} catch {}
  }
  for(const anchor of anchors){
    const host=createRequire(anchor)
    let bridge
    try {bridge=host.resolve('@deepseek-ai/dsh-mcp-client')}
    catch {
      try {bridge=createRequire(host.resolve('@deepseek-ai/dsh/package.json')).resolve('@deepseek-ai/dsh-mcp-client')}
      catch {continue}
    }
    return import(pathToFileURL(bridge).href)
  }
  throw new Error('DSH 未提供 dsh-mcp-client')
}

export function config(){
  const env={DSH_HOME:process.env.DSH_HOME||join(homedir(),'.dsh'),HOME:homedir(),
    OMP_NUM_THREADS:'1',OPENBLAS_NUM_THREADS:'1',MKL_NUM_THREADS:'1'}
  // Forward only known local storage overrides, never provider keys.
  for(const key of ['NOTESCOPE_HOME','NOTESCOPE_TASK_HOME','NOTESCOPE_LIBRARY','NOTESCOPE_JUDGE_MODEL',
    'NOTESCOPE_DX_MODEL','NOTESCOPE_R61_MODELS','NOTESCOPE_R8_MODELS','NOTESCOPE_CHARTS','NOTESCOPE_STATIC']){
    if(process.env[key]!==undefined)env[key]=process.env[key]
  }
  return {serverName:'notescope',transport:'stdio',command:python,args:args('DSHA'),
    cwd:root,env,toolCallTimeoutMs:900000,failOnStartupError:false}
}

export async function apply(ctx){
  let bridgeError=false
  const ready=()=>Boolean(ctx.tools.get(tool))
  async function doctor(){
    const setup=shellQuote(join(root,'setup.py'))
    const tips='Ubuntu 终端运行 python3 '+setup+' install。模型用 python3 '+setup+' models <公开版 ZIP 路径>。完成后重启 Web。'
    try {
      const {stdout}=await promisify(execFile)(python,[...args('DSHA'),'--doctor'],
        {cwd:root,timeout:30000,windowsHide:true,maxBuffer:8192,env:{...process.env,...config().env}})
      const facts=JSON.parse(stdout)
      const lines=['NoteScope '+facts.version+' · DSHA',
        facts.ready?'Python、FFmpeg、Node.js 和推理依赖可用':'缺少 '+facts.missing.join('、'),
        facts.weights_found?'找到判定权重，实际推理由 ready 自检':'尚未找到判定权重',
        facts.dx_enabled?'找到 DX 参数':'未找到 DX 参数',
        ready()?'MCP 已连接':bridgeError?'未能加载 DSH 内置 MCP 组件，请检查 DSHA 版本。':'MCP 未就绪，请检查环境并重启 Web。']
      if(!facts.ready||!facts.weights_found||!facts.dx_enabled)lines.push(tips)
      return {kind:facts.ready&&ready()?'success':'error',text:lines.join('\n')}
    }catch{
      return {kind:'error',text:'无法运行 Python 环境检查。请先在 DSHA 的 Ubuntu 内安装 python3、python3-venv、ffmpeg、fonts-noto-cjk。\n'+tips}
    }
  }
  commands.apply(ctx,{mobile:{doctor,ready,help,audio}})
  try {
    const bridge=await hostBridge()
    await bridge.apply(ctx,bridge.Config(config()))
  }catch{
    bridgeError=true
    ctx.logger.warn('NoteScope 未连接到本机工具。请运行 /ns doctor。')
  }
}

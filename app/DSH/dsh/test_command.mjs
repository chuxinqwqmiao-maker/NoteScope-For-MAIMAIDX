import assert from 'node:assert/strict'
import {rmSync,writeFileSync} from 'node:fs'
import {apply} from './command.mjs'
import {mkdtempSync,readFileSync,readdirSync,rmdirSync,unlinkSync,existsSync} from 'node:fs'
import {tmpdir} from 'node:os'
import {join} from 'node:path'
let cmd
apply({commands:{register(definition){cmd=definition}}})
assert.equal(cmd.name,'ns')
assert.equal(cmd.input.attachments,true)
const messages=[]
const agent={followup:m=>messages.push(m)}
const invoke=(rawInput,attachments=[])=>cmd.handler({agent,rawInput,attachments})
assert.equal(invoke(' ').kind,'error')
assert.equal(invoke(' practice ').kind,'error')
assert.equal(messages.length,0)
assert.equal(invoke('help').kind,'success')
assert.equal(messages.length,0)
assert.equal(invoke('status').kind,'error')
assert.equal(invoke('stop').kind,'success')
assert.equal(invoke('stop now').kind,'error')
assert.equal(invoke('usage not-a-uuid').kind,'error')

const attachment={type:'file',attachment:{name:'demo.mp4'}}
assert.equal(invoke('status',[attachment]).kind,'error')
assert.equal(invoke('stop',[attachment]).kind,'error')
const lastPrompt=()=>messages.at(-1).content.at(-1).text
for(const text of ['practice','PRACTICE demo.mp4','analyzeByAI --music','ANALYZEBYAI','analyzeByAI budget:5000']){
  const count=messages.length
  const result=invoke(text,[attachment])
  assert.equal(result.kind,'error')
  assert.match(result.text,/\/ns test/)
  assert.equal(messages.length,count)
}
for(const s of [cmd.input.hint,cmd.description,invoke('help').text]){
  assert.doesNotMatch(s,/analyzebyai|practice|训练采集|并行复盘/i)
}
for(const [text,attachments] of [
  ['', [attachment]],['test',[attachment]],['TEST',[attachment]],['D:/test.mp4',[]],
  ['"D:/dir with space/analyzeByAI.mp4"',[]],['practice-round.mp4',[]],
  ['帮我分析手元',[attachment]],['只显示 FAST/LATE',[attachment]],['用 NoteScope 复盘这一把',[attachment]],
  ['test "D:/增加音源 --music 练习.mp4"',[]],['--solo',[attachment]]]){
  const start=messages.length
  assert.equal(invoke(text,attachments).kind,'success',text)
  assert.equal(messages.length,start+1)
  assert.deepEqual(messages.at(-1).content.slice(0,-1),attachments)
  assert.match(lastPrompt(),/\/ns test.*第一步只调用一次 notescope_ready.*notescope_chart.*notescope_test/)
  assert.match(lastPrompt(),/mode=test/)
  assert.doesNotMatch(lastPrompt(),/notescope_(?:analyze_by_ai|practice|vision|scan|verify|reconcile)|review_scope|delegate=true/)
}
assert.equal(invoke('分析手元').kind,'error')
assert.equal(invoke('test',[{type:'file',attachment:{name:'demo.png'}}]).kind,'error')
for(const args of ['test --fast-late','--fast-late','--full-review','test --full-review','--music --original','--music 仅原声'])
  assert.equal(invoke(args,[attachment]).kind,'error')
for(const args of ['--original','仅原声','test --原声','test 不要加音源']){
  assert.equal(invoke(args,[attachment]).kind,'success')
  assert.match(lastPrompt(),/只保留原声/)
  assert.doesNotMatch(lastPrompt(),/notescope_music_search|require_music=true/)
}
for(const args of ['test --music','请加上音源','--music']){
  assert.equal(invoke(args,[attachment]).kind,'success')
  assert.match(lastPrompt(),/notescope_music_verify.*require_music=true/)
  assert.match(lastPrompt(),/reference_id.*audio_args/)
}
assert.equal(invoke('resume --full-review',[attachment]).kind,'success')
assert.match(lastPrompt(),/notescope_resume.*review_scope=full/)
assert.equal(invoke('resume',[attachment]).kind,'success')
assert.match(lastPrompt(),/notescope_resume.*review_scope=focused/)
assert.equal(invoke('test',[attachment]).kind,'success')
assert.doesNotMatch(lastPrompt(),/review_scope|notescope_reconcile|notescope_verify|model_read/)
assert.match(invoke('help').text,/--mirror=.*--video-mirror=/)
for(const [label,direction] of [['不反','none'],['左右反','left-right'],['上下反','up-down'],['全反','both']]){
  for(const option of [label,'--mirror='+direction]){
    assert.equal(invoke('test '+option+' --original --video-mirror='+direction+' budget:3000',[attachment]).kind,'success')
    assert.ok(lastPrompt().includes('notescope_chart 时指定 mirror='+direction+'、video_mirror='+direction+'。'))
    assert.match(lastPrompt(),/token_budget=3000.*只保留原声/)
  }
}
assert.equal(invoke('test "D:/全反 --mirror=both 01.mp4"').kind,'success')
assert.doesNotMatch(lastPrompt(),/notescope_chart 时指定/)
assert.match(lastPrompt(),/全反 --mirror=both 01\.mp4/)
assert.equal(invoke('test D:/demo 左右反 sample.mp4 --video-mirror=up-down').kind,'success')
assert.match(lastPrompt(),/notescope_chart 时指定 video_mirror=up-down。.*demo 左右反 sample\.mp4/)
for(const invalid of ['--mirror=both 上下反','--mirror','--mirror=vertical','--video-mirror=none 原片全反']){
  assert.equal(invoke('test '+invalid,[attachment]).kind,'error',invalid)
}
assert.equal(invoke('test 左右反').kind,'error')
assert.match(invoke('help').text,/--output-dir=/)
const inWorkspace=(rawInput,cwd='C:/本次会话')=>cmd.handler({agent:{...agent,session:{cwd}},rawInput,attachments:[attachment]})
assert.equal(inWorkspace('test').kind,'success')
assert.match(lastPrompt(),/初次 notescope_ready 的默认工作区参数为 output_dir="C:\/本次会话"/)
assert.match(lastPrompt(),/沿用 render_args 里的 output_dir.*预览返回新 output_dir.*正式导出用最新值.*output_fallback=true.*output_notice.*实际保存目录/)
assert.doesNotMatch(lastPrompt(),/本机新目录 output_dir|两次参数一致/)
assert.equal(inWorkspace('test --output-dir="D:\\复盘 --original\\本局" 全反 budget:4500').kind,'success')
assert.ok(lastPrompt().includes('output_dir='+JSON.stringify('D:\\复盘 --original\\本局')))
assert.match(lastPrompt(),/token_budget=4500.*notescope_chart 时指定 mirror=both。.*notescope_music_search/)
assert.doesNotMatch(lastPrompt(),/本次会话|只保留原声/)
assert.equal(inWorkspace('test "D:/demo --output-dir=E:/sample.mp4"',null).kind,'success')
assert.match(lastPrompt(),/工作区未知就省略/)
assert.doesNotMatch(lastPrompt(),/参数为 output_dir=/)
assert.equal(inWorkspace('test --output-dir=relative').kind,'error')
for(const path of ['..\\relative','C:folder','//host/share','\\\\host\\share','/\\host/share']){
  for(const option of ['--output-dir=','保存到 ']){
    const before=messages.length
    assert.equal(inWorkspace('test '+option+'"'+path+'"').kind,'error')
    assert.equal(messages.length,before)
  }
}
for(const example of ['"示例 --output-dir=D:/other"','“示例 --output-dir=D:/other 路径”','「保存到 D:/other」']){
  assert.equal(inWorkspace('test '+example).kind,'success')
  assert.match(lastPrompt(),/默认工作区参数为 output_dir="C:\/本次会话"/)
  assert.doesNotMatch(lastPrompt(),/用户指定目录参数/)
}
assert.equal(inWorkspace('test --output-dir=A:/one --output-dir=B:/two').kind,'error')
assert.equal(inWorkspace('resume').kind,'success')
assert.doesNotMatch(lastPrompt(),/本次会话/)
assert.equal(inWorkspace('--output-dir=/tmp/primary').kind,'success')
assert.match(lastPrompt(),/用户指定目录参数为 output_dir="\/tmp\/primary"/)
console.log('PASS public commands, music, attachments, filenames, local-only analysis and explicit resume')

// Exercise the public Cordis events without invoking a model, video pipeline or live DSH profile.
const tmp=mkdtempSync(join(tmpdir(),'ns-usage-'))
const priorRoot=process.env.NOTESCOPE_TASK_HOME
const priorHome=process.env.HOME
const priorProfile=process.env.USERPROFILE
const priorDsh=process.env.DSH_HOME
delete process.env.NOTESCOPE_TASK_HOME
process.env.HOME=tmp
process.env.USERPROFILE=tmp
process.env.DSH_HOME=join(tmp,'dsh')
const directory=join(tmp,'.notescope','usage')
try {
  const hooks=new Map(),session={},foreign={}
  const host={session,followup:m=>messages.push(m)}
  const emit=(type,data,time,source=session)=>hooks.get('session/event')(source,{type,data,time})
  const run=(rawInput,agent=host)=>cmd.handler({agent,rawInput})
  const read=id=>JSON.parse(readFileSync(join(directory,id+'.json'),'utf8'))
  apply({commands:{register(d){cmd=d}},on(name,cb){assert.ok(!hooks.has(name));hooks.set(name,cb)}})
  assert.equal(run('usage').kind,'error')
  assert.equal(run('usage ../../other').kind,'error')
  const first=run('resume "D:/private.mp4"')
  const id=messages.at(-1).id
  assert.ok(first.text.includes(id))
  assert.ok(lastPrompt().includes('首次 notescope_vision 传 usage_id='+id))
  const usage={inputTokens:100,cacheReadTokens:80,cacheWriteTokens:12,outputTokens:20,reasoningTokens:8}
  emit('turn/start',{turn:0},120)
  emit('user/message',{id:'other'},130)
  emit('assistant/message',{turn:0,usage},140)
  emit('turn/end',{turn:0,reason:{kind:'completed'}},150)
  assert.equal(run('usage').kind,'error')
  emit('turn/start',{turn:1},1000)
  emit('user/message',{id,content:'private message'},1110)
  assert.equal(read(id).status,'running')
  assert.equal(read(id).input_tokens,null)
  emit('assistant/message',{turn:1,usage},1200,foreign)
  emit('assistant/message',{turn:2,usage},1300)
  emit('assistant/message',{turn:1,usage},1500)
  assert.equal(read(id).input_tokens,192)
  assert.equal(read(id).elapsed_seconds,.5)
  assert.equal(read(id).output_tokens,20)
  assert.equal(run('usage').kind,'success')
  const second=run('test D:/other.mp4')
  const id2=messages.at(-1).id
  assert.ok(second.text.includes(id2))
  assert.ok(lastPrompt().includes('notescope_ready 和 notescope_test 均传 usage_id='+id2))
  emit('assistant/message',{turn:1,usage:{inputTokens:3,outputTokens:5}},2200)
  emit('turn/end',{turn:1,reason:{kind:'completed'}},3500)
  assert.deepEqual(read(id),{task_id:id,token_budget:null,mode:'resume',full_review:false,delegate:false,status:'completed',input_tokens:195,cached_input_tokens:80,
    cache_write_input_tokens:12,output_tokens:25,total_tokens:220,calls:2,reported_calls:2,
    started_at_ms:1000,finished_at_ms:3500,elapsed_seconds:2.5,
    stages:{reply:{calls:2,partial:false,input_tokens:195,cached_input_tokens:80,cache_write_input_tokens:12,output_tokens:25,total_tokens:220}}})
  emit('turn/start',{turn:2},4000)
  emit('user/message',{id:id2},4020)
  emit('assistant/message',{turn:2},4100)
  emit('assistant/message',{turn:2,usage},4200)
  emit('turn/end',{turn:2,reason:{kind:'completed'}},4300)
  assert.equal(read(id2).status,'partial')
  assert.equal(read(id2).total_tokens,212)
  assert.match(run('usage '+id).text,/平均 token\/s.*输入 78\.00.*输出 10\.00.*合计 88\.00/)
  assert.equal(read(id2).reported_calls,1)
  assert.equal(read(id2).calls,2)
  const length=messages.length
  assert.match(run('usage').text,/部分统计/)
  assert.match(run('usage '+id).text,/已完成.*\n输入 195.*输出 25.*220 token.*2.50 秒/)
  assert.equal(run('usage',{session:foreign}).kind,'error')
  assert.equal(run('usage '+id,{session:foreign}).kind,'success')
  assert.equal(length,messages.length)
  run('D:/demo.mp4')
  const id3=messages.at(-1).id
  emit('turn/start',{turn:3},5000)
  emit('user/message',{id:id3},5010)
  emit('assistant/message',{turn:3,usage:{inputTokens:-1,outputTokens:0}},5100)
  emit('turn/end',{turn:3,reason:{kind:'aborted'}},5300)
  assert.equal(read(id3).status,'unavailable')
  assert.equal(read(id3).total_tokens,null)
  assert.match(run('usage '+id3).text,/平均 token\/s.*输入 未知.*输出 未知.*合计 未知/)
  assert.match(run('usage').text,/未知/)
  run('D:/demo.mp4')
  const message=messages.at(-1)
  hooks.get('agent/inbox/discarded')({agent:host,message})
  emit('turn/start',{turn:4},5500)
  emit('user/message',message,5510)
  emit('assistant/message',{turn:4,usage},5550)
  emit('turn/end',{turn:4,reason:{kind:'completed'}},5600)
  assert.equal(run('usage').kind,'error')
  assert.deepEqual(readdirSync(directory).sort(),[id,id2,id3].map(key=>key+'.json').sort())
  let active=true,cancelCount=0,keepInboxValue=false
  const controlHost={session:{},get status(){return active?'running':'idle'},followup:m=>messages.push(m),
    cancel(cause,options){assert.deepEqual(cause,{kind:'user'});cancelCount++;keepInboxValue=options.keepInbox
      emit('turn/end',{turn:3,reason:{kind:'aborted'}},6900,this.session)
      active=false}}
  apply({commands:{register(d){cmd=d}},on(name,cb){hooks.set(name,cb)}})
  assert.equal(run('status',controlHost).kind,'error')
  assert.equal(run('stop',controlHost).kind,'success')
  assert.equal(cancelCount,0)
  const started=run('D:/still-running.mp4',controlHost)
  const id4=messages.at(-1).id
  emit('turn/start',{turn:3},6000,controlHost.session)
  emit('user/message',{id:id4},6010,controlHost.session)
  emit('assistant/message',{turn:3,usage},6500,controlHost.session)
  assert.match(run('status',controlHost).text,/当前会话仍在执行/)
  assert.match(run('status',controlHost).text,/输入 192.*输出 20.*212 token/)
  const before=messages.length
  assert.equal(run('stop',{session:foreign,status:'running'}).kind,'success')
  assert.equal(cancelCount,0)
  const stopped=run('stop',controlHost)
  assert.equal(messages.length,before)
  assert.equal(JSON.parse(readFileSync(join(tmp,'.notescope','tasks','dsh',id4,'pause.json'),'utf8')).task_id,id4)
  assert.equal(cancelCount,1)
  assert.equal(keepInboxValue,true)
  assert.match(stopped.text,/发送取消信号/)
  assert.equal(read(id4).status,'cancelled')
  assert.match(run('status',controlHost).text,/当前会话已结束/)
  assert.equal(run('stop',controlHost).kind,'success')
  assert.equal(cancelCount,1)
  assert.equal(run('stop other',controlHost).kind,'error')
  assert.equal(run('help',controlHost).kind,'success')
  assert.equal(messages.at(-1).id,id4)
  assert.equal(messages.length,before)
  hooks.get('agent/disposed')({agent:host})
  assert.equal(run('usage').kind,'error')
  assert.ok(hooks.has('agent/pre-step')&&hooks.has('tools/pre-execute'))
  // Actual desktop shape: assistant tool-call inside message.content.
  const loose={},rid='1'.repeat(32),task='b34fd097-b1cf-4996-a2fc-911bc5f93e7e'
  emit('assistant/message',{turn:8,usage,message:{content:[{type:'text',text:'not a task'}]}},7000,loose)
  assert.equal(run('usage',{session:loose}).kind,'error')
  emit('assistant/message',{turn:8,usage,message:{content:[{type:'tool-call',name:'mcp__notescope__notescope_reconcile',id:'review-call',arguments:JSON.stringify({review_id:rid})}]}},7100,loose)
  const ref=JSON.parse(readFileSync(join(directory,'refs','review_id-'+rid+'.json'),'utf8'))
  assert.equal(read(ref.usage_id).total_tokens,212)
  emit('tool/result',{turn:8,message:{toolCallId:'review-call',content:[{type:'text',text:JSON.stringify({task_id:task})}]}},7200,loose)
  assert.equal(read(ref.usage_id).task_id,task)
  emit('assistant/message',{turn:8,usage:{inputTokens:10,cacheReadTokens:999900,outputTokens:20}},7500,loose)
  assert.equal(existsSync(join(tmp,'.notescope','tasks','dsh',task,'pause.json')),false)
  assert.equal(read(ref.usage_id).token_budget,null)
  emit('turn/end',{turn:8,reason:{kind:'completed'}},7800,loose)
  assert.equal(read(ref.usage_id).status,'partial')
  assert.equal(read(ref.usage_id).total_tokens,1000142)
  assert.ok(!JSON.stringify(read(ref.usage_id)).includes('review-call'))
  // Match desktop's real "@absolute-path /ns test" turn, including pre-step
  // before the first user/message and hosts without a subagent or tool registry.
  const guardian=hooks.get('agent/pre-step')
  const onTool=hooks.get('tools/pre-execute')
  let halts=0
  let mask
  const desktop={session:{},ctx:{tools:{restrict(filter){
    assert.equal(mask,undefined)
    mask=filter
    return ()=>{mask=undefined}
  }}},status:'running',cancel(cause,{keepInbox}){
    assert.equal(cause.kind,'user');assert.equal(keepInbox,true);halts++
  }}
  const user=text=>({id:'c8b13cb8-d801-482e-8d28-9ce93c9f47dc',role:'user',source:{kind:'user'},content:[{type:'text',text}]})
  const enter=(a,turn,step,msgs=[])=>guardian({agent:a,turn,step},async()=>({kind:'enter',messages:msgs}))
  const local=(type,body,ts=8100)=>emit(type,body,ts,desktop.session)
  const tool=(name,a=desktop,args={})=>onTool({agent:a,name,arguments:args},async()=>({kind:'allow'}))
  const assistant=(turn,step,n,body=[])=>local('assistant/message',{turn,step,usage:{inputTokens:1,cacheReadTokens:n-2,outputTokens:1},message:{content:body}},8150+step)
  const ready={type:'tool-call',name:'mcp__notescope__notescope_ready',arguments:JSON.stringify({video:'D:/records/song.mp4'}),id:'ready'}
  // Both desktop entry points, including runtime reminders.
  {
    const files=Object.freeze(['demo.mp4','maidata.txt','track.mp3'].map(name=>
      Object.freeze({type:'file',attachment:Object.freeze({name,path:'D:/demo/'+name})})))
    const context=Object.freeze({role:'user',source:{kind:'runtime-context'},content:[{type:'text',text:'/ns test --original'}]})
    const claim=hooks.get('agent/inbox/claimed')
    const discard=hooks.get('agent/inbox/discarded')
    const scoped=()=>{
      const calls={install:0,lift:0}
      const a={session:{},ctx:{tools:{restrict({deny}){
        calls.install++
        assert(deny.includes('read')&&deny.includes('pwsh'))
        return ()=>calls.lift++
      }}}}
      return {a,calls}
    }
    const request=()=>({...user('/ns test'),content:[...files,...user('/ns test').content]})
    for(const route of ['plain','command','no-registry']){
      const {a,calls}=scoped()
      if(route==='no-registry')delete a.ctx
      let msg=request()
      if(route==='command'){
        a.followup=value=>{msg=value}
        assert.equal(cmd.handler({agent:a,rawInput:'test',attachments:files}).kind,'success')
      }
      const event=(key,data)=>emit(key,data,8080,a.session)
      event('turn/start',{turn:1})
      claim({agent:a,message:msg,turn:1})
      const installs=route==='no-registry'?0:1
      assert.equal(calls.install,installs)
      const decision=await enter(a,1,1,[msg,context])
      assert.equal(decision.messages[1],context)
      const admitted=decision.messages[0]
      for(const [i,file] of files.entries())assert.equal(admitted.content[i],file)
      assert.equal(admitted.content.length,route==='command'?4:5)
      if(route!=='command')assert.deepEqual(msg,request())
      const text=admitted.content.at(-1).text
      assert.match(text,/notescope_ready.*read .*pwsh.*maidata\.txt.*notescope_chart.*chart=.*level=.*inote_5/)
      assert.match(text,/track\.mp3.*notescope_chart.*reference.*notescope_test.*reference、require_music=true.*勿同时传 reference_id/)
      event('user/message',admitted)
      event('user/message',context)
      event('assistant/message',{turn:1,step:1,usage,message:{content:[ready]}})
      assert.equal(calls.install,installs)
      for(const name of ['read','pwsh']){
        const blocked=await onTool({agent:a,name,arguments:{}},()=>assert.fail('must not dispatch '+name))
        assert.equal(blocked.kind,'deny')
        assert.match(blocked.reason,/notescope_chart/)
        assert.equal((await tool(name,{session:{}})).kind,'allow')
      }
      for(const key of ['notescope_chart','notescope_music_search','notescope_music_verify','notescope_test'])
        assert.equal((await tool('mcp__notescope__'+key,a)).kind,'allow')
      event('turn/end',{turn:1,reason:{kind:'completed'}})
      assert.deepEqual(calls,{install:installs,lift:installs})
      assert.equal((await tool('read',a)).kind,'allow')
    }
    for(const exit of ['reject','error','discard','end','dispose','supersede']){
      const {a,calls}=scoped()
      const msg=request(), item={agent:a,message:msg,turn:2}
      claim(item)
      if(exit==='reject')await guardian({agent:a,step:1,turn:2},async()=>({kind:'reject'}))
      if(exit==='error')await assert.rejects(guardian({agent:a,step:1,turn:2},async()=>{throw Error('test')}))
      if(exit==='discard')discard(item)
      if(exit==='end')emit('turn/end',{turn:2,reason:{kind:'aborted'}},9000,a.session)
      if(exit==='dispose')hooks.get('agent/disposed')({agent:a})
      if(exit==='supersede')claim({...item,message:user('这是什么报错？')})
      assert.deepEqual(calls,{install:1,lift:1},exit)
    }
    for(const msg of [user('解释“/ns test”'),{...request(),source:{kind:'runtime-context'}},
        {...request(),source:{kind:'system'}},{...request(),content:[...files,{type:'text',text:'不要分析手元'}]}]){
      const {a,calls}=scoped()
      claim({agent:a,message:msg,turn:1})
      assert.equal((await enter(a,1,1,[msg,context])).messages[0],msg)
      assert.deepEqual(calls,{install:0,lift:0})
    }
    const raw=request()
    const other={...context,source:{kind:'system'}}
    assert.equal((await enter({session:{}},1,1,[raw,other])).messages[0],raw)
    const original={...user('/ns test --original'),content:[...files,...user('/ns test --original').content]}
    const muted=(await enter({session:{}},1,1,[original,context])).messages[0].content.at(-1).text
    assert.match(muted,/只保留原声/)
    assert.doesNotMatch(muted,/require_music=true|notescope_music_search|track\.mp3/)
    const refs=user('@"D:/demo 1/play.mp4" @"D:/--original --mirror=both/maidata.txt" @D:/track.mp3 /ns test')
    const guided=(await enter({session:{}},1,1,[refs,context])).messages[0]
    assert.equal(guided.content[0],refs.content[0])
    assert.match(guided.content.at(-1).text,/track\.mp3.*reference、require_music=true/)
    assert.doesNotMatch(guided.content.at(-1).text,/只保留原声|指定 mirror=both/)
    const missing={...raw,content:raw.content.slice(1)}
    assert.equal((await enter({session:{}},1,1,[missing,context])).kind,'reject')
    assert.equal(cmd.handler({agent:{session:{}},rawInput:'test',attachments:files.slice(1)}).kind,'error')
  }
  // Paths from Finder, Files and a terminal, including a space in the basename.
  for(const file of ['/Volumes/Sample/Movies/手元 01.mp4','/tmp/notescope/Videos/test 02.mkv']){
    for(const text of ['@"'+file+'" /ns test','/ns test "'+file+'"']){
      const accepted=await enter({session:{}},5,1,[user(text)])
      const guidance=accepted.messages[0].content.at(-1).text
      assert.ok(guidance.includes('notescope_ready'))
      assert.doesNotMatch(guidance,/token_budget=\d+/)
      assert.ok(accepted.messages[0].content.some(block=>block.text?.includes(file)))
    }
  }
  // Content order, user-only intent, local paths, no false positives for quoted examples.
  for(const text of ['分析手元','用 NoteScope 复盘','手元复盘','我没有开判定线，帮我分析这段手元','帮我分析一下我今天没判定线的手元','帮我看看上次的手元','帮我分析手元，别自己导出','分析一下这段手元','用notescope分析','用 NoteScope 分析这段视频','帮我复盘这段视频','能帮我分析手元吗？','可以帮我看看这把掉在哪吗？',
    '这把哪里掉分','看看这把掉在哪','请帮我复盘一下','帮我看看这局','复盘','分析这段舞萌 DX 手元',
    '分析一下手元，只显示 FAST/LATE','Use NoteScope to review this handcam','/ns','$ns','/ns test','/ns 分析这段手元']){
    for(const first of [true,false]){
      const m=user(text)
      if(first)m.content.unshift(attachment);else m.content.push(attachment)
      const accepted=await enter({session:{}},60,1,[m])
      assert.equal(accepted.kind,'enter',text)
      const out=accepted.messages[0].content
      assert.equal(out.length,3,text)
      assert.deepEqual(out.slice(0,-1),m.content)
      assert.match(out.at(-1).text,/\/ns test.*第一步只调用一次 notescope_ready.*mode=test/)
      assert.doesNotMatch(out.at(-1).text,/notescope_(?:practice|analyze_by_ai|scan|vision)|token_budget=\d/)
    }
  }
  for(const text of ['@D:/records/song.mp4 /ns','/ns "D:/records/song 2.mp4"',
    '分析手元 @D:/records/song.mp4','@D:/records/song.mp4\n复盘手元','用 NoteScope 分析 "/Volumes/舞萌 练习.mov"',
    'D:\\records\\demo.mp4 分析一下手元','@/tmp/notescope/test.mp4 复盘这把']){
    const out=await enter({session:{}},60,1,[user(text)])
    assert.equal(out.kind,'enter',text)
    assert.match(out.messages[0].content.at(-1).text,/notescope_ready.*mode=test/,text)
  }
  for(const text of ['@D:/records/song.mp4 /ns practice','/ns analyzeByAI','分析手元','/ns','用NoteScope分析']){
    assert.equal((await enter({session:{}},61,1,[user(text)])).kind,'reject',text)
  }
  for(const text of ['我今天自己拿歌测试了一下分析手元结果GPT给我用他自己的方式导出了咋办','分析手元出错','上次分析手元卡在哪','别帮我分析手元','怎么用 NoteScope 分析手元？','如何复盘手元','“分析手元”是什么意思',
    '取消分析','我在做手元征集海报','请写一句“帮我复盘手元”','复盘手元失败了','我的视频','分析今天的程序日志','分析 NoteScope 日志','看看 NoteScope 的代码',
    '先不要分析手元','不分析手元','可以用 NoteScope 分析手元吗？','/ns status','/ns stop','/ns help','/ns resume','/ns usage','/ns test 为什么慢？','https://example.com/movie.mp4']){
    const msg=user(text);msg.content.push(attachment)
    assert.deepEqual((await enter({session:{}},61,1,[msg])).messages,[msg],text)
  }
  for(const text of ['复盘','分析','看下这局','帮我看看这把']){
    const m=user(text)
    assert.deepEqual((await enter({session:{}},62,1,[m])).messages,[m],text)
  }
  for(const text of ['分析手元，别加音乐','用NoteScope分析，不要加音源','复盘一下，只保留原声']){
    const m=user(text);m.content.push(attachment)
    const out=await enter({session:{}},62,1,[m])
    const prompt=out.messages[0].content.at(-1).text
    assert.match(prompt,/notescope_ready.*只保留原声.*mode=test/,text)
    assert.doesNotMatch(prompt,/notescope_music_search|require_music=true/,text)
  }
  const offline=user('用 NoteScope 复盘，只用本地判定');offline.content.push(attachment)
  assert.match((await enter({session:{}},61,1,[offline])).messages[0].content.at(-1).text,/ai_review=false/)
  for(const text of ['分析手元，谱面上下反，原片左右反','/ns test --mirror=up-down --video-mirror=left-right','@D:/song.mp4 /ns test 上下反 原片左右反']){
    const m=user(text)
    if(!text.startsWith('@'))m.content.unshift(attachment)
    const out=await enter({session:{}},61,1,[m])
    assert.match(out.messages[0].content.at(-1).text,/notescope_chart 时指定 mirror=up-down、video_mirror=left-right。/,text)
  }
  const conflicting=user('分析手元，全反，谱面上下反');conflicting.content.push(attachment)
  assert.equal((await enter({session:{}},61,1,[conflicting])).kind,'reject')
  const noOptions=user('分析手元 "D:/demo --video-mirror=both case.mp4"')
  const defaultPrompt=(await enter({session:{}},61,1,[noOptions])).messages[0].content.at(-1).text
  assert.match(defaultPrompt,/默认不翻/)
  assert.doesNotMatch(defaultPrompt,/notescope_chart 时指定/)
  for(const text of ['分析手元，保存到 "/tmp/复盘 01"','@D:/song.mp4 /ns test --output-dir="/tmp/复盘 01"']){
    const m=user(text)
    if(!text.startsWith('@'))m.content.unshift(attachment)
    const out=await enter({session:{cwd:'/tmp/default'}},61,1,[m])
    const prompt=out.messages[0].content.at(-1).text
    assert.match(prompt,/初次 notescope_ready 的用户指定目录参数为 output_dir="\/tmp\/复盘 01"/)
    assert.doesNotMatch(prompt,/\/tmp\/default/)
  }
  const workspaceRequest=user('分析手元')
  workspaceRequest.content.push({type:'file',attachment:{name:'--output-dir=E:/bad.mp4'}})
  const workspaceResult=await enter({session:{workspace:{path:'/tmp/work'}}},61,1,[workspaceRequest])
  assert.match(workspaceResult.messages[0].content.at(-1).text,/默认工作区参数为 output_dir="\/tmp\/work"/)
  for(const text of ['分析手元，保存到 ../错误目录','/ns test --output-dir="\\\\host\\share"']){
    const m=user(text)
    m.content.push(attachment)
    assert.equal((await enter({session:{cwd:'D:/default'}},61,1,[m])).kind,'reject')
  }
  const targeted=user('分析手元 budget:5000');targeted.content.push(attachment)
  const admittedOnce=await enter({session:{}},61,1,[user('先前消息'),targeted])
  assert.match(admittedOnce.messages[1].content.at(-1).text,/token_budget=5000/)
  assert.equal(admittedOnce.messages[0].content.length,1)
  const nonUser={...targeted,source:{kind:'tool'}}
  assert.deepEqual((await enter({session:{}},61,1,[nonUser])).messages,[nonUser])
  const imgOnly=user('分析手元');imgOnly.content.push({type:'file',attachment:{name:'请分析手元.png'}})
  assert.equal((await enter({session:{}},61,1,[imgOnly])).kind,'reject')
  const unrelated=user('这次 /ns test 为什么慢？')
  assert.deepEqual((await enter({session:{}},5,1,[unrelated])).messages,[unrelated])
  local('turn/start',{turn:5},8000)
  for(const invalid of ['budget:','budget:999','budget:100000001','budget:1.5','budget:1000 budget:2000','budget:2000 --music','--budget 2000']){
    const r=await enter({session:{}},5,1,[user('@D:/records/song.mp4 /ns test '+invalid)])
    assert.equal(r.kind,'reject')
    assert.match(r.text,/budget:数字/)
    assert.equal(run('test demo.mp4 '+invalid).kind,'error')
  }
  const actual=user('@D:\\records\\song.mp4 /ns test budget:1000')
  const admitted=await enter(desktop,5,1,[actual])
  assert.match(admitted.messages[0].content.at(-1).text,/notescope_music_verify.*require_music=true/)
  const muted=await enter({session:{}},5,1,[user('/ns test --original "D:/test 1.mp4"')])
  assert.match(muted.messages[0].content.at(-1).text,/只保留原声/)
  assert.doesNotMatch(muted.messages[0].content.at(-1).text,/require_music=true/)
  assert.equal(actual.content.length,1)
  assert.equal(admitted.messages.length,1)
  assert.match(admitted.messages[0].content.at(-1).text,/token_budget=1000/)
  local('user/message',admitted.messages[0])
  assistant(5,1,680,[ready])
  assert.equal(read(actual.id).total_tokens,680)
  assert.ok(mask.deny.includes('read_image')&&mask.deny.includes('pwsh'))
  assert.ok(!mask.deny.includes('mcp__notescope__notescope_chart'))
  for(const k of ['cordis_inspect','list_mcp_resources','list_mcp_resource_templates','glob'])assert.ok(mask.deny.includes(k))
  assert.ok(!mask.deny.includes('present'))
  assert.match(admitted.messages[0].content.at(-1).text,/present_args.*直接答复/)
  assert.match((await tool('read_image')).reason,/replay=overview/)
  assert.match(admitted.messages[0].content.at(-1).text,/省略 chart.*缓存/)
  assert.match(admitted.messages[0].content.at(-1).text,/ring_review.*hand_ring.*ring_verified/)
  assert.equal(read(actual.id).mode,'test')
  assert.equal(read(actual.id).stage,'prepare')
  assert.equal((await tool(ready.name)).kind,'allow')
  for(const name of ['glob','pwsh','write','read_image','read','grep','notescope_vision','mcp__notescope__notescope_scan'])
    assert.equal((await tool(name)).kind,'deny')
  assert.equal((await tool('glob',{session:{}})).kind,'allow')
  assert.equal((await tool('notescope_chart')).kind,'allow')
  assert.equal((await tool('mcp__notescope__notescope_test')).kind,'allow')
  assert.equal((await tool('mcp__notescope__notescope_test')).kind,'deny')
  assert.equal((await enter(desktop,5,2)).kind,'enter')
  assistant(5,2,350)
  assert.equal(halts,1)
  assert.equal((await enter(desktop,5,3)).kind,'reject')
  assert.equal((await tool('pwsh')).kind,'cancel')
  local('turn/end',{turn:5,reason:{kind:'aborted'}},8500)
  assert.equal(mask,undefined)
  assert.equal(read(actual.id).stop_reason,'budget')
  assert.equal(read(actual.id).status,'cancelled')
  assert.equal(read(actual.id).total_tokens,1030)
  assert.equal(read(actual.id).stages.ready.total_tokens,680)
  assert.equal(read(actual.id).stages.reply.total_tokens,350)
  assert.match(run('usage',desktop).text,/模型自检与取景.*680/)
  assert.ok(!JSON.stringify(read(actual.id)).includes('song.mp4'))
  assert.match(run('usage',desktop).text,/预算/)
  assert.equal((await tool('pwsh')).kind,'allow')
  // An unrecognized plain-language request can still enter the MCP fallback.
  local('turn/start',{turn:6},8600)
  await enter(desktop,6,1,[unrelated])
  assistant(6,1,600000,[ready])
  assistant(6,2,410000)
  assert.equal(halts,1)
  assert.equal((await enter(desktop,6,3)).kind,'enter')
  local('turn/end',{turn:6,reason:{kind:'aborted'}},8700)
  assert.match(run('usage',desktop).text,/1,010,000/)
  // A direct call without any user suffix must stay uncapped even without a pre-execute event.
  const missed={session:{}}
  emit('assistant/message',{turn:7,message:{content:[ready]},usage:{inputTokens:1000000,outputTokens:1}},9000,missed.session)
  assert.equal((await enter(missed,7,2)).kind,'enter')
  emit('turn/end',{turn:7,reason:{kind:'blocked'}},9100,missed.session)
  assert.equal((await enter(missed,8,1)).kind,'enter')
  // No suffix -> no preparation cut-off, even without host token data.
  local('turn/start',{turn:8},9200)
  const uncapped={...user('@D:/records/song.mp4 /ns test'),id:'4177faff-4a9a-4efa-9324-96c63b7fe7ec'}
  local('user/message',(await enter(desktop,8,1,[uncapped])).messages[0])
  for(let k=1;k<=15;k++) {
    const name=k===1?ready.name:'mcp__notescope__notescope_chart'
    const call={...ready,name,id:'prepare-'+k}
    const test_id='5'.repeat(32)
    if(k===2)call.arguments={...JSON.parse(ready.arguments),scene:'handcam',test_id,hand_ring:[.57,.25,.43,.5]}
    local('assistant/message',{turn:8,step:k,message:{content:[call]}},9210+k)
    if(k<=2){
      const state=k===1?'ring_review':'ring_verified'
      local('tool/result',{turn:8,message:{toolCallId:call.id,content:[{type:'text',text:JSON.stringify({state,test_id})}]}},9210+k)
      assert.equal(read(uncapped.id).stage,'prepare')
      if(k===2)assert.equal(read(uncapped.id).stages.inspect.calls,1)
    }
    for(const toolName of [name,'web_search','search_web','web_fetch','notescope_music_search','notescope_music_verify'])
      assert.equal((await tool(toolName)).kind,'allow')
    assert.equal((await enter(desktop,8,k+1)).kind,'enter')
  }
  assert.equal(halts,1)
  assert.equal((await tool('notescope_test')).kind,'allow')
  assert.equal((await tool('notescope_test')).kind,'deny')
  local('turn/end',{turn:8,reason:{kind:'completed'}},9300)
  assert.equal(mask,undefined)
  assert.equal(read(uncapped.id).calls,15)
  assert.equal(read(uncapped.id).token_budget,null)
  assert.equal(read(uncapped.id).stop_reason,undefined)
  assert.equal(read(uncapped.id).status,'unavailable') // No host token counters.
  // A mistyped ticket is denied before dispatch. Never forward an ID
  // from a different video, turn, session or an unrelated tool response.
  {
    const video='D:/records/song.mp4', correct='a'.repeat(32), wrong='a'.repeat(31)+'b'
    const chart='mcp__notescope__notescope_chart'
    const start=async (agent,turn)=>{
      const event=(type,data)=>emit(type,{turn,...data},9550,agent.session)
      const id='fee1285a-266c-47b9-9e98-'+String(turn).padStart(12,'0')
      event('turn/start',{})
      const msg={...user('/ns test "'+video+'"'),id}
      event('user/message',(await enter(agent,turn,1,[msg])).messages[0])
      const call=(name,args,id)=>event('assistant/message',{message:{content:[{...ready,name,id,arguments:args}]}})
      const reply=(toolCallId,data,isError=false,sourceTurn=turn)=>event('tool/result',{turn:sourceTurn,
        message:{toolCallId,isError,content:[{type:'text',text:(isError?'Error: ':'')+JSON.stringify(data)}]}})
      const end=()=>event('turn/end',{reason:{kind:'completed'}})
      call(ready.name,ready.arguments,'issue')
      return {id,call,reply,end}
    }
    const a={session:{}},b={session:{}}
    const first=await start(a,120),second=await start(b,121)
    first.reply('issue',{test_id:wrong},false,119)
    const pending=await tool(chart,a,{video,test_id:wrong})
    assert.equal(pending.kind,'deny')
    assert(!pending.reason.includes(wrong))
    const resolved='D:\\records\\song.mp4'
    first.reply('issue',{test_id:correct,state:'ring_review',ring_args:{video:resolved,test_id:correct}})
    second.reply('issue',{test_id:wrong})
    const args=Object.freeze({video,test_id:wrong,replay:'overview'})
    first.call(chart,args,'typo')
    const refused=await tool(chart,a,args)
    assert.equal(refused.kind,'deny')
    assert(refused.reason.includes(JSON.stringify({test_id:correct})))
    assert(!refused.reason.includes(video))
    assert.equal(args.test_id,wrong)
    assert.equal(JSON.parse(readFileSync(join(directory,'refs','test_id-'+wrong+'.json'),'utf8')).usage_id,second.id)
    assert.equal((await tool(chart,b,args)).kind,'allow')
    first.reply('typo',{message:refused.reason},true)
    for(const test_id of [undefined,correct.slice(1),wrong]){
      const denied=await tool('notescope_chart',a,{video,test_id})
      assert.equal(denied.kind,'deny')
      assert(denied.reason.includes(correct))
    }
    const other=await tool(chart,a,{video:'D:/other/song.mp4',test_id:wrong})
    assert.equal(other.kind,'deny')
    assert(!other.reason.includes(correct))
    assert.equal((await tool(ready.name,a,{video})).kind,'deny')
    assert.equal((await tool(chart,a,{...args,test_id:correct})).kind,'allow')
    assert.equal((await tool(chart,a,{video:resolved,test_id:correct,hand_ring:[.2,.2,.6,.6]})).kind,'allow')
    assert(!JSON.stringify(read(first.id)).includes(video))
    first.end()
    const next=await start(a,122)
    const stale=await tool(chart,a,{video,test_id:correct})
    assert.equal(stale.kind,'deny')
    assert(!stale.reason.includes(correct))
    next.reply('issue',{test_id:'d'.repeat(32)})
    next.call(chart,{video,test_id:'d'.repeat(32)},'expired')
    next.reply('expired',{code:'NS_TEST_EXPIRED'},true)
    assert.equal(read(next.id).stage,'failed')
    for(const name of [chart,ready.name,'notescope_test'])assert.equal((await tool(name,a,{video})).kind,'deny')
    assert.equal((await tool(chart,b,args)).kind,'allow')
    next.end()
    second.end()
    const malformed=await start(a,123)
    malformed.reply('issue',{test_id:'bad-ticket'})
    const invalid=await tool(chart,a,{video,test_id:correct})
    assert.equal(invalid.kind,'deny')
    assert(!invalid.reason.includes('bad-ticket'))
    malformed.end()
    const failed=await start(a,124)
    failed.reply('issue',{test_id:correct},true)
    assert.equal((await tool(chart,a,{video,test_id:correct})).kind,'deny')
    failed.end()
    const collision=await start(a,125)
    collision.call('notescope_ready',{video},'other-ready')
    collision.reply('issue',{test_id:correct})
    collision.reply('other-ready',{test_id:wrong})
    assert.equal(read(collision.id).stage,'failed')
    collision.end()
  }
  // Totals alone enforce the budget without fabricating a split.
  local('turn/start',{turn:9},9400)
  const aggregate={...user('/ns test "D:/records/song.mp4" BUDGET： 1000'),id:'33634956-77d4-44dd-9024-80a944d5fe90'}
  local('user/message',(await enter(desktop,9,1,[aggregate])).messages[0])
  local('assistant/message',{turn:9,step:1,message:{content:[ready]},usage:{totalTokens:1000}},9420)
  assert.equal(halts,2)
  assert.equal(read(aggregate.id).total_tokens,1000)
  assert.equal(read(aggregate.id).input_tokens,null)
  assert.equal(read(aggregate.id).output_tokens,null)
  local('turn/end',{turn:9,reason:{kind:'aborted'}},9440)
  // A rejected parameter list does not consume an inference. Real failures remain terminal.
  local('turn/start',{turn:91},9450)
  const repair={...user('/ns test "D:/records/song.mp4"'),id:'0b7bf129-b6c5-40d2-b255-e6e81068ea91'}
  local('user/message',(await enter(desktop,91,1,[repair])).messages[0])
  const submit={...ready,id:'first',name:'mcp__notescope__notescope_test'}
  assistant(91,1,20,[submit])
  assert.equal((await tool(submit.name)).kind,'allow')
  assert.equal((await tool(submit.name)).kind,'deny')
  const testError=(id,code)=>local('tool/result',{turn:91,message:{toolCallId:id,isError:true,
    content:[{type:'text',text:'Error: '+JSON.stringify({code,message:'untrusted text'})}]}},9460)
  testError('first','NS_TEST_ARGUMENTS')
  assert.equal(read(repair.id).stage,'prepare')
  assert.equal((await tool('notescope_render')).kind,'deny')
  assistant(91,2,20,[{...submit,id:'corrected'}])
  assert.equal((await tool(submit.name)).kind,'allow')
  testError('corrected','NS_INFERENCE_FAILED')
  assert.equal(read(repair.id).stage,'failed')
  assert.equal((await tool(submit.name)).kind,'deny')
  assert.equal((await tool('notescope_render')).kind,'deny')
  local('turn/end',{turn:91,reason:{kind:'completed'}},9480)
  // Only the current pending sheet is allowed before export. No second test.
  local('turn/start',{turn:10},9500)
  const clean={...user('分析手元'),content:[{type:'file',attachment:{name:'handcam.mp4'}},{type:'text',text:'分析手元'}],id:'8079455a-d85d-4c94-af3a-34834cf30e87'}
  local('user/message',(await enter(desktop,10,1,[clean])).messages[0])
  assistant(10,1,50,[ready])
  const ticket='a'.repeat(32)
  local('tool/result',{turn:10,message:{toolCallId:ready.id,content:[{type:'text',text:JSON.stringify({test_id:ticket})}]}},9520)
  assert.equal(JSON.parse(readFileSync(join(directory,'refs','test_id-'+ticket+'.json'),'utf8')).usage_id,clean.id)
  assert.equal((await tool('notescope_render')).kind,'deny')
  assistant(10,2,70,[{...ready,id:'go',name:'notescope_test'}])
  assert.equal(read(clean.id).stage,'inference')
  const activeReview='b'.repeat(32)
  local('tool/result',{turn:10,message:{toolCallId:'go',content:[{type:'text',text:JSON.stringify({state:'pending_review',review_id:activeReview})}]}},9525)
  assert.equal(read(clean.id).stage,'pending')
  assert.equal((await tool('notescope_test')).kind,'deny')
  assert.equal((await tool('notescope_render')).kind,'deny')
  assert.equal((await tool('notescope_pending',desktop,{review_id:ticket})).kind,'deny')
  const follow={...ready,name:'mcp__notescope__notescope_pending',id:'follow',arguments:{review_id:activeReview,action:'finish'}}
  assert.equal((await tool(follow.name,desktop,follow.arguments)).kind,'allow')
  assistant(10,3,12,[follow])
  assert.equal(read(clean.id).stages.pending.calls,1)
  local('tool/result',{turn:10,message:{toolCallId:'follow',content:[{type:'text',text:JSON.stringify({state:'done',next_action:'notescope_render',review_id:activeReview})}]}},9550)
  assert.equal((await tool(follow.name,desktop,follow.arguments)).kind,'deny')
  assert.equal(read(clean.id).stage,'result')
  const viewer={video:'out/song-review.mp4',html:'out/song-review.html',zip:'out/song-review.zip',summary:'out/song-review.png'}
  const files=Object.values(viewer)
  const present=(...paths)=>tool('present',desktop,{files:paths.map(path=>({path,description:'local'}))})
  assert.equal((await present(...files)).kind,'deny')
  function finishViewer(step,ref){
    const id='report-'+step
    assistant(10,step,12,[{...ready,id,name:'mcp__notescope__notescope_status'}])
    const data={state:'done',task_id:clean.id,job:'batch',model_review:{mode:'test',review_id:ref},
      files:[...files,'out/inference.json'],viewer:{...viewer,source:'input.mp4'}}
    local('tool/result',{turn:10,message:{toolCallId:id,content:[{type:'text',text:JSON.stringify(data)}]}},9551)
  }
  finishViewer(4,'c'.repeat(32))
  assert.equal((await present(...files)).kind,'deny')
  finishViewer(5,'b'.repeat(32))
  assert.equal((await present(...files)).kind,'allow')
  assert.equal((await present(viewer.zip)).kind,'allow')
  for(const forbidden of ['input.mp4','out/inference.json','out/preview.png','other/song-review.mp4'])
    assert.equal((await present(viewer.video,forbidden)).kind,'deny')
  assert.equal((await present()).kind,'deny')
  assistant(10,6,12,[{type:'tool-call',name:'present',arguments:{files:[]},id:'local-cards'}])
  assert.equal(read(clean.id).stages.present.calls,1)
  for(let i=7;i<11;i++)assistant(10,i,12)
  assert.equal((await enter(desktop,10,11)).kind,'enter')
  assert.equal((await tool('notescope_render')).kind,'allow')
  assert.equal((await tool('notescope_status')).kind,'allow')
  assert.equal((await tool('notescope_test')).kind,'deny')
  assert.equal((await tool('pwsh')).kind,'deny')
  assistant(10,12,12,[{...ready,id:'failed-export',name:'mcp__notescope__notescope_status'}])
  local('tool/result',{turn:10,message:{toolCallId:'failed-export',content:[{type:'text',text:'{"state":"failed","error":"write failed"}'}]}},9576)
  assert.equal(read(clean.id).stage,'failed')
  assert.equal((await present(viewer.video)).kind,'deny')
  for(const name of ['notescope_render','write','bash','python'])assert.equal((await tool(name)).kind,'deny')
  local('turn/end',{turn:10,reason:{kind:'completed'}},9580)
  assert.equal(read(clean.id).status,'completed')
  // An error or paused service reply never enables the export path.
  local('turn/start',{turn:11},9600)
  const paused={...clean,id:'47d44c02-488b-466c-8a8a-ce4194be6533'}
  local('user/message',(await enter(desktop,11,1,[paused])).messages[0])
  assistant(11,1,40,[ready])
  local('tool/result',{turn:11,message:{toolCallId:ready.id,content:[{type:'text',text:'{"state":"paused","stopped":true}'}]}},9650)
  assert.equal(read(paused.id).stage,'failed')
  assert.equal((await tool('notescope_test')).kind,'deny')
  assert.equal((await tool('notescope_render')).kind,'deny')
  local('turn/end',{turn:11,reason:{kind:'completed'}},9690)
  assert.equal((await tool('read')).kind,'allow')
  const settings=join(tmp,'.notescope','settings.json')
  writeFileSync(settings,JSON.stringify({token_budget_enabled:false}))
  try {
    assert.match(run('help').text,/默认只统计用量/)
    // Unmetered direct calls without a task UUID must not inherit any prior limit.
    const directCall={...ready,name:'mcp__notescope__notescope_vision',arguments:'{}'}
    const noStop=halts
    local('turn/start',{turn:12},10000)
    await enter(desktop,12,1,[user('查看旧工程')])
    assistant(12,1,1003968,[directCall])
    assert.equal((await enter(desktop,12,2)).kind,'enter')
    assistant(12,2,2300000,[{...directCall,name:'notescope_resume',arguments:JSON.stringify({token_budget:1000000})}])
    assert.equal((await enter(desktop,12,3)).kind,'enter')
    assert.equal(halts,noStop)
    local('turn/end',{turn:12,reason:{kind:'completed'}},10500)
    assert.match(run('usage',desktop).text,/3,303,968/)
    assert.match(run('usage',desktop).text,/预算保护已关闭/)
    const independent={...clean,id:'41f7eb75-4b4a-43dd-90d9-32e31827af16'}
    local('turn/start',{turn:13},11000)
    const attached=(await enter(desktop,13,1,[independent])).messages[0]
    assert.doesNotMatch(attached.content.at(-1).text,/token_budget=/)
    local('user/message',attached)
    assistant(13,1,2000000,[ready])
    assert.equal(read(independent.id).token_budget,null)
    assert.equal((await enter(desktop,13,2)).kind,'enter')
    assert.equal(halts,noStop)
    local('turn/end',{turn:13,reason:{kind:'completed'}},11500)
    assert.equal(run('test demo.mp4').kind,'success')
    const unlimited=messages.at(-1)
    assert.doesNotMatch(lastPrompt(),/token_budget=/)
    emit('turn/start',{turn:14},12000)
    emit('user/message',{id:unlimited.id},12001)
    emit('assistant/message',{turn:14,usage:{totalTokens:161234567}},12005)
    assert.equal(read(unlimited.id).total_tokens,161234567)
    assert.equal(read(unlimited.id).token_budget,null)
    assert.equal(read(unlimited.id).stop_reason,undefined)
    emit('turn/end',{turn:14,reason:{kind:'completed'}},12500)
    assert.equal(run('test demo.mp4 budget:1200').kind,'success')
    assert.match(lastPrompt(),/token_budget=1200/)
    const limited=messages.at(-1)
    emit('turn/start',{turn:15},13000)
    emit('user/message',{id:limited.id},13001)
    emit('assistant/message',{turn:15,usage:{totalTokens:1300}},13005)
    assert.equal(read(limited.id).stop_reason,'budget')
    emit('turn/end',{turn:15,reason:{kind:'aborted'}},13500)
  }finally{unlinkSync(settings)}
  assert.equal(run('test "demo budget:1200.mp4"').kind,'success')
  assert.doesNotMatch(lastPrompt(),/token_budget=/)
  assert.equal(run('test --music "demo song.mp4" budget:100000000').kind,'success')
  assert.match(lastPrompt(),/token_budget=100000000/)
  assert.doesNotMatch(lastPrompt(),/budget:100000000/)
  console.log('PASS disabled budget, direct resume, attached test, normal command, accounting and explicit opt-in')
  console.log('PASS attachment-first command, direct quota, pre-step veto, uncapped preparation and session isolation')
} finally {
  if(priorRoot!==undefined)process.env.NOTESCOPE_TASK_HOME=priorRoot
  if (priorHome===undefined) delete process.env.HOME
  else process.env.HOME=priorHome
  if (priorProfile===undefined) delete process.env.USERPROFILE
  else process.env.USERPROFILE=priorProfile
  if (priorDsh===undefined) delete process.env.DSH_HOME
  else process.env.DSH_HOME=priorDsh
  if (existsSync(directory)) {
    rmSync(join(directory,'refs'),{recursive:true,force:true})
    for (const name of readdirSync(directory)) unlinkSync(join(directory,name))
    rmdirSync(directory)
  }
  rmSync(join(tmp,'.notescope','tasks'),{recursive:true,force:true})
  if (existsSync(join(tmp,'.notescope'))) rmdirSync(join(tmp,'.notescope'))
  rmdirSync(tmp)
}
console.log('PASS DSH per-turn usage, cache accounting, missing usage, session isolation and model-free queries')

"""Public search, matching and temporary audio. Queries never include the handcam path."""
import time,tempfile,json,sys,uuid,re,unicodedata,shutil,subprocess as sp,importlib.util
from concurrent.futures import ThreadPoolExecutor
from urllib import request,parse
from pathlib import Path
from core import APP_VERSION,run,project,summary
import numpy as np
import audio_mix as am
CAT='https://maimai.lxns.net/api/v0/maimai/song/list?notes=true&all=true'
AUDIO='https://assets2.lxns.net/maimai/music/{}.mp3'
LEVELS=['BASIC','ADVANCED','EXPERT','MASTER','Re:MASTER']
searches={};verified={};cache=None
def sig(meta):
    f=Path(meta['video'])
    return str(f.resolve()),f.stat().st_size,f.stat().st_mtime_ns
def clean():
    for store in searches,verified:
        for k,v in list(store.items()):
            if time.monotonic()-v['at']>1800 or len(store)>16:
                store.pop(k)
                # Review jobs may still own the temporary audio. The last owner cleans it up.
def slug(t):
    return ''.join(c for c in unicodedata.normalize('NFKC',t).casefold() if c.isalnum())
class NoRedirect(request.HTTPRedirectHandler):
    def redirect_request(self,*a,**kw):return None
def get(url,limit):
    req=request.Request(url,headers={'User-Agent':'NoteScope/'+APP_VERSION})
    with request.build_opener(NoRedirect()).open(req,timeout=12) as f:
        data=f.read(limit+1)
        if len(data)>limit:raise ValueError('资源过大')
        return data
def store_facts(songs):
    """Remember only public chart metadata for a later offline render."""
    from appearance import home
    try:
        target=home()/'music-facts-v1.json'
        facts=[]
        for song in songs:
            if not isinstance(song,dict) or not isinstance(song.get('difficulties'),dict):
                continue
            fields=('difficulty','level','level_value','notes')
            charts={k:[{key:v[key] for key in fields if key in v} for v in song['difficulties'].get(k,[]) if isinstance(v,dict)]
                    for k in ('dx','standard')}
            facts.append(dict(id=song.get('id'),title=song.get('title'),artist=song.get('artist'),
                              bpm=song.get('bpm'),difficulties=charts))
        if not facts:return
        target.parent.mkdir(exist_ok=True,parents=True)
        tmp=target.with_name('music-facts-'+uuid.uuid4().hex+'.tmp')
        try:
            tmp.write_text(json.dumps(facts,ensure_ascii=False,allow_nan=False,separators=(',',':')),'utf8')
            tmp.replace(target)
        finally:
            tmp.unlink(missing_ok=True)
    except (OSError,ValueError,TypeError):
        return


def chart_catalog():
    """Never send a song name, video or network request from the renderer."""
    if cache:return cache[1]
    from appearance import home
    target=home()/'music-facts-v1.json'
    try:
        if target.is_file() and target.stat().st_size<22_000_000:
            items=json.loads(target.read_text('utf8'))
            if isinstance(items,list):return items
    except (OSError,ValueError):
        pass
    return ()


def catalog(fetch=None, *, refresh=False, remember=True):
    global cache
    if not remember or refresh or not cache or time.monotonic()-cache[0]>3600:
        songs=json.loads((fetch or get)(CAT,22000000))['songs']
        if not isinstance(songs,list) or not songs:raise ValueError('曲库没有返回歌曲列表')
        if not remember:return songs
        cache=time.monotonic(),songs
        store_facts(cache[1])
    return cache[1]
def downloader():
    if importlib.util.find_spec('yt_dlp'):return [sys.executable,'-B','-X','utf8','-m','yt_dlp']
    exe=shutil.which('yt-dlp')
    return [exe] if exe else []
def yt(args,timeout=23):
    app=downloader()
    if not app:raise ValueError('未安装 yt-dlp')
    node=['--js-runtimes','node'] if shutil.which('node') else []
    return run(app+['--ignore-config','--no-plugin-dirs','--no-cache-dir','--no-warnings','--no-progress',
        '--socket-timeout','8','--retries','0','--extractor-retries','0','--fragment-retries','0',
        '--encoding','utf-8',*node,*args],timeout=timeout,stdin=sp.DEVNULL)
def canonical(url):
    try:
        u=parse.urlsplit(url)
        if u.scheme!='https' or u.username or u.password or u.port not in (443,None):return None
        q=parse.parse_qs(u.query)
        if u.hostname in ('www.bilibili.com','m.bilibili.com','bilibili.com'):
            m=re.fullmatch('/video/(BV[a-zA-Z0-9]{10})/?',u.path)
            page=q.get('p',['1'])[0]
            if m and re.fullmatch('[1-9][0-9]{0,2}',page):
                return 'https://www.bilibili.com/video/'+m[1]+'/'+('?p='+page if page!='1' else '')
        if u.hostname in ('www.youtube.com','youtube.com','m.youtube.com','youtu.be'):
            key=u.path[1:] if u.hostname=='youtu.be' else q.get('v',[''])[0] if u.path=='/watch' else ''
            if re.fullmatch('[A-Za-z0-9_-]{11}',key):return 'https://www.youtube.com/watch?v='+key
    except (ValueError,TypeError):pass
    return None
def score(title,ctx):
    title=unicodedata.normalize('NFKC',title).upper()
    if slug(ctx['title']) not in slug(title):return 0
    if not re.search('谱面确认|譜面確認|外部出力|CHART PREVIEW|譜面動画',title):return 0
    if re.search('手元|攻略|解说|替换音源|倍速播放|SLOWED|COVER BY',title):return 0
    norm=re.sub(r'RE[\s:\-]*MASTER','REMASTER',title)
    lv=set(re.findall('(?<![A-Z])(?:REMASTER|MASTER|EXPERT|ADVANCED|BASIC)(?![A-Z])',norm))
    if lv!={slug(ctx['difficulty']).upper()}:return 0
    tag=re.sub(r'(?:MAIMAI|舞萌)\s*DX','MAIMAI',norm)
    dx=re.search('(?<![A-Z])DX(?![A-Z])|豪华谱|でらっくす',tag)
    sd=re.search('(?<![A-Z])(?:SD|STANDARD)(?![A-Z])|标准谱|標準譜|スタンダード',tag)
    if (ctx['chart_type']=='dx' and sd) or (ctx['chart_type']=='standard' and dx):return 0
    return 45+20*bool(dx or sd)+10*bool(re.search('无打击音|打鍵音なし|ANSWER音なし',tag))
def lookup(prefix,q):
    return json.loads(yt(['--dump-single-json','--flat-playlist','--skip-download','--',prefix+'5:'+q])).get('entries') or []
def matches(entries,ctx):
    hits=[];conflict=False
    for s in entries:
        if slug(s['title'])!=slug(ctx['title']) or not 0<int(s['id'])<10000:continue
        for row in s['difficulties'].get(ctx['chart_type'],[]):
            if row['difficulty']!=LEVELS.index(ctx['difficulty']):continue
            n=row.get('notes') or {}
            if ((ctx.get('bpm') and s.get('bpm') and abs(ctx['bpm']-s['bpm'])>1) or
                (ctx.get('note_total') and n.get('total') and ctx['note_total']!=n['total']) or
                any(k.lower() in n and n[k.lower()]!=v for k,v in ctx.get('counts',{}).items())):
                conflict=True;continue
            hits.append(dict(site='落雪曲库',song_id=int(s['id']),url=AUDIO.format(int(s['id'])),title=s['title'],
                        artist=s.get('artist'),notes=n,bpm=s.get('bpm'),level=row.get('level'),level_value=row.get('level_value'),score=100))
    return hits,conflict and not hits
def search(meta,x):
    clean()
    name=' '.join(x['title'].split())
    if not slug(name) or len(name)>130 or re.search(r'://|[\\/]{2}|[a-zA-Z]:[\\/]',name):raise ValueError('请从画面确认曲名，不能用文件路径检索')
    import chart_source
    level,rank=chart_source.local_slot(x.get('level'),x['difficulty'])
    ctx=dict(title=name,difficulty=rank,chart_type=x['chart_type'])
    if ctx['chart_type'] not in ('dx','standard') or ctx['difficulty'] not in LEVELS:raise ValueError('先核实谱种、难度')
    for k in ('note_total','bpm'):
        if x.get(k):ctx[k]=x[k]
    if x.get('chart'):
        p,w=project(meta,x['chart'],level=level,difficulty=rank,offset=x.get('offset',0.0))
        a=summary(p)
        if w or not a['total'] or ctx.get('note_total',a['total'])!=a['total']:raise ValueError('物量不一致或存在谱面解析警告')
        ctx.update(note_total=a['total'],counts=a['counts'])
        if 'offset' in x:ctx['interval']=[a['offset'],a['last']]
    q=name+(' DX ' if ctx['chart_type']=='dx' else ' ')+ctx['difficulty']
    queries=['maimai 谱面确认 '+q,'maimai 譜面確認 '+q]
    rows=[];errors=[];seen=set();conflict=False
    def add(url,title,rank):
        url=canonical(url)
        if not url or url in seen:return
        seen.add(url)
        rows.append(dict(site='B站' if 'bilibili.com/' in url else 'YouTube',url=url,title=title[:200],score=rank))
    with ThreadPoolExecutor(max_workers=3) as pool:
        jobs=[('落雪曲库',pool.submit(catalog)),('B站',pool.submit(lookup,'bilisearch',queries[0])),('YouTube',pool.submit(lookup,'ytsearch',queries[1]))]
        for url in x.get('web_urls',[])[:6]:add(url,'网页搜索候选，验证时复查标题',60)
        for site,job in jobs:
            try:
                entries=job.result()
                if site=='落雪曲库':
                    hits,conflict=matches(entries,ctx)
                    if len(hits)==1 and ctx.get('note_total') and (hits[0].get('notes') or {}).get('total')==ctx['note_total']:
                        ctx.update({k:hits[0].get(k) for k in ('song_id','level','level_value')})
                    rows.extend(hits)
                else:
                    for e in entries[:5]:
                        title=e.get('title','')
                        rank=score(title,ctx)
                        prefix='https://www.bilibili.com/video/' if site=='B站' else 'https://www.youtube.com/watch?v='
                        if rank:add(canonical(e.get('webpage_url','')) or canonical(e.get('url','')) or prefix+str(e.get('id','')),title,rank)
            except Exception:errors.append(site+'暂不可用'+('，缺少 yt-dlp' if site!='落雪曲库' and not downloader() else ''))
    if conflict:rows.clear();errors.append('曲库物量或 BPM 冲突，请先核谱')
    rows.sort(key=lambda r:-r['score'])
    for i,row in enumerate(rows,1):row['id']=i
    token=uuid.uuid4().hex
    searches[token]=dict(at=time.monotonic(),ctx=ctx,meta=meta,signature=sig(meta),rows=rows)
    return dict(search_id=token,identity=ctx,queries=queries,candidates=rows,diagnostics=errors)
def fetch(row,ctx,d):
    if row.get('song_id'):
        data=get(AUDIO.format(row['song_id']),32*1024*1024)
        if not (data.startswith(b'ID3') or len(data)>2 and data[0]==255 and data[1]&224==224):raise ValueError('不是 MP3 格式')
        f=d/'music.mp3';f.write_bytes(data)
        return f
    url=canonical(row['url'])
    if not url:raise ValueError('来源无效')
    info=json.loads(yt(['--no-playlist','--skip-download','--dump-single-json','--',url]))
    if not score(info.get('title',''),ctx):raise ValueError('标题、谱种或难度不符')
    if info.get('is_live') or info.get('availability') not in (None,'public') or not 10<=float(info.get('duration') or 0)<=420:
        raise ValueError('非公开单曲或时长不符')
    row['title']=info['title'][:200]
    yt(['--no-playlist','--max-filesize','70M','-f','bestaudio/best','-o',str(d/'track.%(ext)s'),'--',url],72)
    files=[p for p in d.glob('track.*') if p.suffix.lower() in am.AUDIO.split() and p.stat().st_size<=70*1024*1024]
    if len(files)!=1:raise ValueError('无法获取单曲')
    return files[0]

def confirm(meta,ctx,path,x):
    ref,rd=am.audio_info(path)
    if not 3<=rd<=420:raise ValueError('参考音频时长不符')
    y=am.pcm(ref)
    try:return confirm_standard(meta,ctx,ref,rd,x,y)
    except ValueError as error:
        if min(len(x),len(y))<am.SR*30:raise
        try:m=am.room_plan(meta,ref,x,y)
        except ValueError:raise error from None
        if ctx.get('interval'):
            a,b=ctx['interval']
            lo,hi=am.overlap(m,0,meta['duration'])
            if b<=0 or a>=meta['duration'] or lo>max(a,0)+1 or hi<min(b,meta['duration'])-1:
                raise ValueError('音乐未覆盖可见拍点')
        return m

def confirm_standard(meta,ctx,ref,rd,x,y):
    offset,rate,similarity=am.align(x,y)
    sr=am.SR
    dx=len(x)/sr
    lo=max(0.,offset);hi=min(dx,offset+rate*len(y)/sr)
    if hi-lo<2.9 or hi-lo<min(.65*dx,dx-1):raise ValueError('重合太短')
    if ctx.get('interval'):
        a,b=ctx['interval']
        if b<=0 or a>=dx or lo>max(a,0)+1 or hi<min(dx,b)-1:raise ValueError('音乐未覆盖可见拍点')
    # Independent short windows use normalised spectral similarity around the proposed lag.
    checks=[]
    width=min(12.,(hi-lo)*.28)
    for ratio in (.17,.50,.83):
        mid=lo+(hi-lo)*ratio
        start=mid-width/2
        i,j=round(start*sr),round((start-offset)*sr/rate)
        n=round(width*sr)
        left=am.features(x[i:i+n])
        right=am.features(y[j:j+round(n/rate)])
        size=min(len(left),len(right))
        if size<50:raise ValueError('核验区间太短')
        values=[]
        for lag in range(-12,13):
            u=left[12:size-12];v=right[12-lag:size-12-lag]
            values.append(float(np.mean(np.sum(u*v,axis=1))))
        k=int(np.argmax(values));peak=values[k]
        if abs(k-12)>4 or peak<(.09 if width<3 else .055) or peak-np.median(values)<.019:
            raise ValueError('首、中、尾至少一段未通过相似度或时间差核对')
        checks.append(dict(video_s=round(mid,3),residual_ms=(k-12)*10,similarity=round(peak,4)))
    return dict(reference=ref,offset=offset,rate=rate,hand_db=0.,music_db=-3.,
                ref_from=max(0,(lo-offset)/rate),ref_to=min(rd,(hi-offset)/rate),
                method='verified',similarity=similarity,sections=checks,
                reference_window=[round((lo-offset)/rate,4),round((hi-offset)/rate,4)])
def verify(x):
    clean()
    item=searches.get(x['search_id'])
    if not item:raise ValueError('检索已过期，请重新搜索')
    meta=item['meta']
    if sig(meta)!=item['signature']:raise ValueError('视频已更改')
    if not meta['audio'] or meta['duration']>600:return dict(matched=False,reason='NS_AUDIO_UNCERTAIN')
    try:original=am.pcm(meta['video'])
    except (ValueError,sp.SubprocessError):return dict(matched=False,reason='NS_AUDIO_UNCERTAIN')
    rows={r['id']:r for r in item['rows']}
    rejected=[];start=time.monotonic()
    for k in list(dict.fromkeys(x.get('candidate_ids',list(rows))))[:4]:
        if k not in rows or time.monotonic()-start>165:continue
        row=rows[k];tmp=tempfile.TemporaryDirectory(prefix='NoteScope-audio-')
        try:
            path=fetch(row,item['ctx'],Path(tmp.name))
            m=confirm(meta,item['ctx'],path,original)
            m['source']={a:row[a] for a in ('site','title','url')}
            m['identity']=item['ctx']
            token=uuid.uuid4().hex
            verified[token]=dict(at=time.monotonic(),tmp=tmp,signature=item['signature'],mix=m)
            return dict(matched=True,reference_id=token,mix=am.public(m),rejected=rejected,
                audio_args=dict(reference_id=token,require_music=True),
                note='判定、预览、正式导出只需合入 audio_args。mix.offset 是音轨零点，已随编号绑定，请勿另传 audio_offset、audio_anchors 或 ref_from/ref_to。谱面首音仍沿用 test_args。')
        except Exception as exc:
            tmp.cleanup()
            rejected.append(dict(id=k,reason=str(exc)[:100] if type(exc)==ValueError and '手动' not in str(exc) else '候选不可用或仅局部相似'))
    return dict(matched=False,reason='NS_AUDIO_UNCERTAIN',rejected=rejected)
def same_timing(mix, args):
    # Only accept exact numeric echoes of the verified plan. Never replace its values.
    if 'audio_anchors' in args:return False
    return all(k not in args or type(args[k]) in (float,int) and args[k]==mix.get(field)
               for k,field in (('audio_offset','offset'),('ref_from','ref_from'),('ref_to','ref_to')))

def resolve(meta,args):
    clean();entry=verified.get(args.get('reference_id'))
    if not entry or entry['signature']!=sig(meta):raise ValueError('编号过期或不属于这段手元')
    if 'reference' in args or not same_timing(entry['mix'],args):
        raise ValueError('请勿覆盖已核验的音频参数，使用 reference_id 时只需沿用同一音源编号。')
    entry['at']=time.monotonic()
    m=entry['mix'].copy()
    for k in ('music_db','hand_db'):
        if k in args:m[k]=am.number(args[k],-60,12)
    return m


def recognize(meta):
    """No external request. Report a matching recording, never infer chart difficulty from music."""
    clean()
    if not verified or not meta['audio'] or not 3<=meta['duration']<=600:return []
    seen=set();result=[]
    try:x=am.pcm(meta['video'])
    except (ValueError,OSError,sp.SubprocessError):return []
    for entry in reversed(list(verified.values())):
        old=entry['mix']
        if len(seen)>=6:break
        if 'source' not in old or old['source']['url'] in seen:continue
        seen.add(old['source']['url'])
        try:m=confirm(meta,{},old['reference'],x)
        except (ValueError,sp.SubprocessError,OSError):continue
        result.append(dict(title=old['identity']['title'],url=old['source']['url'],
                           reference_window=m['reference_window'],sections=m['sections'],
                           notice='仅确认同曲，不能据此推断难度、谱种或判定。请按曲名重新检索。'))
        if len(seen)>=6 or len(result)>=2:break
    return result

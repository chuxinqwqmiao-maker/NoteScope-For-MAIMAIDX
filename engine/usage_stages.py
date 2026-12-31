"""Bounded, content-free accounting. Tool time and host tokens are different quantities."""
import csv
import math
from pathlib import Path

FIELDS=('input_tokens','cached_input_tokens','cache_write_input_tokens','output_tokens','reasoning_output_tokens','total_tokens')
LABELS={
    'initial':'首次读数前','ready':'模型自检与取景','vision':'视觉自检','inspect':'画面检查',
    'chart':'谱面与首中尾校时','music_search':'音源检索','music_verify':'音源比对与对齐',
    'mix':'混音','test':'本地 ONNX 判定','pending':'AI 待核复查','scan':'本地扫描','review':'发起复核',
    'verify':'逐项复核','reconcile':'核分与收尾','preview':'预览','render':'正式导出',
    'status':'查询与验收','resume':'恢复','workers':'协作任务','shared':'混合调用',
    'reply':'对话与答复','other':'其他调用','gap':'未能分摊'}
ALIASES={'task':'resume','practice':'review','analyze_by_ai':'review','model_start':'review',
         'model_read':'verify','evidence':'verify'}


def category(name,x):
    key=name.removeprefix('notescope_')
    if key=='render' and x.get('preview'):return 'preview'
    # A ring-only chart request verifies framing and does not look up a song.
    if key=='chart' and 'hand_ring' in x and set(x)<={'video','scene','test_id','hand_ring','token_budget'}:
        return 'inspect'
    return ALIASES.get(key,key if key in LABELS else 'other')


def valid(n):
    return type(n) is int and n>=0


def unavailable(run):
    hints={
        'no_thread':'Codex 没有提供本次对话编号。',
        'invalid_thread':'无法核实本次 Codex 对话编号。',
        'no_rollout':'找不到本次对话的本地 Codex 计量记录。',
        'no_active_turn':'未找到当前这轮的开始记录。',
        'no_turn_counts':'当前这轮还没有可核验的 Codex token 读数。',
        'no_usage_id':'DSH 没有传入本次用量编号。',
        'no_dsh_counts':'DSH 暂无本次可读取的 token 计数，可在结束后用 /ns usage 查询。',
        'no_client_counts':'当前客户端未提供本轮 token 计数。'}
    key=run.get('missing') if run['host']=='Codex' else None
    if run['host']=='DSH':key='no_dsh_counts' if run.get('key') else 'no_usage_id'
    if key not in hints:key='no_client_counts'
    return key,hints[key]+' token 及吞吐量未知，仍统计本机耗时。'


def positive(n):
    return type(n) in (int,float) and 0<n<1e12


def render_metrics(data):
    seconds=data.get('render_elapsed_seconds')
    frames,length=data.get('render_frames'),data.get('video_seconds')
    if not positive(seconds):return {}
    info=dict(render_elapsed_seconds=seconds)
    if valid(frames) and 0<frames<1e10:
        info.update(render_frames=frames,render_fps=round(frames/seconds,2))
    if positive(length):
        info.update(video_seconds=length,render_realtime_factor=round(length/seconds,3))
    return info


def add_rates(s,run):
    """Whole-run rates. Never divide counts by the time spent inside an MCP tool."""
    elapsed=s.get('elapsed_seconds')
    s.update(run.get('render_metrics',{}))
    for key in ('input_tokens','output_tokens','total_tokens'):
        value=s.get(key)
        s[key+'_per_wall_second']=round(value/elapsed,2) if positive(elapsed) and valid(value) else None
    if not valid(s.get('total_tokens')):
        s['meter_reason'],s['meter_note']=unavailable(run)
    else:
        s['meter_note']=('仅计已上报部分。' if s.get('status')=='partial' else '')+(
            '平均 token/s 按本轮计量经过的秒数计算，含本地处理和等待。缓存已计入输入。' if positive(elapsed)
            else '计时不足，暂不计算平均 token/s。')


def values(s):
    return {k:s.get(k) if valid(s.get(k)) else None for k in FIELDS}


def row(key):
    return dict(stage=key,label=LABELS[key],tool_calls=0,tool_seconds=0.0,local_llm_tokens=0)


def add(r,delta,partial=False):
    for k in FIELDS:
        if delta[k] is None:r.setdefault('_missing',set()).add(k)
        else:r[k]=r.get(k,0)+delta[k]
    if partial or delta['total_tokens'] is None:r['partial']=True


class Meter:
    def __init__(self):
        self.rows={}
        self.last=None
        self.gap=False
        self.reset=False

    def entry(self,key):
        return self.rows.setdefault(key,row(key))

    def observe(self,key,s):
        """Attribute the difference *up to* a tool request, never to CPU/GPU inference."""
        v=values(s)
        if v['total_tokens'] is None:
            self.gap=True
            if key:self.entry(key)['partial']=True
            return
        last=self.last
        self.last=v
        if last and any(v[k] is not None and last[k] is not None and v[k]<last[k] for k in FIELDS):
            # The host changed its origin. Mixing the two series would double-count.
            self.reset=True
            for previous in self.rows.values():
                for k in FIELDS:previous.pop(k,None)
                previous.pop('_missing',None)
                previous['partial']=True
            last=None
        if last is None:
            group='gap' if self.gap or self.reset else 'initial'
            delta=v
        else:
            delta={k:v[k]-last[k] if v[k] is not None and last[k] is not None else None for k in FIELDS}
            group=key if key and not self.gap else 'gap'
        self.gap=False
        if not delta['total_tokens'] and (not key or last is None):return
        add(self.entry(group),delta,s.get('status')!='snapshot' or self.reset)

    def tool(self,key,seconds,render_seconds=None):
        r=self.entry(key)
        r['tool_calls']+=1
        r['tool_seconds']+=seconds
        if type(render_seconds) in (int,float) and math.isfinite(render_seconds) and render_seconds>=0:
            self.entry('render')['render_seconds']=round(render_seconds,3)

    def report(self,s,host_rows=None):
        rows={k:dict(v) for k,v in self.rows.items()}
        if host_rows is not None:
            # A DSH message has one usage record, including messages with several calls.
            rows={k:{**row(k),**v} for k,v in host_rows.items()}
            for k,v in self.rows.items():
                if v['tool_calls'] or 'render_seconds' in v:
                    rows.setdefault(k,row(k)).update({a:v[a] for a in ('tool_calls','tool_seconds','render_seconds') if a in v})
        out=[]
        for r in rows.values():
            missing=r.pop('_missing',())
            for k in FIELDS:
                if k in missing or k not in r:r[k]=None
            r['tool_seconds']=round(r['tool_seconds'],3)
            r['status']='unavailable' if r['total_tokens'] is None else 'partial' if r.get('partial') else 'reported'
            r.pop('partial',None)
            out.append(r)
        measured=sum(r['total_tokens'] or 0 for r in out)
        available=valid(s.get('total_tokens')) and s['total_tokens']==measured and not self.gap
        if not available:
            # Inconsistent readings must never appear as a complete breakdown.
            for r in out:
                for k in FIELDS:r[k]=None
                r['status']='unavailable'
        method='host_messages' if host_rows is not None else 'tool_boundaries'
        note=('按宿主消息归类。一次调用涉及多个环节时单列混合调用。' if host_rows is not None else
              '按调用前宿主累计读数的差额归类，含相邻对话。首笔和跨缺口读数单列。')
        if self.reset and host_rows is None:note+='宿主计数曾回退，仅列重置后可核算的用量。'
        return dict(stages=out,stage_method=method,stage_note=note+
                    '工具耗时只计本地调用。后台渲染耗时单列，与轮询可能重叠。本地计算消耗大模型 token 为 0。空值表示未上报。')


def messages(raw):
    """Validate message totals from the same atomic DSH snapshot."""
    try:
        records=raw['stages']
        if not isinstance(records,dict) or not records or not set(records)<=LABELS.keys():return
        rows={}
        for k,item in records.items():
            if not isinstance(item,dict) or not valid(item.get('calls')) or not item['calls']:return
            entry={a:b for a,b in values(item).items() if b is not None}
            if any(item.get(a) is not None and a not in entry for a in FIELDS):return
            if 'input_tokens' in entry and entry['input_tokens']+entry['output_tokens']!=entry.get('total_tokens'):return
            rows[k]=dict(entry,host_calls=item['calls'],partial=bool(item.get('partial')))
        if sum(r['host_calls'] for r in rows.values())!=raw['calls']:return
        for field in FIELDS:
            if valid(raw.get(field)) and sum(r.get(field,0) for r in rows.values())!=raw[field]:return
        return rows
    except (OSError,KeyError,TypeError,AttributeError,ValueError,RecursionError):
        return


def save_table(folder,report):
    dest=Path(folder)/'usage-stages.csv'
    with dest.open('x',encoding='utf-8-sig',newline='') as stream:
        writer=csv.writer(stream)
        keys=('label','status','tool_calls','tool_seconds','render_seconds',*FIELDS,'local_llm_tokens')
        writer.writerow(['环节','宿主计量','本地调用次数','工具耗时秒','后台渲染秒','输入','含缓存读','含缓存写','输出','含推理','合计 token','本地大模型 token'])
        for stage in report['stages']:writer.writerow([stage.get(k) for k in keys])
    return dest

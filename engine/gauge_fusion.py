"""Audit conditional distributions of missing grades using the rim and the top gauge.

Each state is an aggregate ledger, never an edit to a note. Reject incomplete
ledgers, contradictory checkpoints and excessively broad searches. Preserve the
independent observations and report uncertainty when several ledgers survive.
"""
import bisect
from collections import Counter, defaultdict

import core


class _Skip(Exception):
    pass


def _verify(board,points,steps,rows):
    if len(rows)>12000 or len(points)>30000:
        raise _Skip('数据规模超过逐段约束的范围')
    # Totals are meaningful only if all three visible loss columns start at zero
    # and reach the result totals. Never extend the last reading to the ending.
    first,last={},{}
    for point in points:
        for g,n in point['counts'].items():
            first.setdefault(g,n)
            last[g]=n
    for g in ('GREAT','GOOD','MISS'):
        if first.get(g)!=0 or last.get(g)!=board['counts'][g]:
            raise _Skip('圆屏起止计数未覆盖整局')
        inc=[s for s in steps if s['grade']==g]
        if any(s['difference']<0 for s in inc):
            raise _Skip('计数与判定出现反向冲突')
        if sum(s['difference'] for s in inc)!=sum(v[g]for v in board['missing'].values()):
            raise _Skip('累计增量与结算缺口不符')
    if any(n<0 for v in board['missing'].values() for n in v.values()):
        raise _Skip('有一档已识别数量超过结算')
    if board['status']!='consistent' or board['possibilities']>len(board['examples']):
        raise _Skip('结算与百分数无法完整约束细判')
    if any(r.get('grade') and r['grade'] not in ('PERFECT','GREAT','GOOD','MISS') for r in rows):
        raise _Skip('存在不支持的判定')


def _loss(kind,g):
    if kind=='BREAK':
        return {'PERFECT':(0,5),'GREAT':(10,12),'GOOD':(30,14),'MISS':(50,20)}[g]
    w=core.WEIGHTS[core.KINDS.index(kind)]
    return w*{'PERFECT':0,'GREAT':2,'GOOD':5,'MISS':10}[g],0


def _prefix(rows):
    prefix=[(0,)*7]
    for row in rows:
        w,b,x,y,p,g,u=prefix[-1]
        k=row['kind']
        w+=core.WEIGHTS[core.KINDS.index(k)]
        b+=k=='BREAK'
        group=row['grade']
        if group:
            dx,dy=_loss(k,group)
            x+=dx
            y+=dy
        if k=='BREAK':
            p+=group=='PERFECT'
            g+=group=='GREAT'
            u+=not group
        prefix.append((w,b,x,y,p,g,u))
    return prefix


def _counter_bounds(points,board,t):
    before,after={},{}
    for row in points:
        if row['t']<=t-.045:before.update(row['counts'])
        if row['t']>=t+.045:
            for g,n in row['counts'].items():after.setdefault(g,n)
    return sum(before.values()),sum(after.get(g,n) for g,n in board['counts'].items())


class _Ledger:
    def __init__(self,info,rows,points,steps,board):
        self.board=board
        self.rows=sorted(rows,key=lambda r:r['q'])
        self.clock=[r['q'] for r in self.rows]
        self.prefix=_prefix(self.rows)
        self.w=info['weight']
        self.b=info['counts']['BREAK']
        self.points=points
        self.kind={r['i']:r['kind'] for r in rows if not r['grade']}
        self.grades=[(k,g) for k,v in board['missing'].items() for g,n in v.items() if n and g!='PERFECT']
        self.limit=tuple(board['missing'][k][g] for k,g in self.grades)
        self.p=board['missing']['BREAK']['PERFECT']
        # All BREAKs contribute weight, but a yellow tail cannot pay P1/P2.
        self.p_keys={r['i'] for r in self.rows if r['kind']=='BREAK'
                     and not r.get('tail') and not r['grade']}
        self.capacity=[0]
        for r in self.rows:
            self.capacity.append(self.capacity[-1]+int(r['i'] in self.p_keys))
        if self.p>self.capacity[-1]:
            raise _Skip('绝赞星尾不分大小 P，剩余绝赞按键不足')
        self.cost=[_loss(k,g) for k,g in self.grades]
        self.bg=[g==('BREAK','GREAT') for g in self.grades]
        self.is_break=[k=='BREAK' for k,g in self.grades]
        self.slots=[]
        self.steps=[]
        for s in steps:
            if s['grade']=='PERFECT' or s['difference']<=0:continue
            allowed={self.kind.get(i) for i in s['note_ids']}
            choices=[j for j,(k,g) in enumerate(self.grades) if g==s['grade'] and k in allowed]
            if not choices:raise _Skip('有变动缺少对应音符类型')
            for _ in range(s['difference']):
                self.slots.append(choices)
                self.steps.append(s)
        if len(self.slots)>256:raise _Skip('累计缺口过多，保留原始时间窗')
        self.zero=tuple(0 for _ in self.grades)
        self.forward=[{self.zero}]
        self.operations=0
        for choices in self.slots:
            self.forward.append(self._advance(self.forward[-1],choices))
            if len(self.forward[-1])>6000:raise _Skip('受遮挡的可行分配过多')
        if self.limit not in self.forward[-1]:
            raise _Skip('没有与全部结算行相符的增量分配')
        self.forward[-1]={self.limit}
        for a in reversed(range(len(self.slots))):
            self.forward[a]&=self._advance(self.forward[a+1],self.slots[a],-1)

    def _advance(self,states,choices,sign=1):
        self.operations+=len(states)*len(choices)
        if self.operations>2000000:raise _Skip('可行分配过多，保留原始区间')
        return {v[:j]+(v[j]+sign,)+v[j+1:] for v in states for j in choices
                if 0<=v[j]+sign<=self.limit[j]}

    def _range(self,a,b,values,sign=1):
        for j in range(a,b,sign):
            i=j if sign>0 else j-1
            values=self._advance(values,self.slots[i],sign)&self.forward[j+sign]
            if not values:break
        return values

    def _distinct(self,left,right,before,after,reserved=0):
        """Admit an edge only when distinct notes can realize its grade quotas.

        Each slot must use an eligible unmarked note inside this prefix pair.
        Remember occupied keys only while a later slot can still use them.
        Edges with the same quotas share the search across BREAK subgrades.
        """
        start,stop=left['pos'],right['pos']
        need=tuple(b-a for a,b in zip(before,after))
        if any(n<0 for n in need) or sum(need)!=stop-start:return None
        # Reserve actual non-tail keys for unassigned BREAK PERFECTs. A
        # missing GREAT can consume a tail instead, if this time slot allows it.
        free=self.capacity[right['index']]-self.capacity[left['index']]-reserved
        if free<0:return None
        if start==stop:return {}
        cache=right.setdefault('allocations',{})
        cache_key=(need,free)
        if cache_key in cache:return cache[cache_key]
        ids={r['i'] for r in self.rows[left['index']:right['index']]}
        options=[]
        for slot in range(start,stop):
            row=self.steps[slot]
            choices={self.grades[j][0]:j for j in self.slots[slot] if need[j]}
            items=[(i,choices[self.kind[i]]) for i in row['note_ids']
                   if i in ids and self.kind.get(i) in choices]
            if not items:
                cache[cache_key]=None
                return None
            options.append(items)
        future=[set() for _ in range(len(options)+1)]
        for j in reversed(range(len(options))):
            self.operations+=len(options[j])+len(future[j+1])
            if self.operations>2000000:raise _Skip('重叠候选过多，保留原始区间')
            future[j]=future[j+1].union(i for i,_ in options[j])
        viable=defaultdict(set)
        memo={}
        def visit(pos,counts,used,remaining):
            if remaining<0:return False
            if pos==len(options):return True
            key=(pos,counts,used,remaining)
            if key in memo:return memo[key]
            works=False
            self.operations+=len(options[pos])
            if self.operations>2000000:raise _Skip('重叠候选过多，保留原始区间')
            for i,j in options[pos]:
                if not counts[j] or i in used:continue
                rest=counts[:j]+(counts[j]-1,)+counts[j+1:]
                if visit(pos+1,rest,(used|{i})&future[pos+1],remaining-(i in self.p_keys)):
                    viable[start+pos].add(i)
                    works=True
            memo[key]=works
            return works
        result=viable if visit(0,need,frozenset(),free) else None
        cache[cache_key]=result
        return result

    def _fit(self,n,pos,value):
        w,b,x,y,p,g,u=self.prefix[n]
        for key in self.forward[pos]:
            keyx=x+sum(q*cost[0] for q,cost in zip(key,self.cost))
            keyy=y+sum(q*cost[1] for q,cost in zip(key,self.cost))
            gg=g+sum(q*add for q,add in zip(key,self.bg))
            marked=sum(q*add for q,add in zip(key,self.is_break))
            # The bonus uses twentieths and base losses use tenths of a TAP.
            # Find all integer bonus losses with the observed 4-decimal floor.
            for z,ex in enumerate(self.board['examples']):
                max_extra=2*ex['G2']+3*ex['G3']
                for extra in range(min(3*gg,max_extra)+1):
                    self.operations+=1
                    if self.operations>2000000:raise _Skip('细判组合过多')
                    a=keyx+extra*5
                    div=20*max(self.b,1)
                    target=(10*w-a)*100000*div+20*b*10000*self.w-value*div*self.w
                    low=max(keyy,(target-div*self.w)//(10000*self.w)+1)
                    high=min(target//(10000*self.w),20*b)
                    for d in range(low+(keyy-low)%5,high+1,5):
                        self.operations+=min(u-marked,self.p,self.capacity[n])+1
                        if self.operations>2000000:raise _Skip('绝赞候选过多')
                        for k in range(min(u-marked,self.p,self.capacity[n])+1):
                            pen=(d-keyy)//5-k
                            if not 0<=pen<=ex['P2'] or not 0<=p+k-pen<=ex['P1']:continue
                            self.operations+=min(extra//3,ex['G3'])+1
                            if self.operations>2000000:raise _Skip('绝赞候选过多')
                            for g3 in range(extra%2,min(extra//3,ex['G3'])+1,2):
                                g2=(extra-3*g3)//2
                                if g2>ex['G2'] or not 0<=gg-g3-g2<=ex['G1']:continue
                                yield (z,key,k,pen,g2,g3,a,d)

    def _edge(self,i,j,before,after):
        pi,pj=self.prefix[i],self.prefix[j]
        z,v,k,h,u,t=before[:6]
        zz,vv,kk,hh,uu,tt=after[:6]
        if z!=zz or kk<k or hh<h or uu<u or tt<t:return False
        delta=tuple(b-a for a,b in zip(v,vv))
        if any(x<0 for x in delta):return False
        bg=sum(q*add for q,add in zip(delta,self.bg))
        marked=sum(q*add for q,add in zip(delta,self.is_break))
        return (kk-k<=self.capacity[j]-self.capacity[i] and kk-k+marked<=pj[6]-pi[6] and hh-h<=pj[4]-pi[4]+kk-k
                and uu-u+tt-t<=pj[5]-pi[5]+bg)

    def _cut(self,a):
        t=(a['t']+a.get('until',a['t']))*.5
        if any(s['observed_window'][0]-.035<=t<=s['observed_window'][1]+.035 for s in self.steps):
            return None,'counter_transition'
        pos=sum(s['at']<t for s in self.steps)
        # Candidate progress follows chart judgement order within a small
        # lag window. A cut is a conditional estimate, never a time label.
        lower,upper=_counter_bounds(self.points,self.board,t)
        lo=max(lower,bisect.bisect_left(self.clock,t-.36))
        hi=min(upper,bisect.bisect_right(self.clock,t+.19))
        matches={}
        for n in range(lo,hi+1):
            fits=set(self._fit(n,pos,a['value']))
            if len(fits)>4096:raise _Skip('单个检查点可行状态过多')
            if fits:matches[n]=fits
            if len(matches)>1:break
        if not matches:return None,'no_fit'
        if len(matches)!=1:return None,'multiple_counts'
        n,fits=next(iter(matches.items()))
        return dict(t=t,index=n,pos=pos,states=fits,reading=a['value']),''

    def solve(self,trace,window,actual):
        start,end=window
        def endpoint(t,n,pos,value):
            return dict(t=t,index=n,pos=pos,reading=value,states=set(self._fit(n,pos,value)))
        head=endpoint(start,0,0,0)
        tail=endpoint(end,len(self.rows),len(self.slots),round(actual*10000))
        # The ending is the full result table, not another free checkpoint.
        tail['states']={s for s in tail['states'] if s[2]==self.p and
            (s[3],s[4],s[5])==tuple(self.board['examples'][s[0]][k]for k in ('P2','G2','G3'))}
        if len(trace)>500:raise _Skip('检查点过多，保留逐段读数')
        cuts=[head]
        skips=Counter()
        for a in trace:
            if a['t']==start or a['t']==end:continue
            cut,reason=self._cut(a)
            if cut is None:
                skips[reason]+=1
                continue
            cuts.append(cut)
        cuts.append(tail)
        for left,right in zip(cuts,cuts[1:]):
            i,j=left['index'],right['index']
            if i>j:raise _Skip('进度与读数次序相反')
            reach={k:self._range(left['pos'],right['pos'],{k}) for k in {s[1] for s in left['states']}}
            valid=set()
            edges=defaultdict(set)
            for a in left['states']:
                self.operations+=len(right['states'])
                if self.operations>2000000:raise _Skip('核分路径过多')
                for b in right['states']:
                    if (b[1] in reach[a[1]] and self._edge(i,j,a,b)
                            and self._distinct(left,right,a[1],b[1],b[2]-a[2]) is not None):
                        valid.add(b)
                        edges[b].add(a)
            if not valid:raise _Skip('中途读数无法与前后累计值同时相符')
            right.update(states=valid,previous=edges)
        allowed=defaultdict(set)
        for m in reversed(range(1,len(cuts))):
            left,right=cuts[m-1:m+1]
            left['states']={s for b in right['states']for s in right['previous'][b]}
            pairs={(a[1],b[1],b[2]-a[2]) for b in right['states']for a in right['previous'][b]}
            for v,vv,reserved in pairs:
                for t,ids in self._distinct(left,right,v,vv,reserved).items():
                    allowed[t].update(ids)
        anchors=[]
        for point in cuts:
            n=point['index']
            w,b,x,y,p,g,u=self.prefix[n]
            progress=100*w/self.w+b/max(self.b,1)
            def bounds(vals):return [min(vals),max(vals)]
            states=point['states']
            lo=sum(row['loss'][0] for row in self.rows[:n])
            hi=sum(row['loss'][1] for row in self.rows[:n])
            score=point['reading']/10000
            anchors.append(dict(t=round(point['t'],6),through=n,score=score,
                visual_prediction=[round(progress-hi,7),round(progress-lo,7)],
                visual_minus_screen=[round(progress-hi-score,7),round(progress-lo-score,7)],
                perfect_progress=round(progress,7),loss=round(progress-point['reading']/10000,7),
                counter_deficit=point['pos'],break_perfect_deficit=bounds([r[2] for r in states]),
                loss_units=[list(v) for v in sorted({(r[6],r[7]) for r in states})],alternatives=len(states)))
        # Coalesce identical grade increments. A cumulative count is never
        # evidence of the order or key of simultaneous judgements.
        by_step=defaultdict(set)
        for j,s in enumerate(self.steps):by_step[id(s)].update(allowed[j])
        for s in self.steps:
            ids=by_step[id(s)]
            s['possible_types']=sorted({self.kind[i] for i in ids})
            s['review_ids']=[i for i in s['note_ids'] if i in ids]
        return dict(status='conditional',anchors=anchors,excluded=dict(skips),
                    basis='以已识别掉分、谱面判定顺序及计数时间窗为前提，仅推算分段类型和数量',
                    allocations=len(self.slots),note_edits=0)


def join(info,rows,points,steps,board,trace,window,actual):
    try:
        _verify(board,points,steps,rows)
        return _Ledger(info,rows,points,steps,board).solve(trace,window,actual)
    except _Skip as exc:
        return dict(status='inconclusive',reason=str(exc),note_edits=0)

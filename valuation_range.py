import math

class EvidenceBounds:
    """Carry a certified bound forward only while the observations supporting it survive."""
    def __init__(self):
        self.proof=None;self.bounds=None

    def update(self,session,bounds):
        facts=frozenset((s['scope'],s['kind'],s['value'],s.get('upper')) for s in session.stats.values())
        marks=frozenset((m['x'],m['y'],k,m[k]) for m in session.marks for k in ('w','h','q','cat','id') if m.get(k))
        marks=marks | {(m['x'],m['y'],'anchor',True) for m in session.marks}
        proof=(session.rows,facts,marks)
        if self.proof:
            rows,old_facts,old_marks=self.proof
            if rows!=session.rows or not old_facts<=facts or not old_marks<=marks:self.bounds=None
        self.proof=proof
        if bounds and self.bounds:
            lo,hi=max(bounds[0],self.bounds[0]),min(bounds[1],self.bounds[1])
            self.bounds=(lo,hi) if lo<=hi else tuple(bounds)
        elif bounds:self.bounds=tuple(bounds)
        return self.bounds

def valuation_range(amounts,bounds,factor=1.):
    if bounds and bounds[0]==bounds[1]:return ('线索确定',*bounds)
    values=sorted(amounts)
    if len(values)>=4 and values[0]<values[-1]:
        lo=math.floor(values[int((len(values)-1)*.10)]*factor/50)*50
        hi=math.ceil(values[math.ceil((len(values)-1)*.90)]*factor/50)*50
        if bounds:lo,hi=max(lo,bounds[0]),min(hi,bounds[1])
        if lo<hi:return ('预计总值',lo,hi)
    if bounds:return ('线索范围',*bounds)
    return None

def own_early_advice(turn,fee,entry,wallet,decision,amounts,profile):
    from auction_policy import price_grid
    if turn<=1:return '首轮不可抢拍'
    if not fee or entry is None or wallet is None:return '等待读取抢拍费用与余额'
    start,_=price_grid({},entry)
    if min(wallet,decision['cap'])<fee+start:return '保留预算 · 首口与费用超出可用额度'
    if len(amounts)<4 or not profile:return f'继续收集线索 · 抢拍费 {fee:,}'
    # A heuristic for the value of additional information, using only our own
    # unlocks and price uncertainty. It is not a predicted auction profit.
    spread=sum(abs(v-decision['fair']) for v in amounts)/len(amounts)
    premium=spread*(profile['exclusive']-profile['wait'])
    act='建议抢拍' if premium>fee and min(amounts)>start+fee else '建议继续收集线索'
    return f'{act} · 抢拍费 {fee:,} · 首口 {start:,}'

def layout_prices(boxes,marks,stats,items,entry,power):
    """Resample prices without changing a solved layout or any disclosed statistic."""
    from collections import defaultdict
    from random import Random
    from advice import filter_scope
    from room_priors import reweight_prices
    if not boxes:return []
    by_id={a['id']:a for a in items}
    # A named witness can supply a hard constraint. Keep its price for every
    # potential witness; dimensions, ID reveals and all group totals survive.
    scopes={s['scope'] for s in stats if s['kind'] in ('总价','每格均价','单件均价')}
    witnesses={int(s['value']) for s in stats if s['kind'] in ('最高品质单价','占格最多单价')}
    pool=defaultdict(list)
    for a in items:pool[a['q'],a['cat'],a['w'],a['h']].append(a['price'])
    rng=Random(1927);draws=[]
    for box in boxes:
        values=[0]*64
        for iid,k in box:
            a=by_id[iid];price=a['price']
            if (k>=0 and marks[k].get('id')) or price in witnesses or any(filter_scope(a,scope) for scope in scopes):
                values=[v+price for v in values]
            else:
                prices=pool[a['q'],a['cat'],a['w'],a['h']]
                sampled=rng.choices(prices,weights=[v**(-power) for v in prices],k=len(values))
                values=[v+n for v,n in zip(values,sampled)]
        draws.extend(values)
    return reweight_prices(draws,entry)
def unresolved_prices(items,marks,stats,targets,domains,candidates,rows,power):
    """Sample grade-count forecasts, unknown items and prices for a provisional lot."""
    from random import Random
    from collections import Counter
    from bisect import bisect_left
    from itertools import accumulate
    from advice import filter_scope
    from arithmetic import fits_counts
    if not targets:return []
    rng=Random(1889)
    pools={};cdfs={}
    for i,m in enumerate(marks):
        allowed=set(candidates[i]) if i in candidates else None
        pools[i]=[a for a in items if (allowed is None or a['id'] in allowed)
                  and (not m['id'] or m['id']==a['id']) and (not m['q'] or m['q']==a['q'])
                  and (not m['cat'] or m['cat']==a['cat']) and (not m['w'] or (m['w'],m['h'])==(a['w'],a['h']))]
    pools[-1]=items
    for i,pool in pools.items():
        for q in 'CBASZ':
            choices=[a for a in pool if a['q']==q]
            if choices:cdfs[i,q]=choices,list(accumulate(a['price']**(-power) for a in choices))
    order=sorted(range(len(marks)),key=lambda i:len(pools[i]))
    prices=[s for s in stats if s['kind'] in ('总价','单件均价','每格均价')]
    cells=[s for s in stats if s['kind'] in ('件数','占格')]
    draws=[];weights=[]
    matches={s['scope']:{a['id'] for a in items if filter_scope(a,s['scope'])} for s in prices+cells}
    for target in targets:
        left=Counter(target);lot=[]
        for i in order+[-1]*(sum(target.values())-len(marks)):
            grades=[q for q in left if left[q]>0 and (i,q) in cdfs]
            if not grades:break
            q=rng.choices(grades,weights=[left[v] for v in grades])[0]
            choices,cdf=cdfs[i,q]
            lot.append(choices[bisect_left(cdf,rng.random()*cdf[-1])]);left[q]-=1
        if any(left.values()) or len(lot)<len(marks):continue
        if domains.get('restricted') and not fits_counts(lot,domains['groups']):continue
        area=sum(a['w']*a['h'] for a in lot)
        if area>12*rows:continue
        by_scope={scope:[a for a in lot if a['id'] in ids] for scope,ids in matches.items()}
        if any(len(by_scope[s['scope']]) not in domains['groups'][s['scope']]
               for s in prices if s['scope'] in domains['groups']):continue
        # Area/count mismatches reduce the influence of a provisional sample.
        # The exact geometry solver supplies the separately displayed hard limits.
        penalty=0.
        for s in cells:
            group=by_scope[s['scope']]
            value=len(group) if s['kind']=='件数' else sum(a['w']*a['h'] for a in group)
            penalty+=abs(value-int(s['value']))/(1 if s['kind']=='件数' else 2)
        total=sum(a['price'] for a in lot);covered=set()
        for s in sorted(prices,key=lambda s:s['kind']!='总价'):
            scope=s['scope'];subset=matches[scope]
            if covered & subset:continue
            group=by_scope[scope];opts=domains['groups'].get(scope,{})
            if len(group) not in opts:
                penalty+=3;continue
            lo,hi=opts[len(group)]
            current=sum(a['price'] for a in group)
            if s['kind']=='每格均价':
                area=sum(a['w']*a['h'] for a in group)
                if not area:penalty+=3;continue
                lo=max(lo,(float(s['value'])-.005)*area)
                hi=min(hi,(float(s.get('upper',s['value']))+.005)*area)
                if lo>hi:penalty+=3;continue
            total+=max(lo,min(hi,current))-current
            covered.update(subset)
        low,high=domains['limits']
        draws.append(max(low,min(high,round(total/50)*50)));weights.append(math.exp(-min(40,penalty)))
    if len(draws)<12:return []
    return sorted(rng.choices(draws,weights=weights,k=160))

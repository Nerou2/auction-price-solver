"""Room priors conditioned on visible rarity, shape, count and area evidence."""
from collections import Counter
from math import comb
import numpy as np
from functools import lru_cache
from clue_rules import GRADES,personal_price,reveals_more,rule
from advice import filter_scope,known_metric
from room_priors import VALUE_BANDS,prior_samples


def typical_groups(items,marks,domains,targets,power):
    """Intersect arithmetic candidates with the middle 80% of the count forecast."""
    totals=Counter(sum(row.values()) for row in targets)
    grade_counts={q:Counter(row[q] for row in targets) for q in GRADES}
    grade_mass={q:sum(n*w for n,w in hist.items()) for q,hist in grade_counts.items()}
    weights={q:sum(a['price']**-power for a in items if a['q']==q) for q in GRADES}
    id_weights=[grade_mass[a['q']]*a['price']**-power/weights[a['q']] for a in items]
    mass=sum(id_weights)
    by_id={a['id']:a for a in items}
    result={}
    for scope,options in domains.items():
        values=sorted(options)
        if len(values)==1:
            result[scope]=values
            continue
        if scope=='全部' or scope in GRADES:
            hist=totals if scope=='全部' else grade_counts[scope]
            probability=np.array([hist[v] for v in values],float)
        else:
            p=sum(w for a,w in zip(items,id_weights) if filter_scope(a,scope))/mass
            known=[]
            for m in marks:
                if m.get('id') in by_id:known.append(filter_scope(by_id[m['id']],scope))
                elif scope.endswith('格'):
                    if m['w'] and m['h']:known.append(scope==f"{m['w']*m['h']}格")
                elif m['cat']:known.append(m['cat']==scope)
            hits=sum(known)
            probability=np.zeros(len(values))
            for total,freq in totals.items():
                unknown=total-len(known)
                for i,n in enumerate(values):
                    k=n-hits
                    if 0<=k<=unknown:
                        probability[i]+=freq*comb(unknown,k)*p**k*(1-p)**(unknown-k)
        cumulative=probability.cumsum()
        if cumulative[-1]>0:
            lo,hi=np.searchsorted(cumulative,cumulative[-1]*np.array([.1,.9]))
            values=values[lo:hi+1]
        result[scope]=values
    return result

def predict(items,marks,stats,quick,rows,entry,observed=None,newrich_power=.5):
    if not quick:return None
    rng=np.random.default_rng(613)
    last=max((m['y']+max(1,m['h'])-1 for m in marks),default=0)
    areas=[max(1,m['w']*m['h']) for m in marks]
    cap=12*rows
    counts=[n for n in quick['counts'] if n>=len(marks) and sum(areas)+n-len(marks)<=cap]
    if not counts:return None
    room_mix={0:[.38,.32,.23,.07],50000:[.28,.29,.28,.15],100000:[.19,.25,.32,.24]}.get(entry,[.28,.29,.28,.15])
    for q,(sample_size,share) in (observed or {}).items():
        j='CBAS'.index(q)
        room_mix[j]=(16*room_mix[j]+sample_size*share)/(16+sample_size)
    # Unknown outlines can be more than one cell. Use the cheapest possible
    # occupancy for feasibility, and shape/category compatibility for grade minima.
    ids={a['id']:a for a in items}
    fixed={q:0 for q in GRADES}
    for m in marks:
        q=m.get('q') or ids.get(m.get('id'),{}).get('q')
        if not q:
            choices={a['q'] for a in items if (not m['w'] or (a['w'],a['h'])==(m['w'],m['h'])) and
                     (not m['cat'] or a['cat']==m['cat'])}
            if len(choices)==1:q=next(iter(choices))
        if q:fixed[q]+=1
    options={q:[n for n in quick['groups'][q] if n>=fixed[q]] for q in GRADES}
    order='ZSABC'
    @lru_cache(None)
    def possible(pos):
        if pos==len(order):return {0}
        return {n+v for n in options[order[pos]] for v in possible(pos+1) if n+v<=cap}
    ns=np.array([n for n in counts if n in possible(0)])
    if not len(ns):return None
    bank=prior_samples()[entry] if entry in VALUE_BANDS else None
    if bank is not None:
        heights=bank[bank[:,0]==rows]
        if len(heights):bank=heights
        bank_counts=bank[:,1:6].sum(axis=1)
        if not marks and not stats:
            mask=np.isin(bank_counts,ns)
            for q in GRADES:mask &= np.isin(bank[:,1+GRADES.index(q)],options[q])
            compatible=bank[mask]
            if len(compatible):
                picked=compatible[rng.choice(len(compatible),160)]
                def band(x):return np.quantile(x,[.1,.5,.9],method='nearest').tolist()
                return dict(grades={q:band(picked[:,1+GRADES.index(q)]) for q in GRADES},
                            total=band(picked[:,1:6].sum(axis=1)),
                            targets=[dict(zip(GRADES,map(int,r[1:6]))) for r in picked],
                            values=sorted(picked[:,-1].tolist()),last_row=last,rows=rows)
        # Condition the fit inventories on feasible lot size. Positive tails
        # let a confirmed unusual grade count override the typical room range.
        distance=np.abs(ns[:,None]-bank_counts)
        counts_prior=np.exp(-.5*(distance/2.5)**2).mean(axis=1)+.02*np.exp(-distance.min(axis=1)/4.)
        grade_prior={}
        for q in 'SZ':
            sizes=bank[:,1+GRADES.index(q)]
            support=np.unique(sizes)
            width=1.2 if q=='S' else .5
            kernel=np.exp(-.5*((np.arange(cap+1)[:,None]-support)/width)**2)
            for n,dist in zip(ns,distance):
                near=np.exp(-.5*((dist**2-dist.min()**2)/3.5**2))
                freq=np.bincount(sizes,weights=near)[support]/near.sum()
                grade_prior[n,q]=.003+kernel@freq
    recent_rows=np.arange(max(1,last,rows-4),rows+1)
    grade_prices={}
    for q in GRADES:
        p=np.array([a['price'] for a in items if a['q']==q],dtype=float)
        exponent=.35 if entry==100000 else newrich_power if entry==50000 else .5
        grade_prices[q]=np.average(p,weights=p**(-exponent))
    by_grade=dict(zip('CBAS',room_mix));samples=[];values=[]
    known_total={q:next((s for s in stats if s['scope']==q and s['kind']=='总价' and 'upper' not in s),None) for q in GRADES}
    for _ in range(160):
        height=rng.choice(recent_rows)
        mean=2.85*height
        log_weight=-.5*((ns-mean)/max(3.,height*.57))**2
        w=np.exp(log_weight-log_weight.max())
        if bank is not None:w=counts_prior
        n=int(rng.choice(ns,p=w/w.sum()));left=n
        row={}
        for idx,q in enumerate(order):
            allowed=np.array([k for k in options[q] if left-k in possible(idx+1)])
            if len(allowed)==1:chosen=int(allowed[0])
            else:
                if q=='Z':
                    rate={0:.18,50000:.5,100000:1.35}.get(entry,.7)
                    target=fixed[q]+max(0.,rate-fixed[q]);sigma=.68 if entry!=100000 else 1.
                else:
                    target=left*by_grade[q]/sum(by_grade[x] for x in order[idx:])
                    sigma=max(.8,(target*(1-target/max(left,1)))**.5)
                z=-.5*((allowed-target)/sigma)**2
                if q=='Z':z-=4*np.maximum(0,allowed-({0:1,50000:1,100000:3}.get(entry,3)))
                p=np.exp(z-z.max())
                if bank is not None and q in 'SZ':
                    p=grade_prior[n,q][allowed]
                    if q=='Z' and np.any(allowed<=({50000:1,100000:3}[entry])):
                        p=p*np.where(allowed<=({50000:1,100000:3}[entry]),1.,.005)
                chosen=int(rng.choice(allowed,p=p/p.sum()))
            row[q]=chosen;left-=chosen
        samples.append(row)
        raw=round(sum(float(known_total[q]['value']) if known_total[q] else row[q]*grade_prices[q] for q in GRADES)/50)*50
        lo,hi=quick['limits']
        values.append(max(lo,min(hi,raw)))
    def interval(q):
        data=[s[q] for s in samples] if q!='全部' else [sum(s.values()) for s in samples]
        return [int(np.quantile(data,v,method='nearest')) for v in (.1,.5,.9)]
    return dict(grades={q:interval(q) for q in GRADES},total=interval('全部'),targets=samples,
                values=sorted(values),last_row=last,rows=rows)

def clue_priority(offers,clues,stars,stats,marks,forecast,wallet=None):
    return fallback_offers(offers,clues,stars,stats,marks,forecast,wallet)[0]


def fallback_offers(offers,clues,stars,stats,marks,forecast,wallet=None,personal=False):
    if personal:
        price=personal_price(offers)
        offers=[dict(o,cost=price) for o in offers]
    ranked=[]
    for o in offers:
        cid=o.get('id')
        if cid not in clues or o.get('obtained') or o.get('won') or o.get('locked'):continue
        effect=rule(clues[cid]);scope=effect.scope;kind=effect.measure
        label='重要';score=2;reason='补充轮廓或品质'
        if kind in ('总价','单价','单件均价','每格均价'):
            label='关键';score=4;reason='直接约束候选价格'
            if scope=='C':
                label='补充';score=1;reason='低价组的金额补充'
        elif kind=='件数':
            label='关键' if scope in ('全部','S','Z') else '重要';score=4 if label=='关键' else 3;reason='收窄件数范围'
        elif 'id' in effect.fields or effect.select=='最高价值':
            label='关键';score=4;reason='锁定单价或最高价值藏品'
        elif kind=='占格' or 'q' in effect.fields:
            score=3;reason='校正品质或数量预测'
        elif effect.take and effect.take<=2:label='补充';score=1
        scope_count=next((int(s['value']) for s in stats if s['scope']==scope and s['kind']=='件数'),None)
        if scope!='C' and kind in ('总价','单件均价','每格均价') and scope_count:score+=1;reason='可与已知件数或占格核对价格'
        if scope_count==0 or (kind and not effect.select and known_metric(scope,kind,stats)):
            label='已知';score=0;reason='现有线索已经覆盖'
        count=effect.take or scope_count
        if count is not None and scope_count is not None:count=min(count,scope_count)
        fields='和'.join({'q':'品质','shape':'轮廓','cat':'品类','id':'完整信息'}[f] for f in effect.fields)
        if 'id' in effect.fields:fields='完整信息'
        if effect.take and fields and score:reason=f'揭示{count}件的{fields}'
        ranked.append(dict(score=score,offer=o,label=label,reason=reason,count=count,stars=stars.get(cid,0),
                           family=(effect.scope,effect.select,effect.fields,effect.measure,effect.categories)))
    if not ranked:return '等待可购线索',[]
    def dominates(a,b):
        ac,bc=a['offer'].get('cost'),b['offer'].get('cost')
        if personal and reveals_more(rule(clues[a['offer']['id']]),rule(clues[b['offer']['id']])):
            return True
        if a['family']!=b['family'] or ac is None or bc is None:return False
        an,bn=a['count'],b['count']
        if an is None or bn is None:return an==bn and ac<bc
        return ac<=bc and an>=bn and (ac<bc or an>bn)
    rows=[]
    def priority(v):
        o=v['offer'];cost=o.get('cost')
        over=wallet is not None and cost is not None and cost>wallet
        includes=sum(dominates(v,b) for b in ranked if b['score']==v['score'])
        return over,-v['score'],-includes,cost if cost is not None else float('inf'),o['slot']
    for v in sorted(ranked,key=priority):
        o=v['offer'];cost=o.get('cost')
        known=v['score']==0
        status='已覆盖' if known else '等报价' if cost is None else '余额不足' if wallet is not None and cost>wallet else '参考'
        if not personal and o.get('who')==1:status='领先'
        evaluated=o.get('bid') if status=='领先' else cost
        rows.append(dict(slot=o['slot'],clue=o['id'],next=cost,cap=0 if known else None,
                         net=-evaluated if known and evaluated is not None else None,status=status))
    lead=next((q for q in rows if q['status']=='领先'),None)
    if lead:return f"保持 {lead['slot']} 号领先",rows
    best=rows[0]
    if personal and price is None:return '等待读取本轮统一售价',rows
    if best['status']=='余额不足':return '余额不足 · 跳过',rows
    if best['status']=='已覆盖':return '线索已知 · 跳过',rows
    price=best['next']
    return f'优先 {best["slot"]} 号 · {short_clue(clues[best["clue"]])} · '+(f'{price:,} 币' if price is not None else '价格待识别'),rows

def short_clue(text):
    effect=rule(text)
    scope='全箱' if effect.scope=='全部' else effect.scope+'级' if effect.scope in tuple(GRADES) else effect.scope
    if effect.measure:return (effect.select or scope)+effect.measure
    fields='完整信息' if 'id' in effect.fields else '、'.join({'shape':'轮廓','q':'品质','cat':'品类'}[f] for f in effect.fields)
    target=effect.select or (f'随机{effect.categories}类' if effect.categories else f'随机{effect.take}件' if effect.take else scope)
    return target+' '+fields

from collections import Counter,defaultdict
from statistics import median
import random
import re
import numpy as np
from auction_policy import price_grid
from clue_rules import rule,novelty
from role_strategy import information

GRADES='CBASZ'
CATS=['战术装备','工业物资','珠宝饰品','音像文件','收藏纪念','日用服饰']
def scope_of(t):
    t=t.replace('服饰日用','日用服饰')
    for c in CATS:
        if c in t:return c
    m=re.search(r'([CBASZ])级',t)
    if m:return m[1]
    m=re.search(r'恰好为(\d+)格',t)
    return m[1]+'格' if m else '全部'
def metric(t):
    for word,kind in [('总数量','件数'),('总占格','占格'),('总价值','总价'),('平均单件','单件均价'),('每格','每格均价')]:
        if word in t:return kind
    return ''
def filter_scope(a,s):
    return s=='全部' or a['q']==s or a['cat']==s or str(a['w']*a['h'])+'格'==s
def known_metric(scope,kind,stats):
    kinds={s['kind'] for s in stats if s['scope']==scope and 'upper' not in s}
    return kind in kinds or (kind in ('总价','单件均价','件数') and len(kinds&{'件数','总价','单件均价'})>=2)

def observation(box,marks,text,rng):
    scope=scope_of(text);rows=[(a,k) for a,k in box if filter_scope(a,scope)];kind=metric(text)
    effects=rule(text)
    if effects.categories:
        chosen=rng.sample(CATS,effects.categories)
        rows=[(a,k) for a,k in box if a['cat'] in chosen]
    if kind:
        total=sum(a['price'] for a,k in rows);area=sum(a['w']*a['h'] for a,k in rows)
        return (len(rows) if kind=='件数' else area if kind=='占格' else total if kind=='总价' else round(total/max(1,area if kind=='每格均价' else len(rows)),2))
    if '本场藏品的最高品质' in text:return max((GRADES.index(a['q']) for a,k in rows),default=-1)
    if '最高价值' in text or '最高品质' in text or '占格最多' in text:
        key=(lambda a:a['price']) if '最高价值' in text else (lambda a:GRADES.index(a['q'])) if '最高品质' in text else (lambda a:a['w']*a['h'])
        top=max((key(a) for a,k in rows),default=None);rows=[p for p in rows if key(p[0])==top]
    n=re.search(r'随机(?:显示)?(\d+)件',text)
    if n:rows=rng.sample(rows,min(len(rows),int(n[1])))
    def reveal(a,k):
        known=marks[k] if k>=0 else {}
        features=[]
        if 'id' in effects.fields and not known.get('id'):features.append(a['id'])
        if effects.measure=='单价':features.append(a['price'])
        if effects.measure=='单件占格':features.append(a['w']*a['h'])
        if 'shape' in effects.fields:
            if not known.get('w'):features.append(a['w']*10+a['h'])
        attributes=text.split('藏品')[-1]
        if 'q' in effects.fields and not known.get('q'):features.append(a['q'])
        if 'cat' in effects.fields and not known.get('cat'):features.append(a['cat'])
        return str((k if features and k>=0 else -1,features)) if features else ''
    return tuple(sorted(reveal(a,k) for a,k in rows))

def rank_offers(offers,boxes,atlas,marks,stats,skill,stage,clues,turn=0):
    if not offers:return '等候选线索'
    if stage=='线索购买' and all(o.get('locked') or o['obtained'] for o in offers):return '本轮购买已完成'
    lead=next((o for o in offers if o['who']==1),None)
    if stage=='线索拍卖' and lead:return f'保持第 {lead["slot"]} 条领先，等待被超价再评估'
    if len({tuple(sorted(board)) for board in boxes})<3:
        total=next((int(s['value']) for s in stats if s['scope']=='全部' and s['kind']=='件数'),None)
        if stage=='线索购买' and (total is None or total>len(marks)):
            available=[o for o in offers if o['id'] in clues and o['cost'] is not None and not o.get('locked') and not o['obtained']
                       and information(skill,turn,clues[o['id']],marks,stats)>0]
            # Explore unobserved contents when there is too little data to price information gain.
            def coverage(o):
                return information(skill,turn,clues[o['id']],marks,stats)
            if available:
                o=max(available,key=lambda o:(coverage(o),-o['cost']))
                return f'探查优先第 {o["slot"]} 条 · {o["cost"]:,}（已见样本少）'
        return '可行场景不足，暂不建议为线索加价'
    worlds=[[(atlas[id],k) for id,k in b] for b in boxes];values=np.array([sum(a['price'] for a,k in b) for b in worlds],float)
    # Equal-weight representative feasible boxes. Loss is absolute valuation error in coins.
    base=float(np.abs(values-np.median(values)).mean());ranks=[]
    for o in offers:
        if o['obtained'] or o.get('locked') or o['id'] is None or o['cost'] is None:continue
        text=clues[o['id']];scope=scope_of(text);kind=metric(text);gain=0.
        bonus=skill==6 and stage=='线索拍卖'
        if bonus or not (kind and known_metric(scope,kind,stats)):
            rng=random.Random(29+o['id']);groups=defaultdict(Counter)
            for j,w in enumerate(worlds):
                for rep in range(24):
                    clue=observation(w,marks,text,rng)
                    if bonus:clue=(clue,observation(w,marks,'随机显示2件藏品的完整信息。',rng))
                    groups[clue][j]+=1
            # Unseen observations retain a prior component; random draws do not certify the box.
            residual=0.;ns=len(values)
            ordered=np.argsort(values);sorted_v=values[ordered]
            random_clue='随机' in text or bonus
            for c in groups.values():
                counts=np.array([c[i] for i in range(ns)],float)
                mass=counts.sum();weights=counts+(min(12,mass)*.65/ns if random_clue else 0.)
                cumulative=np.cumsum(weights[ordered]);middle=sorted_v[np.searchsorted(cumulative,cumulative[-1]/2)]
                residual+=mass*float(np.average(np.abs(values-middle),weights=weights))
            gain=max(0.,base-residual/(ns*24))
        ranks.append((gain-o['cost'],o,gain))
    if not ranks:return '候选或费用尚未读全，等待画面'
    ranks.sort(key=lambda a:(a[0],-a[1]['cost']),reverse=True)
    score,o,gain=ranks[0]
    if score<=0:return '建议跳过：可比较的线索净信息收益均不为正'
    short=clues[o['id']].replace('随机显示','随机').replace('藏品的','').replace('为{0}','').strip('。')
    competition=f'，{o["who"]}P 正领拍' if o['who']>1 else ''
    return f'选第 {o["slot"]} 条「{short}」· {o["cost"]:,} 币{competition}'+('（已读候选中）' if len(ranks)<len(offers) else '')

def public_views(marks,stats,public_marks,roles,turn,agent_skills):
    views=[]
    shared=[dict(s) for s in stats if s['owner']=='公共']
    for seat,role in enumerate(roles[1:],2):
        skill=agent_skills.get(role);visible={tuple((m['x'],m['y'])):dict(m) for m in public_marks}
        evidence=list(shared);notes=[]
        for m in marks:
            low=skill==2 and m['q'] in list('CBA')[:min(3,turn)]
            collect=skill==3 and m['cat']=='收藏纪念'
            both=skill==12 and m['cat'] in ('珠宝饰品','收藏纪念')
            dims=low or (collect and turn>=2) or both
            qual=low or (collect and turn>=3) or (skill==8 and turn>=4)
            cat=collect and turn>=2
            if not (dims and m['w'] or qual and m['q'] or cat):continue
            key=m['x'],m['y']
            row=visible.setdefault(key,dict(x=m['x'],y=m['y'],w=0,h=0,q='',cat='',id=0,owner='公共'))
            if dims and m['w']:row.update(w=m['w'],h=m['h'])
            if qual and m['q']:row['q']=m['q']
            if cat:row['cat']=m['cat']
        guaranteed=('Z','件数') if skill==10 else ('收藏纪念','件数') if skill==3 else None
        if guaranteed:
            match=next((s for s in stats if (s['scope'],s['kind'])==guaranteed),None)
            if match and match not in evidence:evidence.append(match)
            elif not match:notes.append('技能数值未知')
        if skill in (1,4,5,6,7,9,11):notes.append('随机或私有结果未知')
        if not skill:notes.append('角色待识别')
        views.append((seat,role,list(visible.values()),evidence,'，'.join(notes)))
    return views

def project_purchase(marks,stats,view,facts,text):
    scope=scope_of(text);kind=metric(text)
    if kind:
        same=next((s for s in stats if s['scope']==scope and s['kind']==kind),None)
        if same and not any(s['scope']==scope and s['kind']==kind for s in facts):facts.append(dict(same))
    if '随机' in text or '最高' in text:return
    indexed={(m['x'],m['y']):m for m in view}
    for m in marks:
        if scope!='全部' and scope not in (m['q'],m['cat']):continue
        if '轮廓' not in text and '品质' not in text:return
        if ('轮廓' not in text or not m['w']) and ('品质' not in text or not m['q']):continue
        row=indexed.get((m['x'],m['y']))
        if row is None:
            row=dict(x=m['x'],y=m['y'],w=0,h=0,q='',cat='',id=0,owner='公共')
            indexed[m['x'],m['y']]=row;view.append(row)
        if '轮廓' in text:row.update(w=m['w'],h=m['h'])
        if '品质' in text:row['q']=m['q']
        if scope in CATS:row['cat']=scope

def rival_estimate(boxes,atlas,marks,purchases,skill,turn):
    if len(boxes)<3:return None
    worlds=[[(atlas[id],k) for id,k in b] for b in boxes]
    totals=[sum(a['price'] for a,k in w) for w in worlds]
    if not purchases and not skill:return (int(median(totals)),None)
    rng=random.Random(499);groups=defaultdict(list)
    for i,w in enumerate(worlds):
        for j in range(12):
            extra=[]
            if skill==5 or skill==1:
                for cat in rng.sample(CATS,min(turn,3 if skill==5 else 2)):
                    extra.append(observation(w,marks,'显示'+cat+'类藏品的'+('轮廓与品质' if skill==5 else '品质和品类'),rng))
            if skill==10:extra.append(sum(a['q']=='Z' for a,k in w))
            if skill==3:extra.append(sum(a['cat']=='收藏纪念' for a,k in w))
            if skill==8 and turn>=4:extra.append(tuple(sorted(a['q'] for a,k in w)))
            if skill==2:extra.append(tuple(sorted((a['w'],a['h'],a['q']) for a,k in w if a['q'] in GRADES[:min(turn,3)])))
            if skill==12:extra.append(tuple(sorted((a['w'],a['h']) for a,k in w if a['cat'] in ('珠宝饰品','收藏纪念'))))
            for text in purchases:
                extra.append(observation(w,marks,text,rng))
                if skill==6:extra.append(observation(w,marks,'随机显示2件藏品的完整信息。',rng))
            groups[str(extra)].append(totals[i])
    medians=[median(v) for v in groups.values() for _ in v]
    lo,hi=np.percentile(medians,[15,85]);return (int(median(medians)),(int(lo),int(hi)) if hi-lo>=50 else None)

def quote_tick(amount, up=False, grid=(100_000,500_000)):
    opening, step = grid
    offset = max(0, int(amount) - opening)
    return opening + ((offset + (step - 1 if up else 0)) // step) * step

def nearest_tick(amount,grid=(100_000,500_000)):
    low = quote_tick(amount,grid=grid)
    high = quote_tick(amount,up=True,grid=grid)
    return low if amount - low <= high - amount else high

def bid_band(f,limits,amounts,reference,spent,wallet,entry,grouped=None,price_evidence=False,style='一般'):
    if limits and limits[0] == limits[1]:
        expected = lo = hi = limits[0]
        basis = '线索确定'
    elif amounts:
        values = sorted(amounts)
        expected = round(sum(values) / len(values))
        lo = values[(len(values)-1)//4]
        hi = values[(3*(len(values)-1)+3)//4]
        basis = '盘面情景'
    elif grouped is not None:
        expected = lo = hi = grouped
        basis = '图鉴分组估算'
    elif reference:
        lo,hi = reference
        expected = (lo+hi)//2
        basis = '游戏参考暂估'
    else:
        return None
    if reference and not price_evidence and basis not in ('线索确定','游戏参考暂估') and expected<reference[0] and (not limits or reference[0]<=limits[1]):
        # The early UI estimates only revealed items. Its lower end can anchor
        # a conservative price guess; its upper end cannot cap the entire lot.
        lo=max(lo,reference[0])
        expected=(reference[0]+49)//50*50
        hi=max(hi,expected)
        basis+=' · 参考下沿校正'
    if basis.startswith('盘面情景'):
        if style=='保守':expected=min(expected,lo)
        if style=='激进':expected=max(expected,hi)
        basis+=' · '+{'保守':'下四分位','一般':'算术平均','激进':'上四分位'}[style]
    elif basis=='游戏参考暂估':
        # The game range has no probability attached. Its quartile positions
        # are fallback decision anchors until actual feasible worlds exist.
        if style=='保守':expected=(3*lo+hi)//4
        if style=='激进':expected=(lo+3*hi)//4
    expected=(expected+25)//50*50
    if limits:
        def clamp(v):return max(limits[0],min(limits[1],v))
        expected,lo,hi = map(clamp,(expected,lo,hi))
    # Valuation does not depend on a bidder's expenditure, current balance or bid.
    costs = spent+entry if spent is not None and entry is not None else None
    grid=price_grid(f,entry)
    threshold = quote_tick(expected+4*costs,up=True,grid=grid) if costs else None
    return dict(expected=expected,low=nearest_tick(min(lo,expected),grid),upper=nearest_tick(max(hi,expected),grid),
                target=nearest_tick(expected,grid),costs=costs,recovery=threshold,basis=basis)

def band_text(b):
    if not b:return '报价档　等待读取盘面价格'
    text=f'估值对应报价　{b["target"]:,}'
    if b['low']!=b['upper']:text+=f'　（{b["low"]:,} ～ {b["upper"]:,}）'
    return text

def recovery_text(b):
    if not b:return ''
    if b['costs'] is None:return '对手成交回本档　等待确认入场费与本局投入'
    if not b['costs']:return '本局投入为 0，落拍即可回本'
    return f'若你落拍，对手成交 ≥ {b["recovery"]:,}，分成预计可回本'

def live_quote(f,limits,amounts,reference,spent,wallet,entry,band=None):
    b=band or bid_band(f,limits,amounts,reference,spent,wallet,entry)
    price=f'预估藏品总值 {b["expected"]:,}' if b else '等待读取盘面价格'
    highest=f.get('highest')
    status=f'当前最高 {highest:,}' if highest is not None else '正在读取最高价'
    if highest is not None and f.get('left')!=0 and f.get('seconds')!=0:
        status+=f'　下一档 {quote_tick(highest+1,up=True,grid=price_grid(f,entry)):,}'
    if f.get('left') is not None:status+=f'　余 {f["left"]} 次'
    if f.get('leading'):status+='　你正领先'
    return price,status

def early_advice(limits,turn,fee,wallet,opponents,stage):
    if stage=='最终拍卖':return ''
    if turn==1:return '首轮不可抢拍'
    if not fee or stage not in ('线索购买','公共线索','线索拍卖','表格'):return '等待读取抢拍费'
    if turn>=4:return f'等最终拍卖，可省 {fee:,} 抢拍费'
    rivals=[bound[1] for bound in opponents if bound]
    if limits and len(rivals)==3 and wallet is not None and wallet>=fee:
        low,high=limits
        if low-max(rivals)>2*fee and high-low<max(low*.35,fee):
            return f'可考虑提前竞拍 · 费用 {fee:,}'
    return f'继续收集线索 · 抢拍费 {fee:,}'

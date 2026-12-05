"""Fast deductions from displayed averages, totals and counts, before layout search."""
from decimal import Decimal, ROUND_CEILING, ROUND_FLOOR
from functools import lru_cache
from math import gcd
import numpy as np

from advice import CATS, GRADES, filter_scope
from room_priors import forecast_caps
from collections import Counter


def fits_counts(lot,groups):
    counts=Counter({'全部':len(lot)})
    for a in lot:
        counts[a['q']]+=1
        counts[a['cat']]+=1
        counts[f"{a['w']*a['h']}格"]+=1
    return all(counts[scope] in options for scope,options in groups.items())


def forecast_counts(items,marks,stats,rows,entry):
    caps=forecast_caps(entry,rows)
    usual=count_ranges(items,marks,stats,rows,caps)
    if usual:return usual
    # Only widen the search when the normal counts cannot explain current evidence.
    full=count_ranges(items,marks,stats,rows)
    if not full:return None
    widened=dict(caps)
    for scope,options in full['groups'].items():
        widened[scope]=max(caps.get(scope,caps['*']),min(options))
    return count_ranges(items,marks,stats,rows,widened) or full

def ceil_unit(value):
    return int((value / 50).to_integral_value(rounding=ROUND_CEILING)) * 50

def floor_unit(value):
    return int((value / 50).to_integral_value(rounding=ROUND_FLOOR)) * 50

def price_sizes(pool):
    smallest={}
    for a in pool:
        cost=a['price'];size=a['w']*a['h']
        smallest[cost]=min(smallest.get(cost,size),size)
    return tuple(sorted(smallest.items()))

@lru_cache(maxsize=128)
def catalog_count_prices(prices,required,options,cells):
    """Minimum occupied cells for each attainable sum at each possible count."""
    base=prices[0][0]
    unit=gcd(*(p-base for p,_ in prices)) or 50
    k=len(required);fixed=sum(choices[0][0] for choices in required)
    targets={}
    for n,lo,hi in options:
        floor=fixed+(n-k)*base
        low=max(0,(lo-floor+unit-1)//unit)
        high=(hi-floor)//unit
        if n>=k and low<=high:targets[n]=(floor,low,high)
    if not targets:return ()
    limit=max(hi for _,_,hi in targets.values())
    # For very large sums retain the necessary price lattice. The existing
    # full layout solver still enforces exact catalog prices and cell placement.
    work=(limit+1)*(sum(map(len,required))+(max(targets)-k)*len(prices))
    if work>120_000_000 or limit>250_000:
        return tuple((n,(floor+lo*unit,floor+hi*unit)) for n,(floor,lo,hi) in targets.items())
    impossible=12_000
    best=np.full(limit+1,impossible,dtype=np.int16);best[0]=0
    def add_item(previous,choices):
        current=np.full_like(previous,impossible)
        minimum=choices[0][0]
        for price,size in choices:
            delta=(price-minimum)//unit
            if delta>limit:break
            dest=current[delta:]
            np.minimum(dest,previous[:len(dest)]+size,out=dest)
        return current
    for choices in required:best=add_item(best,choices)
    supported=[]
    for n in range(k,max(targets)+1):
        if n in targets:
            floor,lo,hi=targets[n]
            offsets=np.flatnonzero(best[lo:hi+1]<=cells)
            if len(offsets):
                supported.append((n,(floor+(lo+int(offsets[0]))*unit,floor+(lo+int(offsets[-1]))*unit)))
        if n<max(targets):best=add_item(best,prices)
    return tuple(supported)

def priced_candidates(items,marks,stats,quick):
    """Bound each candidate using totals and the minimum/maximum cost of peers."""
    if not quick:return {}
    scopes={s['scope'] for s in stats if s['kind'] in ('总价','单件均价','每格均价')}
    if not scopes:return {}
    pools=[[a for a in items if (not m['w'] or (a['w'],a['h'])==(m['w'],m['h'])) and
            (not m['q'] or a['q']==m['q']) and (not m['cat'] or a['cat']==m['cat']) and
            (not m['id'] or a['id']==m['id'])] for m in marks]
    for scope in sorted(scopes):
        group=[a for a in items if filter_scope(a,scope)]
        options=quick['groups'].get(scope)
        if not group or not options:continue
        floor=min(a['price'] for a in group);ceil=max(a['price'] for a in group)
        forced={j:(min(a['price'] for a in pool),max(a['price'] for a in pool))
                for j,pool in enumerate(pools) if pool and all(filter_scope(a,scope) for a in pool)}
        for j,pool in enumerate(pools):
            peers=[p for k,p in forced.items() if k!=j];rest=len(peers)+1
            lower=sum(v[0] for v in peers);upper=sum(v[1] for v in peers)
            ranges=[(lo-upper-(n-rest)*ceil,hi-lower-(n-rest)*floor) for n,(lo,hi) in options.items() if n>=rest]
            pools[j]=[a for a in pool if not filter_scope(a,scope) or any(lo<=a['price']<=hi for lo,hi in ranges)]
            if len(options)==1 and 2 in options and options[2][0]==options[2][1] and len(peers)<=1:
                other=next((pools[k] for k in forced if k!=j),group)
                complements={options[2][0]-a['price'] for a in other}
                pools[j]=[a for a in pools[j] if not filter_scope(a,scope) or a['price'] in complements]
    return {j:[a['id'] for a in pool] for j,pool in enumerate(pools)}

def count_ranges(items, marks, stats,rows=10,count_caps=None):
    facts = {}
    for row in stats:
        facts.setdefault(row['scope'], {})[row['kind']] = row
    sizes = sorted({a['w'] * a['h'] for a in items})
    families = [CATS, list(GRADES), [f'{size}格' for size in sizes]]
    pools = {'全部': items}
    for family in families:
        for scope in family:
            pools[scope] = [a for a in items if filter_scope(a, scope)]
    domains = {}
    restricted=False
    item_index={a['id']:a for a in items}
    identified=[item_index[m['id']] for m in marks if m.get('id') in item_index]
    for scope, pool in pools.items():
        if not pool:
            domains[scope] = {0: (0, 0)}
            continue
        row = facts.get(scope, {})
        fixed = row.get('件数')
        highest=facts.get('全部',{}).get('最高品质')
        if highest and scope in tuple(GRADES):
            top=int(highest['value'])
            if GRADES.index(scope)>top:
                if fixed and int(fixed['value'])!=0:return None
                fixed={'value':'0'}
        area = row.get('占格')
        avg = row.get('单件均价')
        total = row.get('总价')
        dims = [a['w'] * a['h'] for a in pool]
        prices = [a['price'] for a in pool]
        min_area, max_area = min(dims), max(dims)
        min_price, max_price = min(prices), max(prices)
        def membership(m):
            if scope == '全部':return True
            if scope.endswith('格'):
                return (str(m['w'] * m['h']) + '格' == scope) if m['w'] else None
            value = m['cat'] if scope in CATS else m['q']
            return value == scope if value else None
        known = [membership(m) for m in marks]
        free_area = 12*rows - sum(max(1, m['w'] * m['h']) for m, hit in zip(marks, known) if hit is False)
        lower = max(known.count(True), int(bool(avg) or scope == '全部'))
        if highest and scope in tuple(GRADES) and GRADES.index(scope)==int(highest['value']):lower=max(1,lower)
        upper = free_area // min_area
        if fixed:
            n = int(fixed['value'])
            lower, upper = max(lower, n), min(upper, n)
        if area:
            cells = int(area['value'])
            lower = max(lower, (cells + max_area - 1) // max_area)
            upper = min(upper, cells // min_area)
            if cells > free_area:upper = -1
        confirmed=[a['price'] for a in identified if filter_scope(a,scope)]
        lower=max(lower,len(confirmed))
        if count_caps and not fixed:
            cap=count_caps.get(scope,count_caps['*'])
            # Visible items and disclosed area can already prove this group is unusual.
            ceiling=cap if lower<=cap else lower+3
            if ceiling<upper:
                upper=ceiling
                restricted=True
        fixed_sum=sum(confirmed)
        options = {}
        for n in range(lower, upper + 1):
            unknown=n-len(confirmed)
            low, high = fixed_sum+unknown*min_price, fixed_sum+unknown*max_price
            if total:
                low = max(low, ceil_unit(Decimal(total['value'])))
                high = min(high, floor_unit(Decimal(str(total.get('upper', total['value'])))))
            if avg:
                value = Decimal(avg['value'])
                if 'upper' in avg:
                    a = ceil_unit(value * n)
                    b = floor_unit(Decimal(str(avg['upper'])) * n)
                else:
                    half = Decimal('0.005')
                    a = ceil_unit((value - half) * n)
                    b = ceil_unit((value + half) * n) - 50
                low, high = max(low, a), min(high, b)
            if low <= high:options[n] = low, high
        if options and (avg or total):
            mandatory=[]
            for m,hit in zip(marks,known):
                if hit is not True:continue
                choices=price_sizes(a for a in pool if (not m['id'] or m['id']==a['id'])
                                    and (not m['q'] or m['q']==a['q']) and (not m['cat'] or m['cat']==a['cat'])
                                    and (not m['w'] or (m['w'],m['h'])==(a['w'],a['h'])))
                if not choices:return None
                mandatory.append(choices)
            budget=min(free_area,int(area['value'])) if area else free_area
            options=dict(catalog_count_prices(price_sizes(pool),tuple(sorted(mandatory)),
                         tuple((n,*v) for n,v in options.items()),budget))
        domains[scope] = options
    if not all(domains.values()):return None
    # Counts partition the same lot by type, grade, and size. Bitsets enumerate
    # attainable sums up to the physical limit without constructing inventories.
    mask = (1 << (12*rows+1)) - 1
    def sums(group):
        bits = 1
        for s in group:
            new = 0
            for n in domains[s]:new |= bits << n
            bits = new & mask
        return bits
    changed = True
    while changed:
        changed = False
        for family in families:
            possible = sums(family)
            allowed = {n:v for n,v in domains['全部'].items() if possible & (1 << n)}
            if not allowed:return None
            changed |= len(allowed) != len(domains['全部'])
            domains['全部'] = allowed
            all_counts = sum(1 << n for n in allowed)
            for s in family:
                other = sums([t for t in family if t != s])
                options = {n:v for n,v in domains[s].items() if (other << n) & all_counts}
                if not options:return None
                changed |= len(options) != len(domains[s])
                domains[s] = options
    def bounds(s):
        values = domains[s].values()
        return min(a for a,b in values), max(b for a,b in values)
    low, high = bounds('全部')
    for s in stats:
        if s['kind'] in ('最高品质单价','占格最多单价'):low=max(low,int(s['value']))
    for family in families:
        low = max(low, sum(bounds(s)[0] for s in family))
        high = min(high, sum(bounds(s)[1] for s in family))
    fixed_ids=[m['id'] for m in marks if m.get('id')]
    if fixed_ids and len(domains['全部'])==1:
        size=next(iter(domains['全部']))
        lookup={a['id']:a for a in items}
        if size-len(fixed_ids) in (0,1) and all(i in lookup for i in fixed_ids):
            fixed_items=[lookup[i] for i in fixed_ids]
            fixed_sum=sum(a['price'] for a in fixed_items)
            if size==len(fixed_items):
                low=max(low,fixed_sum);high=min(high,fixed_sum)
            else:
                remaining=items
                for scope in facts:
                    if scope not in domains:continue
                    known_group=[a for a in fixed_items if filter_scope(a,scope)]
                    subtotal=sum(a['price'] for a in known_group)
                    def fits(a):
                        hit=filter_scope(a,scope)
                        limits=domains[scope].get(len(known_group)+int(hit))
                        return limits and limits[0]<=subtotal+(a['price'] if hit else 0)<=limits[1]
                    remaining=[a for a in remaining if fits(a)]
                if not remaining:return None
                low=max(low,fixed_sum+min(a['price'] for a in remaining))
                high=min(high,fixed_sum+max(a['price'] for a in remaining))
    if low > high:return None
    notes = []
    for s,row in sorted(facts.items(),key=lambda p:('upper' in p[1].get('单件均价',{}), not p[0].endswith('格'))):
        if s not in domains or '单件均价' not in row:continue
        pairs = list(domains[s].items())
        def describe(pair):
            n,(a,b) = pair
            return f'{n}件 {a:,}' + (f'～{b:,}' if a != b else '')
        notes.append(s + '　' + ' / '.join(map(describe,pairs[:2])) + (' 等' if len(pairs)>2 else ''))
    return dict(limits=[low,high], notes=notes, counts=domains['全部'], groups=domains,restricted=restricted)

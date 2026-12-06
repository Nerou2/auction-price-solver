import json
import re
import time
from decimal import Decimal
from statistics import median
from arithmetic import ceil_unit,floor_unit,fits_counts,forecast_counts,priced_candidates
from grade_forecast import predict,typical_groups
from room_priors import reweight_prices
from valuation_range import EvidenceBounds,layout_prices,unresolved_prices

def key(data):
    return json.dumps(data,ensure_ascii=False,sort_keys=True,separators=(',',':'))

class Match:
    def __init__(self,entry=None):
        self.rows=None;self.row_read=None
        self.turn=0;self.stage='';self.stats={};self.shared={};self.spent=None;self.wallet=None
        self.roles=['']*4;self.role_prev=None;self.marks=[];self.previous=None;self.readings=set();self.ref=None
        self.confirmed_items={}
        self.public={};self.before_public=None;self.wins={};self.win_costs={};self.won_prev=set()
        self.messages={};self.last_skill=set();self.read_notice='';self.notice_seen=set()
        self.early_reveal=None
        self.close_costs_read=False
        self.close_wallet_read=False
        self.set_room(entry)

    def set_room(self,entry):
        self.entry=entry
        self.bounds=EvidenceBounds()
        self.estimated_total=None;self.valuation_band=None;self.grade_priors={}
        self.opening_bank=None
        self.market_turn=None
        self.market_seen={};self.market_paths={};self.round_trip_slots=set()
        self.market_hot=False;self.previous_hot=False
        self.info_turn=None;self.previous_behind=False;self.now_behind=False
        self.close_option=None

    def close_payer(self):
        if not self.early_reveal:return None
        seat=self.early_reveal['seat']
        if seat:return '自己' if seat==1 else '他人'
        name=self.early_reveal.get('role')
        if name and self.roles[0] and name!=self.roles[0]:return '他人'
        return '待确认'

    def final_expenses(self):
        if self.early_reveal and self.close_payer()!='他人' and not self.close_costs_read:return None
        return self.spent

    def observe_market(self,offers,base_prices,entry):
        if self.market_turn!=self.turn:
            self.previous_hot=self.market_hot or self.previous_hot
            self.market_turn=self.turn
            self.market_seen={};self.market_paths={};self.round_trip_slots=set();self.market_hot=False
        for o in offers:
            seat,slot,bid=o.get('who'),o.get('slot'),o.get('bid')
            if seat not in (2,3,4) or not bid or o.get('id') not in base_prices:continue
            unit=base_prices[o['id']][1 if entry==50000 else 2]
            previous=self.market_seen.get(slot,0)
            if not unit or bid<=previous or bid%unit or o.get('cost')!=bid+unit:continue
            self.market_seen[slot]=bid
            self.market_hot|=bid>=8*unit
            path=self.market_paths.setdefault(seat,[])
            if not path or path[-1]!=slot:
                path.append(slot)
                if len(path)>=3 and path[-1]==path[-3]:self.round_trip_slots.update(path[-2:])

    @staticmethod
    def store(target,s):
        k=(s['scope'],s['kind'])
        if s['kind'] in ('最高品质单价','占格最多单价','最高品质单件占格'):k+=s['value'],
        prev=target.get(k)
        direct=('实时消息','技能记录','线索记录')
        if prev and prev.get('source') in ('线索记录','技能记录') and s.get('source')=='实时消息':return
        if prev and prev.get('source') in direct and s.get('source')=='线索表':return
        if prev and prev.get('source')=='线索表' and 'upper' not in prev and s.get('source')=='完整轮廓':return
        if prev and prev.get('source') in direct and s.get('source')=='完整轮廓':return
        promoting_record=bool(prev and prev.get('source') not in ('线索记录','技能记录') and s.get('source') in ('线索记录','技能记录'))
        if prev and not promoting_record and prev.get('source') in direct and s.get('source') in direct and prev['owner']==s['owner'] and prev['value']==s['value'] and prev.get('upper')==s.get('upper') and s.get('source')!='技能记录':return
        if prev and 'upper' not in prev and 'upper' in s:return
        if prev and not promoting_record and prev.get('owner')=='公共' and prev['value']==s['value'] and prev.get('upper')==s.get('upper'):return
        target[k]=s

    def begins_next_game(self,r):
        turn,stage=r['turn'],r['stage']
        return (turn and self.turn and turn<self.turn or turn==1 and stage=='线索购买' and
                 (self.stage in ('公共线索','线索拍卖','最终拍卖') or self.spent is not None and r['spent'] is not None and r['spent']<self.spent))

    def observe_balances(self,r):
        stage=r['stage']
        if r['spent'] is not None:
            if stage!='最终拍卖':
                self.spent=r['spent']
            else:
                # After our first bid the investment header may include its price.
                final=r.get('final',{})
                own=[bid for seat,bid in zip(final.get('seats',[]),final.get('bids',[])) if seat==1]
                fees_only=final.get('empty') or own==[0]
                if fees_only and (self.spent is None or r['spent']>=self.spent):
                    self.spent=r['spent']
                    self.close_costs_read=True
                elif (self.spent is None or self.early_reveal and not self.close_costs_read) and len(own)==1 and own[0] is not None and (self.spent or 0)<=r['spent']<own[0]:
                    self.spent=r['spent']
                    self.close_costs_read=True
        if r['wallet'] is not None:
            self.wallet=r['wallet']
            if stage=='最终拍卖':self.close_wallet_read=True

    def ingest(self,r,*,restart=None):
        turn,stage=r['turn'],r['stage']
        if restart is None:restart=self.begins_next_game(r)
        if restart:self.__init__(self.entry)
        rows=r.get('rows')
        if rows and self.row_read==rows:self.rows=rows
        self.row_read=rows
        if turn and turn!=self.turn:self.before_public=None
        self.turn=turn or self.turn
        if stage in ('公共线索','线索购买','线索拍卖','最终拍卖'):self.stage=stage
        self.observe_balances(r)
        if r['reference'] is not None:self.ref=r['reference']
        if 'manual_roles' in r:
            roles=list(r['manual_roles'])
            if roles[0]!=self.roles[0]:
                for fact in self.stats.values():
                    if fact.get('source')=='技能记录' and fact.get('owner')=='1P':
                        if roles[0]:fact['actor']=roles[0]
                        else:fact.pop('actor',None)
                if '技能已读取　' in self.read_notice:
                    self.read_notice=(roles[0] or '角色')+'技能已读取　'+self.read_notice.split('技能已读取　',1)[1]
            if roles!=self.roles and self.early_reveal:
                announced=self.early_reveal.get('role')
                self.early_reveal=dict(self.early_reveal,seat=roles.index(announced)+1
                    if announced and all(roles) and roles.count(announced)==1 else None)
            self.roles=roles
        else:
            roles=r['roles']
            if self.role_prev is not None:
                self.roles=[name if name and name==prev else old for name,prev,old in zip(roles,self.role_prev,self.roles)]
            self.role_prev=roles
        if stage=='抢拍公示':
            name=r.get('early_role') or (self.early_reveal or {}).get('role','')
            if self.early_reveal is None:self.close_costs_read=self.close_wallet_read=False
            self.early_reveal=dict(turn=self.turn,role=name,seat=self.roles.index(name)+1 if name and all(self.roles) and self.roles.count(name)==1 else None)
        before=dict(self.stats)
        for msg in r['text']:
            self.messages[(self.turn,stage,msg)]='公共' if stage in ('公共线索','抢拍公示') else '1P'
        marks=r['marks']
        if marks is not None and marks==self.previous:
            stable=[]
            for tile in marks:
                pos=tile['x'],tile['y']
                shape=tile['q'],tile['w'],tile['h']
                prior=self.confirmed_items.get(pos)
                if tile.get('id'):
                    self.confirmed_items[pos]=(shape,tile['id'],tile['cat'])
                elif prior and shape==prior[0] and (not tile['cat'] or tile['cat']==prior[2]):
                    tile=dict(tile,id=prior[1],cat=prior[2])
                elif prior and all(shape):
                    self.confirmed_items.pop(pos)
                stable.append(tile)
            self.marks=stable
            # The result card promises full outlines of this grade. Require
            # two stable board reads and a detected bezel before counting.
            if self.rows and stage in ('公共线索','线索购买','线索拍卖'):
                for msg in r['text']:
                    full=re.fullmatch(r'显示所有([CBASZ])级藏品的轮廓[。.]?',msg)
                    if not full:continue
                    grade=full[1];tiles=[m for m in marks if m['q']==grade]
                    if not tiles or any(not m['w'] or not m['h'] for m in tiles):continue
                    owner='公共' if stage=='公共线索' else '1P'
                    for kind,n in [('件数',len(tiles)),('占格',sum(m['w']*m['h'] for m in tiles))]:
                        fact=dict(scope=grade,kind=kind,value=str(n),owner=owner,source='完整轮廓')
                        self.store(self.stats,fact)
                        if owner=='公共':self.store(self.shared,fact)
            if stage=='线索购买':self.before_public={(m['x'],m['y']):m for m in marks}
            elif stage=='公共线索' and r['text']:
                text=r['text'][0]
                allowed=[f for word,attrs in [('轮廓',['w','h']),('品质',['q']),('品类',['cat']),('完整信息',['w','h','q','cat','id'])] if word in text.split('藏品')[-1] for f in attrs]
                for m in marks:
                    pos=m['x'],m['y'];old=(self.before_public or {}).get(pos,{})
                    covers=('随机' not in text and ('全部' in text or '所有' in text) and
                            (m['cat'] and m['cat'] in text or m['q'] and m['q']+'级' in text))
                    attrs={k:m[k] for k in allowed if m[k] and (covers or self.before_public is not None and m[k]!=old.get(k))}
                    if attrs:
                        row=self.public.setdefault(pos,dict(x=pos[0],y=pos[1],w=0,h=0,q='',cat='',id=0,owner='公共'));row.update(attrs)
        if marks is not None:self.previous=marks
        reads=set()
        for s in r['stats']:
            sig=key(s);reads.add(sig)
            if sig in self.readings or s in r.get('verified_stats',[]):
                fact=dict(s,source=s.get('source') or ('线索表' if stage=='表格' else '实时消息'))
                if 'manual_roles' in r and fact['source']=='技能记录':
                    if self.roles[0]:fact['actor']=self.roles[0]
                    else:fact.pop('actor',None)
                self.store(self.stats,fact)
                if fact['owner']=='公共':self.store(self.shared,fact)
        self.readings=reads
        ended={(o['who'],o['id']) for o in r['offers'] if o.get('won') and o['who']>1 and o['id']}
        for who,cid in ended & self.won_prev:
            self.wins[self.turn,who,cid]=cid
            amount=next((o.get('bid') for o in r['offers'] if o.get('won') and o['who']==who and o['id']==cid),None)
            if amount is not None:self.win_costs[self.turn,who,cid]=amount
        self.won_prev=ended
        new_facts=[s for k,s in self.stats.items() if before.get(k)!=s]
        skill_text={(self.turn,stage,t) for t in r.get('skill_text',[])}
        confirmed=list(r.get('confirmed_text',[]))+[t for _,_,t in sorted(skill_text & self.last_skill)]
        self.last_skill=skill_text
        for fact in r['stats']:
            stored=self.stats.get((fact['scope'],fact['kind']))
            if stage!='表格' and stored and stored['value']==fact['value']:
                confirmed.append(f"{fact['scope']} · {fact['kind']} {fact['value']}")
        if new_facts:
            fact=next((f for f in new_facts if f.get('source')=='技能记录'),new_facts[-1])
            scope=fact['scope']+'级' if fact['scope'] in ('C','B','A','S','Z') else fact['scope']
            label=(f"{scope} {fact['value']} 件" if fact['kind']=='件数' else f"{scope} · {fact['kind']} {fact['value']}")
            if len(new_facts)>1 and fact.get('source')!='技能记录':label=f'{len(new_facts)}项 · '+label
            source=(fact.get('actor','角色')+'技能已读取' if fact.get('source')=='技能记录' else '表格已补录' if stage=='表格' else '线索已读取')
            self.read_notice=source+'　'+label
        elif confirmed:
            for msg in confirmed:
                k=self.turn,stage,msg
                if k not in self.notice_seen:
                    self.read_notice='线索已读取　'+msg
                    self.notice_seen.add(k)
        if new_facts:self.notice_seen.update((self.turn,stage,msg) for msg in confirmed)
        return restart

    def snapshot(self):
        return (self.marks,list(self.stats.values()),list(self.shared.values()),list(self.public.values()),
                [],self.turn,[],self.entry,self.rows,self.grade_priors,[])

def wan(v):
    if v<10000:return f'{int(v):,}'
    return f'{v/10000:,.1f}万'

def analyze(engine,snapshot,skills,clues,cache,stop,partial):
    marks,stats,shared,public,roles,turn,wins,*room=snapshot
    red_cap={50000:1,100000:3}.get(room[0]) if room else None
    height=room[1] if len(room)>1 else None
    engine.rows=max(height or 10,max((m['y']+max(1,m['h'])-1 for m in marks),default=0))
    entry=room[0] if room else None
    quick=forecast_counts(engine.items,marks,stats,engine.rows,entry)
    quick_marks=marks
    notes=[]
    if quick is None:
        quick_marks=[m for m in marks if m.get('id') in engine.by_id]
        quick=forecast_counts(engine.items,quick_marks,stats,engine.rows,entry)
        if quick:notes.append('轮廓与件数待核对，保留数值线索及已识别藏品')
        elif quick_marks:
            stats=[]
            quick=forecast_counts(engine.items,quick_marks,stats,engine.rows,entry)
            notes.append('数值线索与已识别藏品冲突，暂按已识别藏品估值')
    if quick:notes=quick['notes']+notes
    # Only evidence-based price bounds can survive as a proof in the next frame.
    limits=quick['limits'] if quick and not quick['restricted'] else None
    known_total=next((s for s in stats if s['scope']=='全部' and s['kind']=='总价'),None)
    if known_total and quick:
        limits=[ceil_unit(Decimal(str(known_total['value']))),floor_unit(Decimal(str(known_total.get('upper',known_total['value']))))]
    answer=dict(limits=limits,price='等待盘面估值',notes=notes,exact=False,
                rivals=[],rival_bounds=[],rival_models=[],boxes=[],amounts=[])
    if entry in (50000,100000) and (shared or public):
        public_key=key([entry,engine.rows,shared,public])
        previous=cache.get('public_valuation')
        if previous is None or previous[0]!=public_key:
            public_counts=forecast_counts(engine.items,public,shared,engine.rows,entry)
            estimate=predict(engine.items,public,shared,public_counts,engine.rows,entry) if public_counts else None
            values=estimate['values'] if estimate else []
            value=sum(values)/len(values) if values else None
            exact_public=public_counts and not public_counts['restricted'] and public_counts['limits'][0]==public_counts['limits'][1]
            if exact_public:value=public_counts['limits'][0]
            shared_total=next((f for f in shared if f['scope']=='全部' and f['kind']=='总价' and 'upper' not in f),None)
            if shared_total:
                exact_public=True;value=float(shared_total['value'])
            from auction_policy import uncertainty_of
            previous=(public_key,value,uncertainty_of(values,None,value,bool(exact_public)) if value else None)
            cache['public_valuation']=previous
        answer['public_fair'],answer['public_uncertainty']=previous[1:]
    if quick:
        answer['estimated_counts']=quick['restricted']
        answer['group_bounds']={s:(min(opts),max(opts),min(v[0] for v in opts.values()),max(v[1] for v in opts.values()))
                                for s,opts in quick['groups'].items()}
        answer['group_counts']={s:list(opts) for s,opts in quick['groups'].items()}
    quick_candidates=priced_candidates(engine.items,quick_marks,stats,quick)
    positions={(m['x'],m['y']):i for i,m in enumerate(marks)}
    answer['price_candidates']={positions[quick_marks[i]['x'],quick_marks[i]['y']]:pool for i,pool in quick_candidates.items()}
    forecast=predict(engine.items,quick_marks,stats,quick,engine.rows,room[0] if room else None,room[2] if len(room)>2 else {},engine.newrich_power)
    targets=forecast.pop('targets') if forecast else None
    if forecast:
        typical=typical_groups(engine.items,quick_marks,quick['groups'],targets,.35 if entry==100000 else engine.newrich_power)
        answer['group_counts']=typical
        answer['estimated_counts']=True
        for scope,options in typical.items():
            pairs=[quick['groups'][scope][n] for n in options]
            answer['group_bounds'][scope]=(options[0],options[-1],min(v[0] for v in pairs),max(v[1] for v in pairs))
        prior_values=forecast.pop('values')
        answer['forecast']=forecast;forecast['confirmed_rows']=height
        if not (marks or stats):
            answer['amounts']=prior_values
            answer['count_range']=(forecast['total'][0],forecast['total'][2])
            partial(dict(answer));return answer
    if quick:
        counts=quick['counts']
        answer['count_range']=(forecast['total'][0],forecast['total'][2]) if forecast else (min(counts),max(counts))
        if limits:answer['price']='盘面范围　'+' ～ '.join(f'{v:,}' for v in limits)
    partial(dict(answer,rivals=[],rival_bounds=[],rival_models=[]))
    if stop():return answer
    if quick:
        answer['grouped']=engine.grouped_value(quick_marks,stats,quick,red_cap)
        if answer['grouped'] is not None:
            answer['price']=f'预估藏品总值 {answer["grouped"]:,}'
            partial(dict(answer))
    forecasts=[]
    room_entry=room[0] if room else None
    risk_samples=unresolved_prices(engine.items,quick_marks,stats,targets,quick,quick_candidates,engine.rows,
                    .35 if room_entry==100000 else engine.newrich_power) if quick and targets else []
    if risk_samples:
        answer['range_samples']=risk_samples
        answer['amounts']=risk_samples
        partial(dict(answer))
    if targets and quick:
        for target in targets[:8]:
            if stop():return answer
            extra=[dict(scope=q,kind='件数',value=str(n),owner='1P') for q,n in {**target,'全部':sum(target.values())}.items()
                   if not any(s['scope']==q and s['kind']=='件数' for s in stats)]
            combined=stats+extra
            constrained=forecast_counts(engine.items,quick_marks,combined,engine.rows,entry)
            if constrained:
                value=engine.grouped_value(quick_marks,combined,constrained,red_cap)
                if value is not None:forecasts.append(max(constrained['limits'][0],min(constrained['limits'][1],value)))
        if forecasts:answer['amounts']=reweight_prices(forecasts,room[0] if room else None);partial(dict(answer))
    try:
        refined,exact=engine.run(marks,stats)
    except (ValueError,RuntimeError,engine.js_error):
        answer['notes']=notes+['盘面组合待核对']
    else:
        bounds=[max(limits[0],refined[0]),min(limits[1],refined[1])] if limits else refined
        if bounds[0]<=bounds[1]:
            answer.update(limits=bounds,exact=exact,price='盘面范围　'+' ～ '.join(f'{v:,}' for v in bounds))
        partial(dict(answer))
        if not stop():
            try:answer['boxes']=engine.scenarios(marks,stats,stop,room_entry=room[0] if room else None,targets=targets)
            except (ValueError,RuntimeError,engine.js_error):answer['notes']=notes+['补全组合待核对']
    if quick and quick['restricted']:
        answer['boxes']=[box for box in answer['boxes'] if fits_counts([engine.by_id[i] for i,k in box],quick['groups'])]
    if red_cap is not None and answer['boxes']:
        plausible=[b for b in answer['boxes'] if sum(engine.by_id[i]['q']=='Z' for i,k in b)<=red_cap]
        if plausible:answer['boxes']=plausible
    totals=sorted(sum(engine.by_id[i]['price'] for i,k in b) for b in answer['boxes'])
    if totals:
        # Time-limited layout search can solve only a few easy targets. Keep
        # independently conditioned grade scenarios when that happens.
        answer['amounts']=reweight_prices(totals+forecasts if len(totals)<len(forecasts) else totals,room[0] if room else None)
        if len(totals)<4:answer['notes']=answer['notes']+['完整布局样本少，估价不确定']
    if totals:
        entry=room[0] if room else None
        draws=layout_prices(answer['boxes'],marks,stats,engine.items,entry,.35 if entry==100000 else engine.newrich_power)
        # Include the grade-conditioned price estimates when only the easiest
        # geometry targets returned feasible layouts within the time budget.
        if forecasts:
            repeated=(forecasts*((len(draws)+len(forecasts)-1)//len(forecasts)))[:len(draws)]
            draws=sorted(draws+repeated)
        if risk_samples:
            mid=len(risk_samples)
            # Prices from forecast inventories retain the tail when feasible layouts
            # are few. Confirmed item IDs and counts gradually remove this contribution.
            approx_count=forecast['total'][1]
            unresolved=max(0,approx_count-sum(bool(m.get('id')) for m in marks))
            weight=min(.5,unresolved/max(1,2*approx_count))
            extra=round(len(draws)*weight/(1-weight))
            draws+= [risk_samples[i*mid//extra] for i in range(extra)]
            amounts=answer['amounts'];extra=round(len(amounts)*weight/(1-weight))
            answer['amounts']=sorted(amounts+[risk_samples[(2*i+1)*mid//(2*extra)] for i in range(extra)])
        answer['range_samples']=sorted(draws)
        middle=min(answer['boxes'],key=lambda b:abs(sum(engine.by_id[id]['price'] for id,k in b)-median(totals)))
        answer['layout']=engine.layouts[middle]
        extra=sum(k<0 for _,k in middle)
        visible=[(engine.by_id[id],marks[k]) for id,k in middle if k>=0]
        if visible:
            item,mark=max(visible,key=lambda p:p[0]['price'])
            answer['notable']=f'盘面猜测　({mark["x"]}, {mark["y"]}) 可为「{item["name"]}」'+(f' · 示例另补 {extra} 件' if extra else '')
    partial(dict(answer,rivals=[],rival_bounds=[],rival_models=[]))
    return answer

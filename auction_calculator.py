"""Standalone Windows auction calculator, using only the current player's evidence."""
import ctypes
import os
from dataclasses import dataclass,replace
from functools import lru_cache
from pathlib import Path
from threading import Event, Thread
import time
import tkinter as tk
from tkinter import font

import cv2
import numpy as np
import hud_theme as hud
from calculator_model import (ROOT, ROLES, TEXT, GRADES, CATEGORIES, FORECAST_TOLERANCE_PCT, state_for, valuation,apply_position_facts,tail_distribution,bounds,with_outlines,with_peak_counts,resolve_outline_grade,category_inventory,
                              offers_for, usable_marks, space_estimate, covered_area, final_quote, forecast_center, bank, sample_key, situation, weighted_quantiles, PriceDistribution,price_distribution,price_samples,peak_evidence,room_red_counts,board_count_limits)
from calculator_rooms import ROOMS
from calculator_model import board_price_trials, grid_totals, quick_board_value, trial_hit_rate
from calculator_live import LiveForecast
from clue_rules import rule,prefers_unmarked,names_red_grade
from calculator_replay import Display, TABLE_TITLES, covered_space_text, load_replay, write_replay
from calculator_backdrop import CalculatorBackdrop
from calculator_dock import EdgeDock
from category_evidence import CategoryReveals
from peak_reveal import FULL_PEAK,PeakReveal,RepeatReveal
from live_tables import LiveTables, amount, span as table_span
from calculator_space import SHAPES, ITEMS, candidate_indices, partial_candidates, miyabi_gaps, miyabi_outlines
from grade_forecast import short_clue
from match import Match
from source import GameSource,find_game,u
from vision import Vision,number,score,tile_quality,red_art_absent,X0,Y0,DX,DY

TITLE='拍卖计算器'
PICKER='挽昼 蕾米埃尔 雅 薇薇安 卡芙卡 南宫羽 佩洛伊斯 艾莲 赛维里安 叶瞬光 菲欧妮 妮可'.split()
ITEM_BY_ID={item['id']:item for item in ITEMS}
RED_CLUES={cid for cid,text in TEXT.items() if names_red_grade(text)}


class CalculatorVision(Vision):
    def __init__(self):
        super().__init__()
        self.own_only=True
        image=cv2.imdecode(np.fromfile(ROOT/'role-picker.png',np.uint8),cv2.IMREAD_COLOR)
        self.icons=[image[r:r+32,c:c+32] for r in (0,32,64) for c in (0,32,64,96)]
        self.last_face=None
        self.last_name=''

    def detail_candidates(self,im):
        template=self.evidence.extra.get('detailTitle')
        if template is None or score(im,template,748,71)<.85:return None
        coin=self.evidence.extra['detailCoin']
        pane=im[148:582,751:1183]
        heat=cv2.matchTemplate(pane,coin,cv2.TM_CCOEFF_NORMED)
        peaks=(heat>=.83)&(heat==cv2.dilate(heat,np.ones((13,13),np.uint8)))
        cards=[]
        for py,px in sorted(zip(*np.nonzero(peaks))):
            cx=751+int(px)+coin.shape[1]//2;cy=148+int(py)+coin.shape[0]//2
            left=758 if cx<970 else 973
            price=number(self.reader,im[cy-12:cy+12,cx+10:min(left+202,1184)])
            if price is None:continue
            category,confidence=self.reader.read(im[cy-92:cy-61,left+28:left+139])
            cat=next((c for c in CATEGORIES if c in category), '') if confidence>.78 else ''
            grid=im[cy-86:cy-43,left+145:left+199]
            sizes=cv2.connectedComponentsWithStats(np.uint8(grid.min(axis=2)>180))[2][1:]
            cells=[(x,y) for x,y,w,h,n in sizes if 4<=w<=8 and 4<=h<=8 and n>=15]
            shape=None
            if cells:
                x0,y0=np.min(cells,axis=0)
                active={(round((x-x0)/7.4),round((y-y0)/7.4)) for x,y in cells}
                w=max(x for x,y in active)+1;h=max(y for x,y in active)+1
                if len(active)==w*h and (w,h) in SHAPES:shape=(w,h)
            q=tile_quality(np.median(im[cy-43:cy-37,left+18:left+24],axis=(0,1)))
            candidates=[a for a in ITEMS if a['price']==price and (not cat or a['cat']==cat)
                        and (not shape or (a['w'],a['h'])==shape) and (q not in tuple(GRADES) or a['q']==q)]
            for a in candidates:
                cards.append((a['name'],a['q'],a['cat'],f"{a['w']}×{a['h']}",f'{price:,}'))
        return list(dict.fromkeys(cards))

    def inspect(self,im,on_clue=None,*,game_window=False):
        frame=super().inspect(im,on_clue)
        cards=self.detail_candidates(im)
        if cards is not None:
            frame=dict(frame or dict(turn=0,text=[],reference=None),stage='藏品详情',detail_cards=cards,stats=[],offers=[],spent=None,wallet=None,final={})
        elif frame and frame.get('rows') and frame.get('marks') and frame['stage'] in ('线索购买','线索拍卖','公共线索','最终拍卖'):
            if (game_window and frame.get('stage')=='线索购买' and frame.get('shop_seconds') is not None
                    and any(o.get('obtained') and TEXT.get(o.get('id'))==FULL_PEAK+'。' for o in frame['offers'])
                    and any(m.get('q')=='S' and (m.get('illustrated') or m.get('id')) for m in frame['marks'])):
                frame['excluded_red_art']=red_art_absent(im,frame['rows'],frame['marks'])
            template=self.evidence.extra.get('unmarkedSlot')
            if template is not None:
                gray=cv2.cvtColor(im,cv2.COLOR_BGR2GRAY)
                unmarked=[]
                for y in range(frame['rows']):
                    for x in range(12):
                        left,top=round(X0+x*DX),round(Y0+y*DY)
                        cell=gray[top:top+42,left:left+42]
                        if cell.max()>28 or not 3<=cell.mean()<=16:continue
                        if cv2.matchTemplate(cell,template,cv2.TM_CCOEFF_NORMED).max()>.86:
                            unmarked.append((x+1,y+1))
                frame['unmarked_cells']=unmarked
        return frame

    def seat_names(self,im):
        b,g,r=cv2.split(im[138:173,51:84].astype(float))
        # Require the red self badge. A window obscuring it must not become a face.
        if ((r>140)&(r>1.6*g)&(r>1.6*b)).sum()<50:return ['']*4
        face=im[146:225,60:140]
        if self.last_face is not None and cv2.absdiff(face,self.last_face).mean()<2:
            return [self.last_name,'','','']
        legacy=self.evidence.players(im,seats=1)[0]
        ratings=np.zeros(len(self.icons))
        for width in range(16,50,2):
            scaled=cv2.resize(face,(width,width),interpolation=cv2.INTER_AREA)
            mid=width//2
            patch=scaled[mid-4:mid+5,mid-7:mid+8]
            for i,icon in enumerate(self.icons):
                ratings[i]=max(ratings[i],cv2.matchTemplate(icon,patch,cv2.TM_CCOEFF_NORMED).max())
        first,second=np.argsort(-ratings)[:2]
        icon_name=PICKER[first] if ratings[first]>=.85 and ratings[first]-ratings[second]>=.07 else ''
        name='' if legacy and icon_name and legacy!=icon_name else legacy or icon_name
        self.last_face=face.copy();self.last_name=name
        return [name,'','','']


def ranked_bands(distribution):
    if distribution is None:return ()
    bins=sorted(distribution.bins,key=lambda b:(-b[2],b[0]))
    tenths=np.array([p*10 for _,_,p in bins])
    rounded=np.floor(tenths).astype(int)
    rounded[np.argsort(-(tenths-rounded),kind='stable')[:1000-int(rounded.sum())]]+=1
    rows=[]
    for (lo,hi,pct),units in zip(bins,rounded):
        label=f'{lo:,} 币' if lo==hi else f'{lo//10000}～{hi//10000} 万'
        probability='<0.1%' if pct>0 and units==0 else f'{units/10:g}%'
        if distribution.effective_samples is not None and lo!=hi:
            tail=min(pct,100-pct)
            if tail<5 and tail*distribution.effective_samples/100<3:
                probability='样本集中' if pct>50 else '样本不足'
        rows.append((label,probability))
    return tuple(rows)


def settled_band(distribution,total):
    if distribution is None:return '未记录拍前概率分布'
    ordered=sorted(distribution.bins,key=lambda b:(-b[2],b[0]))
    for (lo,hi,p),(label,pct) in zip(ordered,ranked_bands(distribution)):
        if lo<=total<hi or total==lo==hi:
            if pct=='样本不足':return f'实价落点 {label} · 拍前该档样本不足'
            if not p:return f'实价落点 {label} · 拍前该档为 0%'
            rank=1+sum(prob>p for _,_,prob in ordered)
            return f'实价命中 {label} · 拍前概率 {pct}（第 {rank} 位）'
    lo,hi,_=ordered[0]
    if hi==lo:return '实际总值超出拍前确定值'
    width=hi-lo
    start=(total//width)*width
    return f'实价落点 {start//10000}～{(start+width)//10000} 万 · 超出拍前分布范围'


def span(interval):
    if interval is None:return '—'
    lo,hi=interval
    if hi is None:return f'至少 {lo:,}'
    return f'{lo:,}' if lo==hi else f'{lo:,} ～ {hi:,}'


def tile_cells(m):
    return {(m['x']+dx,m['y']+dy) for dx in range(m.get('w') or 1) for dy in range(m.get('h') or 1)}


class RevealCoverage:
    """Track awarded unrestricted draws and verified returns to known objects."""
    def __init__(self):
        self.awards={}
        self.seen_awards=set()
        self.previous=None
        self.pending=None
        self.covered_count=None

    def observe(self,frame,turn,marks,complete):
        phase=(turn,frame['stage'])
        got={}
        for o in frame.get('offers',()):
            if phase[1]=='线索购买' and o.get('obtained') or phase[1]=='线索拍卖' and o.get('won') and o.get('who')==1:
                got[(*phase,o['slot'])]=o.get('id')
        if phase[1]=='公共线索':
            for msg in frame.get('confirmed_text',()):
                cid=next((k for k,t in TEXT.items() if t.rstrip('。')==msg.rstrip('。')),None)
                if cid:got[(*phase,0)]=cid
        new=[]
        for key,cid in got.items():
            if key in self.seen_awards or cid not in TEXT:continue
            self.seen_awards.add(key)
            r=rule(TEXT[cid])
            unrestricted=phase[1]!='公共线索' and prefers_unmarked(r) and not r.select and r.scope=='全部' and not r.categories
            new.append((r,unrestricted))
            if unrestricted:self.awards[key]=r.take
        if self.pending and self.pending[0]!=phase:self.pending=None
        if new:
            old=self.previous
            # The before image must precede this award in the same turn.
            eligible=len(new)==1 and new[0][1]
            adjacent=old and old[0]==phase
            self.pending=(phase,old[1],new[0][0]) if eligible and adjacent else None
        if marks is None or not complete:return
        if self.covered_count is not None and len(marks)>self.covered_count:self.covered_count=None
        if self.pending:
            _,before,award=self.pending
            changes=[]
            fields={'shape':'w','id':'id','q':'q','cat':'cat'}
            represented=set()
            for m in marks:
                matches=[i for i,b in enumerate(before) if tile_cells(m)&tile_cells(b)]
                if not matches:
                    if not any(m.get(fields[f]) for f in award.fields):self.pending=None;break
                    changes.append(False)
                elif len(matches)==1:
                    i=matches[0]
                    if i in represented:self.pending=None;break
                    represented.add(i)
                    b=before[i]
                    if any(m.get(fields[f]) and not b.get(fields[f]) for f in award.fields):
                        changes.append(True)
                else:self.pending=None;break
            if self.pending and len(changes)>=award.take:
                if len(changes)==award.take and any(changes) and len(represented)==len(before):self.covered_count=len(marks)
                self.pending=None
        self.previous=(phase,[dict(m) for m in marks])


def remember_tiles(previous,visible):
    merged=[(m,tile_cells(m)) for m in visible]
    for old in previous:
        area=tile_cells(old)
        matches=[i for i,(_,other) in enumerate(merged) if area & other]
        if not matches:
            merged.append((old,area))
        elif len(matches)==1:
            i=matches[0];new,other=merged[i]
            compatible=all(not old.get(k) or not new.get(k) or old[k]==new[k] for k in ('q','cat','id'))
            fits=area==other or not old.get('w') and area<=other or not new.get('w') and other<=area
            if fits and compatible:
                tile=dict(old if old.get('w') and not new.get('w') else new)
                for key in ('q','cat','id'):tile[key]=new.get(key) or old.get(key)
                merged[i]=tile,tile_cells(tile)
    return [m for m,_ in merged]


def stable_tiles(previous,current):
    if not previous or not current:return []
    def key(m):
        return tuple(m.get(k) for k in ('x','y','w','h','q','cat','id','dashed'))
    seen={key(m) for m in previous}
    return [m for m in current if key(m) in seen]


def valuable_items(marks,visible=None):
    marks=[resolve_outline_grade(m) for m in marks]
    if visible is not None:visible=[resolve_outline_grade(m) for m in visible]
    rows=[];summary=[]
    for grade,label in (('Z','红'),('S','金')):
        named=[]
        group=sorted((m for m in marks if m.get('q')==grade),key=lambda m:(m['y'],m['x']))
        for m in group:
            where=f"{m['y']}行{m['x']}列"
            area=tile_cells(m)
            current=visible is None or any(v.get('q')==grade and tile_cells(v)&area for v in visible)
            item=ITEM_BY_ID.get(m.get('id'));source='图像识别'
            if item is None and not m.get('dashed') and m.get('w') and m.get('h'):
                pool=candidate_indices(m['w'],m['h'],grade,m.get('cat') or '',0)
                if len(pool)==1:item=ITEMS[pool[0]];source='图鉴唯一'
            if item and item['q']==grade:
                value=f"{item['price']:,}"
                named.append(f"{item['name']}　{value}（{where}）")
                rows.append((label,item['name'],where,value,source if current else '此前'+source))
            elif m.get('catalog_grade'):
                title=f"{m['cat']} {m['w']}×{m['h']}"
                prices=[ITEMS[i]['price'] for i in pool]
                named.append(f"{title}（{where}，图鉴判定）")
                rows.append((label,title,where,table_span(min(prices),max(prices)),'轮廓和品类确定品质'))
        if not named:continue
        line=f"{label} · "+'、'.join(named[:2])
        if len(named)>2:line+=f" 等 {len(named)} 件"
        summary.append((grade,line))
    return tuple(summary),rows


@lru_cache(maxsize=40)
def group_tables(state,revealed=(),read_counts=()):
    tiles,facts,floors,rows_count,_,space,_,entry=state
    read_counts=dict(read_counts)
    known={k:(lo,hi) for k,lo,hi in facts}
    has_red=known.get('全部/最高品质')==(GRADES.index('Z'),)*2
    seen=dict(floors)
    ix,weights,*_=situation(state)
    key_for_bank=sample_key(state)
    model=bank(key_for_bank)
    closed,_=category_inventory(tiles,facts,key_for_bank)
    board_limits=board_count_limits(state)
    data={}
    for title,scopes in [('品质',reversed(GRADES)),('品类',CATEGORIES),
                         ('占格',[f'{a}格' for a in sorted({w*h for w,h in SHAPES})])]:
        rows=[]
        for scope in scopes:
            key=scope+'/件数';count=known.get(key);minimum=seen.get(key,0)
            limits=board_limits.get(scope)
            if limits and count and count[0]!=count[1]:
                lo,hi=max(limits[0],count[0]),min(limits[1],count[1])
                if lo<=hi:count=(lo,hi)
            elif limits and not count and limits[0]==limits[1]:count=limits
            if scope=='Z' and has_red and count and count[1]>=1:count=max(1,count[0]),count[1]
            total=known.get(scope+'/总价');mean=known.get(scope+'/单件均价')
            if count:
                count_text=table_span(*count)
                if count[0]==count[1] and count[0]>0:
                    if total and not mean:mean=tuple(v/count[0] for v in total)
                    if mean and not total:
                        lower=int(np.ceil((mean[0]-.005)*count[0]/50)*50)
                        upper=int(np.floor((mean[1]+.005)*count[0]/50)*50)
                        if lower<=upper:total=(lower,upper)
                if count[1]==0:total=(0,0)
            elif scope in revealed and not (scope=='Z' and has_red):
                count_text='待点数'
            elif scope=='Z' and entry in ROOMS:
                counts=room_red_counts(state)
                if limits:counts=[v for v in counts if limits[0]<=v<=limits[1]]
                count_text=table_span(counts[0],counts[-1]) if counts else '待核对'
            elif scope=='Z' and has_red:count_text=f'至少 {max(1,minimum)}'
            elif entry or tiles or facts:
                values=weighted_quantiles(model[key][ix],weights,[.1,.9])
                lo,hi=(max(minimum,round(v)) for v in values)
                if limits and (hi<limits[0] or lo>limits[1] or lo<=limits[0]<=limits[1]<=hi):
                    count_text=table_span(*limits)
                else:
                    if limits:lo,hi=max(lo,limits[0]),min(hi,limits[1])
                    count_text='约'+table_span(lo,hi)
            else:count_text='—'
            if read_counts and scope in read_counts and (not count or count[0]!=count[1]):
                count_text=f'已点 {max(minimum,read_counts[scope])}'
            cells=known.get(scope+'/占格')
            if cells is None and count and scope.endswith('格'):
                cells=tuple(v*int(scope[:-1]) for v in count)
            if count and count[1]==0:cells=(0,0)
            if scope in closed and total is None:
                total=bounds(tiles,with_outlines(facts,space),rows_count,space.free_caps if space else (),metric=(scope,))
                if total and total[1] is None:total=None
            seen_cells=seen.get(scope+'/占格',0)
            cell_text=table_span(*cells) if cells else f'≥{seen_cells}' if seen_cells else '—'
            rows.append((scope,f'{minimum} / {count_text}',cell_text,table_span(*mean) if mean else '—',table_span(*total) if total else '—'))
        data[title]=((title,'已见 / 件数','总占格','单件均价','组内总价'),rows)
    return data


def shop_rows(offers,quotes,last_rows=()):
    if not offers:return last_rows
    prior={q['slot']:q for q in last_rows}
    missing=prior.keys()-{o['slot'] for o in offers}
    ranked=[dict(q) for q in quotes]
    labels=('首选','次选','第三')
    scored={q['slot'] for q in ranked}
    for o in offers:
        slot=o['slot']
        if slot in scored:continue
        reason=('已购' if o.get('obtained') or o.get('won') and o.get('who')==1 else
                '已成交' if o.get('won') else '领先' if o.get('who')==1 else '')
        ranked.append(dict(slot=slot,cid=o.get('id'),cost=o.get('cost'),gain=None,reason=reason,eligible=False))
    previous=None
    for i,q in enumerate(ranked):
        sig=(q.get('gross'),not q.get('redundant'),q.get('dominates',0),q['gain'],q.get('novelty',0))
        if q['eligible']:
            rank=('并列'+previous[1] if previous and sig==previous[0] else labels[i])
            if not rank.startswith('并列'):previous=sig,rank
        else:rank=q['reason'] if q['reason'] in ('已购','已成交','领先','余额不足','待识别','价格待识别') else ''
        old=prior.get(q['slot'])
        if old and old['cid']==q['cid'] and q['cid'] in TEXT:
            if not q['eligible'] and old.get('detail'):q.setdefault('detail',old['detail'])
            former=hud.clue_priority(old['rank'])
            if former and not q['eligible']:
                rank=(rank+' · ' if rank else '')+'原'+former
            elif former and missing:
                rank=former
        q['rank']=rank
        q['name']=short_clue(TEXT[q['cid']]) if q['cid'] in TEXT else '—'
        if q.get('detail'):q['name']+=' · '+q['detail']
    if missing:
        for q in last_rows:
            if q['slot'] in missing:
                former=hud.clue_priority(q['rank'])
                ranked.append(dict(q,eligible=False,rank='上次读取'+(' · 原'+former if former else '')))
    if missing or last_rows and not any(q['eligible'] for q in ranked):
        order={q['slot']:i for i,q in enumerate(last_rows)}
        ranked.sort(key=lambda q:order.get(q['slot'],len(order)))
    return ranked


def detail_tables(state,quotes,revealed=(),read_counts=()):
    data=group_tables(state,revealed,read_counts).copy()
    data['在售']=(('号','线索','价格','预期收益增量','推荐'),[
        (q['slot'],q['name'],amount(q['cost']),f"{q['gross']:+,}" if 'gross' in q else '—',q['rank'])
        for q in quotes])
    return data


@dataclass
class OperatorBid:
    submitted: int|None=None
    previous: int|None=None
    costs: int|None=None
    close: int|None=None
    last_high: int|None=None
    step: int|None=None
    state: tuple|None=None
    distribution: PriceDistribution|None=None
    live_samples: tuple|None=None
    grid_candidates: tuple=()
    won: bool|None=None
    expense: int|None=None

    def observe(self,final,entry,spent):
        if entry in ROOMS and spent is not None:self.costs=entry+spent
        own=next((v for seat,v in zip(final.get('seats',()),final.get('bids',())) if seat==1),None)
        highest=final.get('highest')
        if highest:self.last_high=highest
        if final.get('step'):self.step=final['step']
        if own is not None and own>=0 and (highest is None or own<=highest):
            if own==self.previous or own==final.get('preview'):
                self.submitted=max(self.submitted or 0,own)
        self.previous=own
        if highest and final.get('seconds')==0:self.close=highest

    def compare(self,forecast,total,net):
        bid=self.submitted
        expense=self.expense if self.won else None
        if expense is not None and self.costs is not None and expense>=self.costs:
            bid=expense-self.costs
        outcome='已获拍' if self.won else '已落拍' if self.won is False else ''
        lines=[outcome] if outcome else []
        if bid is not None:lines=[f'我的出价 {bid:,}'+(f' · {outcome}' if outcome else '')]
        if expense is None and bid and self.costs is not None:expense=bid+self.costs
        expected_label=expected_amount=''
        if forecast and expense is not None:
            projected=forecast[1]-expense
            metric='净收益期望' if self.state is not None or forecast[0][0]==forecast[0][1] else '净收益暂估'
            expected_label='获拍'+metric if self.won else '按本人出价若获拍 · '+metric
            expected_amount=f'{projected:+,}'
            if self.won is not True and total is not None:lines.append(f'按本人出价若获拍 · 按实价净盈亏 {total-expense:+,}')
        hammer=self.close
        if self.won is False and total is not None and net is not None and self.costs is not None and self.last_high:
            share=net+self.costs
            if share>0 and abs(self.last_high-total-4*share)<=4:
                hammer=self.last_high
            elif share==0 and self.step and self.last_high<=total<self.last_high+self.step-4:
                hammer=self.last_high
            if hammer and abs(max(hammer-total,0)/4-share)>1:hammer=None
        if forecast and self.won is False and hammer and self.costs is not None and self.state is not None:
            samples=self.live_samples
            if samples is None and forecast[0][0]!=forecast[0][1]:samples=price_samples(self.state)
            if forecast and forecast[0][0]==forecast[0][1]:
                projected=round(max(0,hammer-forecast[1])/4-self.costs)
            elif samples is not None:
                values,weights,_=samples
                projected=round(float(weights@np.maximum(hammer-values,0))/4-self.costs)
            else:projected=None
            if projected is not None:
                if expected_amount:lines.append(f'{expected_label} {expected_amount}')
                expected_label='落拍净收益期望'
                expected_amount=f'{projected:+,}'
                lines.append(f'终拍成交价 {hammer:,}')
        return lines,expected_label,expected_amount


class Calculator:
    def __init__(self,history_path=None,legacy_path=None):
        self.stop=Event();self.paused=Event()
        self.output=Display('等待拍卖画面')
        self.room_choice=0
        self.live=None
        self.history_path=history_path
        self.last_game=load_replay(history_path)
        self.final_path=history_path.with_name('终拍暂存.json') if history_path else None
        self.last_final=load_replay(self.final_path)
        if legacy_path and (not self.last_game or not self.last_final):
            old=load_replay(legacy_path)
            if old and old[-1].stage=='结算' and old[-1].amount.replace(',','').isdigit():
                if not self.last_game:self.last_game=old
            elif old and not self.last_final:
                self.last_final=tuple(p for p in old if p.stage=='最终拍卖')
                if self.last_final and old[-1].action.startswith('我的出价'):
                    self.last_final=(*self.last_final[:-1],replace(self.last_final[-1],action=old[-1].action))
        self.replay_error=''
        self.reset()

    def reset(self):
        self.refresh=None
        if self.live:self.live.clear()
        self.session=Match()
        self.previous_stage=''
        self.own_role=''
        self.last_seen=''
        self.preview_role=''
        self.previous_reference=None
        self.detected_entry=0
        self.room_candidate=0
        self.previous_fee=None
        self.public_wins=set()
        self.personal_turn=None
        self.shop_until=None
        self.personal_limit=None
        self.personal_used=0
        self.personal_bought={}
        self.board_memory=[]
        self.purchase_history={}
        self.shop_menus={}
        self.last_unmarked=set()
        self.dark_tail=0
        self.miyabi_dark=set()
        self.last_board_phase=None
        self.category_reveals=CategoryReveals()
        self.last_record_marks=[]
        self.reveal_coverage=RevealCoverage()
        self.peak_reveal=PeakReveal()
        self.repeat_reveal=RepeatReveal()
        self.red_clue_seen=False
        self.forecast=None
        self.operator=OperatorBid()
        self.receipt_total=None
        self.receipt_net=None
        self.review_role=''
        self.review_entry=0
        self.round_views={}
        self.clue_notice=''
        self.notice_categories=()

    def next_game(self):
        self.reset()

    def archive(self,receipt):
        if self.receipt_total is None:return
        if not self.round_views and self.last_game and self.last_game[-1].amount==receipt.amount and (
            len(self.last_game)>1 or self.last_game[-1].price_delta and not receipt.price_delta
        ):return
        pages=(*self.round_views.values(),receipt)
        if pages==self.last_game and not self.replay_error:return
        self.last_game=pages
        self.save_pages(self.history_path,pages)

    def save_pages(self,path,pages):
        if path is not None:
            try:
                write_replay(path,pages)
                self.replay_error=''
            except OSError:
                self.replay_error='回溯仅保存在本次运行，写入磁盘失败'

    def personal_offers(self,turn,offers):
        if self.personal_turn!=turn:
            self.personal_turn=turn
            self.shop_until=None
            self.personal_limit=None
            self.personal_used=0
            self.personal_bought={}
        rows=[dict(o) for o in offers]
        count=next(((o['purchase_limit']-o['remaining_purchases'],o['purchase_limit']) for o in rows
                    if o.get('purchase_limit') and o.get('remaining_purchases') is not None),None)
        if count:
            self.personal_used,self.personal_limit=count
            if self.personal_used==0:self.personal_bought.clear()
        for o in rows:
            slot=o['slot']
            if o.get('buy_enabled') or count and count[0]==0 or (
                o.get('id') and self.personal_bought.get(slot) and o['id']!=self.personal_bought[slot]):
                self.personal_bought.pop(slot,None)
            if o.get('buy_enabled') or count and count[0]==0:o['obtained']=False
            if o.get('obtained'):
                self.personal_bought[slot]=o.get('id') or self.personal_bought.get(slot)
        if count and len(self.personal_bought)>count[0]:
            self.personal_bought={o['slot']:o.get('id') for o in rows if o.get('obtained')}
            if len(self.personal_bought)>count[0]:
                self.personal_bought.clear()
                for o in rows:o['obtained']=False
        for o in rows:
            slot=o['slot']
            if slot in self.personal_bought:
                o.update(obtained=True,id=o.get('id') or self.personal_bought[slot])
        if count is None:
            self.personal_used=len(self.personal_bought) if len(rows)==3 and all(
                o.get('buy_enabled') or o.get('obtained') for o in rows) else max(self.personal_used,len(self.personal_bought))
        if self.personal_limit is not None:
            for o in rows:
                remaining=max(0,self.personal_limit-self.personal_used)
                o.update(remaining_purchases=remaining,purchase_limit=self.personal_limit)
                if not remaining:o['locked']=True
        return rows

    def settlement(self,r):
        if self.previous_stage!='结算':
            snapshot=self.forecast,self.operator,self.own_role,self.room_choice or self.detected_entry
            views=self.round_views
            self.reset()
            self.round_views=views
            self.forecast,self.operator,self.review_role,self.review_entry=snapshot
            self.previous_stage='结算'
        if r.get('final_ready') and r.get('total') is not None:
            self.receipt_total=r['total']
            if r.get('net') is not None:self.receipt_net=r['net']
            if r.get('own_won') is not None:self.operator.won=r['own_won']
            if r.get('own_expense') is not None:self.operator.expense=r['own_expense']
        total=self.receipt_total
        if total is None:
            if r.get('warehouse_visible'):
                return Display('结算',self.review_role,'正在核对结算金额','—',
                               action='已看到仓储，正在核对盲盒价值、获拍者花费和收益。',entry=self.review_entry)
            return Display('结算',self.review_role,'等待仓储展开','—',
                           action='仓储展开并核对金额后，自动显示最终结果。',entry=self.review_entry)
        comparison=[]
        price_delta=''
        if self.forecast:
            band,center=self.forecast
            text='拍前估值 '+span(band)
            if total is not None:
                low,high=band
                if total<low:text+=f' · 低于下限 {low-total:,}'
                elif high is not None and total>high:text+=f' · 高于上限 {total-high:,}'
                elif high is not None:text+=' · 命中区间'
                else:text+=' · 达到下限'
            comparison.append(text)
            if total is not None:
                price_delta=f'{total-center:+,}'
                comparison.append(f'拍前参考值 {center:,}')
        result,label,expected=self.operator.compare(self.forecast,total,self.receipt_net)
        if total is not None:
            if self.operator.grid_candidates:
                actual=next((n for n,v in self.operator.grid_candidates if v==total),None)
                comparison.insert(0,f'命中格均价候选 · 实际占 {actual} 格' if actual else '实价与拍前格均价候选不符')
            else:comparison.insert(0,settled_band(self.operator.distribution,total))
        receipt=Display('结算',self.review_role,'结算藏品总值',
                       f'{total:,}' if total is not None else '—',
                       action='\n'.join(result+comparison),entry=self.review_entry,expectation_label=label,
                       expectation_amount=expected,price_delta=price_delta,actual_net=self.receipt_net)
        self.archive(receipt)
        return receipt

    def feed(self,r):
        started=r.get('_read_started',time.monotonic()) if r else time.monotonic()
        self.refresh=None
        if r is None:return self.settlement({}) if self.previous_stage=='结算' else Display('等待拍卖画面')
        stage=r['stage']
        if stage=='结算':return self.settlement(r)
        if self.previous_stage=='结算':
            if stage not in ('选场','角色选择','线索购买','公共线索','线索拍卖'):
                return self.settlement({})
            self.reset()
        if stage in ('选场','角色选择'):
            if self.previous_stage!=stage:self.next_game()
            self.preview_role=r.get('selected','') if stage=='角色选择' else ''
            self.previous_stage=stage
            return Display(stage,self.preview_role)
        s=self.session
        fee=r.get('fee')
        if stage in ('线索购买','线索拍卖','公共线索') and not r.get('turn') and fee and fee==self.previous_fee:
            rooms=(self.room_choice or self.detected_entry,) if self.room_choice or self.detected_entry else ROOMS
            turns={t for e in rooms for t in (2,3,4) if fee==e*(5-t)}
            if len(turns)==1:r=dict(r,turn=turns.pop())
        self.previous_fee=fee
        if r.get('turn') and ((s.turn and r['turn']<s.turn) or
            (r['turn']==1 and stage=='线索购买' and (self.previous_stage=='最终拍卖' or
             s.spent is not None and r.get('spent') is not None and r['spent']<s.spent))):
            self.next_game();s=self.session;self.preview_role=''
        self.previous_stage=stage
        signal={250000:50000,500000:100000}.get(r.get('final',{}).get('step'))
        if not signal and r.get('turn') in (2,3,4) and r.get('fee'):
            unit=5-r['turn']
            signal=next((e for e in ROOMS if r['fee']==e*unit),None)
        if not signal and stage=='线索购买':
            prices={o['cost'] for o in r.get('offers',[]) if o.get('cost')}
            if len(prices)==1:signal={3000:50000,6000:100000}.get(prices.pop())
        if signal and self.room_candidate==signal:self.detected_entry=signal
        self.room_candidate=signal
        entry=self.room_choice or self.detected_entry
        name=(r.get('roles') or [''])[0]
        if name and name==self.last_seen and name in ROLES:
            if self.own_role and self.own_role!=name:
                self.category_reveals=CategoryReveals()
                self.miyabi_dark.clear()
            self.own_role=name
        self.last_seen=name
        # Only confirmed self/public observations enter the per-game state.
        reference=r.get('reference')
        stable_reference=reference if reference and reference==self.previous_reference else None
        self.previous_reference=reference
        raw_marks=r.get('marks')
        marks=usable_marks(raw_marks) if raw_marks is not None else None
        rejected=len(raw_marks)-len(marks) if marks is not None else 0
        clean=dict(r,manual_roles=[self.own_role,'','',''],reference=stable_reference,early_role='',offers=[],
                   marks=marks,
                   stats=[f for f in r.get('stats',[]) if f.get('owner','1P') in ('1P','公共')])
        previous=s.previous
        previous_notice=s.read_notice
        previous_stats=dict(s.stats)
        s.ingest(clean,restart=False)
        fresh=s.marks if marks is not None and marks==previous else stable_tiles(previous,marks)
        phase=(stage,s.turn)
        unmarked=set(map(tuple,r.get('unmarked_cells',())))
        stable_dark=set()
        same_phase=phase==self.last_board_phase or self.last_board_phase==(stage,0)
        if not same_phase:self.dark_tail=0
        if s.rows and same_phase and 'unmarked_cells' in r:
            stable_dark=unmarked & self.last_unmarked
            self.dark_tail=0
            for y in range(s.rows,0,-1):
                if not all((x,y) in stable_dark for x in range(1,13)):break
                self.dark_tail+=1
        if fresh:
            occupied=set().union(*(tile_cells(m) for m in fresh))
            if same_phase:
                blank=(unmarked & self.last_unmarked)-occupied
                if self.own_role=='雅' and (s.turn or 0)>=3:self.miyabi_dark.update(blank)
                lost=[m for m in self.board_memory if m.get('q') in ('S','Z') and not m.get('id') and tile_cells(m)<=blank]
                if lost:
                    self.board_memory=[m for m in self.board_memory if m not in lost]
        self.last_unmarked=unmarked
        self.last_board_phase=phase
        if fresh:self.board_memory=remember_tiles(self.board_memory,fresh)
        record_marks=usable_marks(r.get('record_marks',[]))
        confirmed_icons=stable_tiles(self.last_record_marks,record_marks)
        self.last_record_marks=record_marks
        if confirmed_icons:self.board_memory=remember_tiles(self.board_memory,confirmed_icons)
        eligible_stage=stage in ('线索购买','线索拍卖')
        public=stage=='线索拍卖'
        market_key=(s.turn,stage)
        last_menu=self.shop_menus.get(market_key,())
        if eligible_stage and last_menu:
            old_ids={q['slot']:q['cid'] for q in last_menu if q['cid'] in TEXT}
            if any(o.get('id') in TEXT and o['slot'] in old_ids and o['id']!=old_ids[o['slot']]
                   for o in r.get('offers',())):
                last_menu=()
            else:
                r=dict(r,offers=[dict(o,id=o.get('id') or old_ids.get(o['slot'])) for o in r.get('offers',())])
        if stage=='线索购买':
            r=dict(r,offers=self.personal_offers(s.turn,r.get('offers',[])))
            if r.get('shop_seconds') is not None:
                self.shop_until=r.get('captured',time.monotonic())+r['shop_seconds']
        else:self.shop_until=None
        own_public=[o for o in r.get('offers',()) if o.get('who')==1] if public else []
        if any(o.get('won') for o in own_public):self.public_wins.add(s.turn)
        if eligible_stage:
            for offer in r.get('offers',[]):
                key=(s.turn,stage,offer['slot'])
                if stage=='线索购买' and (offer.get('buy_enabled') or offer.get('remaining_purchases') is not None
                                            and offer.get('remaining_purchases')==offer.get('purchase_limit')):
                    self.purchase_history.pop(key,None)
                received=offer.get('obtained') if not public else offer.get('won') and offer.get('who')==1
                if received and offer.get('id') in TEXT:self.purchase_history[key]=offer['id']
        tracker=self.category_reveals
        previous_awards=len(tracker.awards)
        acquired=[TEXT[o['id']] for o in r.get('offers',()) if o.get('id') in TEXT and
                  ((stage=='线索购买' and o.get('obtained')) or
                   (stage=='线索拍卖' and o.get('won') and o.get('who')==1))]
        tracker.observe(dict(r,awarded_reveals=acquired,board_complete=r.get('board_complete') and not rejected),
                        self.own_role,s.turn,marks,self.board_memory)
        if len(tracker.awards)>previous_awards:
            source,text,self.notice_categories=tracker.last_award
            self.clue_notice='已读取'+source+'线索　'+text.rstrip('。.')
        elif s.read_notice and s.read_notice!=previous_notice:
            source={'线索购买':'个人','线索拍卖':'竞拍','公共线索':'公共'}.get(stage,'')
            for key,stat in s.stats.items():
                if previous_stats.get(key)==stat:continue
                if stat.get('source')=='技能记录':source='角色'
                elif stage=='线索记录':source=stat.get('record_source') or ('公共' if stat.get('owner')=='公共' else '个人')
            content=s.read_notice.split('　',1)[-1]
            same_record=(stage=='线索记录' and s.stats==previous_stats and self.notice_categories and
                         tracker.last_award and tracker.last_award[1] in r.get('skill_text',()))
            if not same_record and (not self.notice_categories or content.rstrip('。.')!=self.clue_notice.split('　',1)[-1]):
                self.clue_notice='已读取'+source+'线索　'+content.rstrip('。.')
                self.notice_categories=()
        coverage=self.reveal_coverage
        complete=bool(r.get('board_complete') and not rejected and marks is not None and marks==previous)
        coverage.observe(r,s.turn,marks,complete)
        self.peak_reveal.observe(r,s.turn,marks,complete,TEXT,self.own_role)
        self.repeat_reveal.observe(r,s.turn,marks,complete,TEXT)
        direct_stats=list(s.stats.values())
        if not self.red_clue_seen:
            self.red_clue_seen=bool(r.get('red_clue_visible') or
                any(o.get('red_clue_visible') or o.get('id') in RED_CLUES for o in r.get('offers',())) or
                any(names_red_grade(t) for t in (*r.get('text',()),*r.get('confirmed_text',()),*r.get('skill_text',()),
                                                  *r.get('confirmed_reveals',()))) or
                any(f['scope']=='Z' and float(f['value'])>0 for f in direct_stats))
        grade=self.peak_reveal.grade
        peak_ranks={GRADES.index(grade)} if grade else self.peak_reveal.outline.ranks
        if len(peak_ranks)<len(GRADES) and not any(f['scope']=='全部' and f['kind']=='最高品质' for f in direct_stats):
            highest=max((GRADES.index(q) for m in self.board_memory if (q:=resolve_outline_grade(m).get('q'))),default=0)
            possible=[rank for rank in peak_ranks if rank>=highest]
            if possible:
                fact=dict(scope='全部',kind='最高品质',value=str(min(possible)))
                if min(possible)!=max(possible):fact['upper']=str(max(possible))
                direct_stats.append(fact)
        # Z is the highest grade. Conditioning on that rank requires a real
        # red item in both the catalog solver and every simulated warehouse.
        if self.red_clue_seen:
            red_rank=GRADES.index('Z')
            peak=[f for f in direct_stats if f['scope']=='全部' and f['kind']=='最高品质']
            excludes_red=any(float(f.get('upper',f['value']))<red_rank for f in peak) or any(
                f['scope']=='Z' and f['kind'] in ('件数','占格','总价') and float(f.get('upper',f['value']))==0
                for f in direct_stats)
            if not excludes_red and not any(float(f['value'])==red_rank for f in peak):
                direct_stats.append(dict(scope='全部',kind='最高品质',value=str(red_rank)))
        direct_stats=with_peak_counts(direct_stats)
        # A numeric receipt or a newly observed item takes precedence over a
        # count inferred from a repeat. Check the largest-size claims together.
        counts=self.repeat_reveal.counts
        for scopes in (('Z',),('全部',),tuple(k for k in counts if k.endswith('格'))):
            extra=[dict(scope=k,kind='件数',value=counts[k]) for k in scopes if k in counts]
            if not extra:continue
            check=state_for(direct_stats+extra,self.board_memory,s.rows,entry=entry)
            if bounds(check[0],with_outlines(check[1],check[5]),s.rows,check[5].free_caps if check[5] else (),check_only=True):
                direct_stats.extend(extra)
            else:
                for k in scopes:counts.pop(k,None)
        active_marks,inferred_stats,category_rows=tracker.infer(self.board_memory,direct_stats)
        gap_notes=[]
        if self.own_role=='雅' and (s.turn or 0)>=3:
            active_marks=miyabi_outlines(active_marks)
            excluded={f['scope'] for f in inferred_stats if f['kind']=='件数' and f['scope'] in ('S','Z')
                      and float(f.get('upper',f['value']))==sum(m.get('q')==f['scope'] for m in active_marks)}
            gap_facts,gap_notes=miyabi_gaps(active_marks,s.rows,self.miyabi_dark,[g for g in ('S','Z') if g not in excluded],
                                            inferred_stats,coverage.covered_count)
            inferred_stats=[*inferred_stats,*gap_facts]
        forecast_turn=s.turn or (2 if stage=='最终拍卖' else 0)
        def board_state(stats,marks):
            return state_for(stats,marks,s.rows,s.ref,entry,self.dark_tail,forecast_turn,self.own_role,stable_dark,
                             sum(coverage.awards.values()),coverage.covered_count)
        state=board_state(inferred_stats,active_marks)
        if apply_position_facts(state,active_marks,category_rows,direct_stats):
            state=board_state(inferred_stats,active_marks)
        active_marks=[resolve_outline_grade(m) for m in active_marks]
        active_marks,positions=partial_candidates(active_marks,s.rows,self.own_role,s.turn or 0,
                                                  inferred_stats,bank(sample_key(state))['item_weight'])
        if positions:state=board_state(inferred_stats,active_marks)
        if self.own_role=='雅' and (s.turn or 0)>=3 and state[5] and state[5].covered_count is not None:
            area=covered_area(state)
            low_areas={k:int(a) for k,a,b in state[1] if a==b and k in ('C/占格','B/占格','A/占格')}
            if area and area[0]==area[1] and len(low_areas)==3:
                high_area=area[0]-sum(low_areas.values())
                inferred_stats=[*inferred_stats,dict(scope='金红',kind='占格',value=high_area)]
                state=board_state(inferred_stats,active_marks)
        def evaluate(st):return valuation(st,preview=self.live is not None)
        caption,interval,limits=evaluate(state)
        if caption=='已读线索冲突' and (active_marks or inferred_stats):
            gap_notes=[]
            # An ambiguous tile assignment must not erase a separately
            # completed census. Prefer those counts with the direct board.
            candidates=[self.board_memory]
            if r.get('board_complete') and marks and marks==previous and not rejected and fresh!=self.board_memory:
                candidates.append(fresh)
            census=[f for f in inferred_stats if f['kind']=='件数' and
                    tracker.counted.get(f['scope'])==float(f['value'])==float(f.get('upper',f['value']))]
            alternatives=[(stats,subset) for stats in ([direct_stats+census,direct_stats] if census else [direct_stats])
                          for subset in candidates]
            for stats,subset in alternatives:
                alternative=board_state(stats,subset)
                check=evaluate(alternative)
                if check[0]!='已读线索冲突':
                    self.board_memory=list(subset)
                    active_marks,state=subset,alternative
                    category_rows=[];positions=[]
                    caption,interval,limits=check
                    break
            else:
                active_marks=self.board_memory
                state=state_for(direct_stats,active_marks,s.rows,s.ref,entry,turn=forecast_turn)
                category_rows=[];positions=[]
        pairs=grid_totals(state) if interval else None
        prior=None
        job=None
        if self.live:
            search=state.space and limits and caption not in ('线索已确定','全箱格均速算','已读线索冲突')
            if search and state.turn<2:
                prior=price_distribution(state,prior_only=True)
            job=self.live.request(state if search else None,limits,started)
        ranking_state=state if caption!='已读线索冲突' else state_for([],active_marks,s.rows,s.ref,entry,turn=forecast_turn)
        quotes=offers_for(dict(r,public_used=s.turn in self.public_wins,category_coverage=tracker.promised,
                               purchase_history=tuple(self.purchase_history.values())),
                          s,ranking_state,limits,marks=active_marks) if eligible_stage else []
        offers=r.get('offers',[])
        ranked=shop_rows(offers,quotes,last_menu) if eligible_stage else []
        if eligible_stage and ranked:self.shop_menus[market_key]=ranked
        cards=tuple((f"{q['slot']} 号　{q['name']}",'免费' if q['cost']==0 else amount(q['cost']),q['rank'])
                    for q in ranked)
        evidence=f'已见 {len(active_marks)} 件　·　数值线索 {len(s.stats)} 条'
        if limits:evidence+='\n盘面与线索可证下限 '+f'{limits[0]:,}'
        if s.ref:
            evidence+='\n游戏参考 '+span(s.ref)
            if limits and limits[1] is not None and limits[1]<s.ref[0]:evidence+=' · 与已知价值冲突，采用线索'
        if s.read_notice:evidence+='\n'+s.read_notice.split('　',1)[-1]
        quick=quick_board_value(state) if job and not prior else None
        if stage=='最终拍卖':self.operator.observe(r.get('final',{}),entry,s.final_expenses())
        def render(result,caption=caption,interval=interval,evidence=evidence):
            if result and not prior and not result.band and interval and state.reference:
                low=max(interval[0],state.reference[0])
                high=min(interval[1],state.reference[1]) if interval[1] is not None else state.reference[1]
                if low<=high:
                    interval=(low,high)
                    caption='按游戏参考暂估'
            if result and result.band and not prior:
                interval=result.band
                caption='本盘模拟' if result.distribution else '已算组合范围'
            display_caption='藏品总值' if caption=='线索已确定' else '预计藏品总值'
            if caption=='已算组合范围':
                display_caption='本盘可行组合示例' if interval[0]==interval[1] else '本盘已算组合的总值范围'
            if caption=='线索可行范围':display_caption='藏品总值可行边界 · 样本不足'
            if caption=='盘面与线索边界':display_caption='盘面与线索可证范围'
            if caption.startswith('已读格均价'):display_caption=caption
            distribution=prior
            if result and prior and result.distribution:
                pct=trial_hit_rate(result.samples,prior.mean)
                if pct is not None:distribution=replace(prior,reliability_pct=pct,reliability_source='本盘模拟')
            elif result and not prior:distribution=result.distribution
            elif not result and interval and caption not in ('盘面与线索边界','全箱格均速算'):
                distribution=price_distribution(state,prior_only=self.live is not None and state.turn<2)
            if not distribution and caption in ('按游戏参考暂估','游戏参考区间'):
                display_caption='游戏参考范围' if interval==tuple(s.ref or ()) else '盘面与游戏参考范围'
            main_amount=span(interval)
            if result and not result.band and quick is not None:
                display_caption='本盘快速估值'
                main_amount=f'{quick:,}'
                evidence+='\n按当前轮廓、数值线索与图鉴权重暂估'
            if pairs:
                display_caption='全箱格均价 · 候选总价' if len(pairs)>1 else '全箱格均价 · 总价已确定'
                if len(pairs)<=3:main_amount=' / '.join(f'{v:,}' for _,v in pairs)
                if len(pairs)<=8:
                    details='、'.join(f'{n} 格 {v:,}' for n,v in pairs)
                else:
                    details=f'{len(pairs)} 个候选，占格数 '+'、'.join(str(n) for n,v in pairs)
                evidence='按占格反推　'+details+'\n'+evidence
            if distribution and caption!='线索已确定':
                display_caption='预计藏品总值 · 期望'
                main_amount=f'{distribution.mean:,}'
                evidence+='\n拍前估值区间 '+span(interval)
            status=(f'第 {s.turn} 回合 · ' if s.turn and stage!='最终拍卖' else '')+stage
            role=self.own_role or self.preview_role
            action=''
            if caption=='已读线索冲突':action='线索冲突，请核对'
            if stage=='线索购买':
                if self.personal_limit is not None:
                    status+=f'　{self.personal_used}/{self.personal_limit}'
                if quotes and quotes[0].get('eligible') and self.personal_limit and self.personal_limit-self.personal_used>1:
                    action=f"先选 {quotes[0]['slot']} 号 · 读取结果后重排"
            center=None
            self.operator.grid_candidates=pairs or ()
            forecast_available=interval and (distribution is not None or state.turn<2 and not pairs)
            self.operator.live_samples=result.samples if result and distribution and not prior else None
            if forecast_available:
                center=distribution.mean if distribution else forecast_center(interval,caption)
                self.forecast=(interval,center)
                self.operator.state=state if distribution else None
                self.operator.distribution=distribution
            elif quick is not None:
                self.forecast=(limits,quick)
                self.operator.state=None
                self.operator.distribution=None
            elif state.turn>=2 or pairs or caption=='已读线索冲突':
                self.forecast=None
                self.operator.state=None if self.live or caption=='已读线索冲突' else state
                self.operator.distribution=None
            if stage=='最终拍卖':
                quote_interval,quote_caption=(interval,caption) if forecast_available else (limits,'仅按已证下限')
                quote=final_quote(quote_interval,quote_caption,entry,r.get('final',{}),s.final_expenses(),s.wallet,center)
                if caption!='已读线索冲突':action=quote.text
            allow_located=not pairs and (not job or bool(result.distribution))
            occupancy=space_estimate(state,allow_located) if caption!='已读线索冲突' else None
            space_text=''
            if occupancy:
                cap,used,hidden,empty=occupancy
                packed=sum(state[5].right_edges)
                contour=min(sum(state[5].outer_edges),cap-empty[0])
                space_text=f'预计占 {table_span(cap-empty[1],cap-empty[0])}/{cap} 格　·　预计空 {table_span(*empty)} 格'
                if covered_area(state) is not None:
                    if empty[0]==empty[1] and cap-empty[0]==used:
                        space_text=covered_space_text(used,cap)
                    else:
                        space_text+=f'　·　预计另藏 0 件，未揭示占格 {table_span(max(0,cap-empty[1]-used),max(0,cap-empty[0]-used))} 格'
                if pairs:
                    likely=[(n,v) for n,v in pairs if cap-empty[1]<=n<=cap-empty[0]]
                    if 0<len(likely)<=6 and len(pairs)>1:
                        space_text+='\n预计占格内　'+'、'.join(f'{n} 格 {v:,}' for n,v in likely)
                tail=tail_distribution(state,allow_located)
                if tail is not None:
                    first=s.rows-state[5].dark_tail+1
                    label=f'第 {first}–{s.rows} 行' if first!=s.rows else f'第 {s.rows} 行'
                    space_text+=f'\n最可能占 {tail[3]} 格　·　{label}全空的模型概率约 {tail[0]:.0%}'
                evidence+=f'\n直接已见 {used}/{cap} 格　·　靠左堆叠至少 {packed}/{cap} 格　·　外轮廓约 {contour}/{cap} 格　·　预计还藏 {table_span(*hidden)} 件'
            elif state[5] is not None and state[3]:
                space_text=f'已见占格 {state[5].used}/{12*state[3]}　·　盘面与线索待核对'
            tables=detail_tables(state,ranked,tuple(sorted(set(tracker.promised)|set(tracker.grade_fields))),tuple(sorted(tracker.read_counts.items())))
            if role=='雅' and caption!='已读线索冲突':
                certified={k:int(a) for k,a,b in state[1] if a==b}
                low=[f"{g} {certified[g+'/件数']} 件" for g in 'CBA' if g+'/件数' in certified]
                if low:space_text+='\n星见雅点数　'+'　'.join(low)
                high={k.split('/')[1]:(int(a),int(b)) for k,a,b in state[1] if k.startswith('金红/')}
                if '件数' in high:
                    lo,hi=high['件数']
                    split=[sum(m.get('q')==g for m in active_marks) for g in ('S','Z')]
                    space_text+=f'\n金红合计 {lo} 件' if lo==hi else f'\n金红合计 至少 {lo} 件'
                    if lo!=hi and distribution:
                        samples=(result.samples[0],result.samples[1],None) if result and result.samples is not None else price_samples(state)
                        if samples is not None and samples[2] is not None:
                            counts=bank(sample_key(state))['金红/件数'][samples[2]]
                            typical=weighted_quantiles(counts,samples[1],[.1,.9])
                            space_text+=f' · 模型约 {table_span(*[int(np.clip(round(n),lo,hi)) for n in typical])} 件'
                    if '占格' in high:
                        a,b=high['占格']
                        space_text+=f' · {"" if a==b else "至少 "}{a} 格'
                    space_text+=f'　已定金 {split[0]} 件、红 {split[1]} 件'
                    if lo==hi and lo>sum(split):space_text+=f'，待分色 {lo-sum(split)} 件'
            if caption!='已读线索冲突':
                if 'Z' in self.repeat_reveal.counts:
                    space_text+=f"\n随机线索重复命中　红 {self.repeat_reveal.counts['Z']} 件"
                if '全部' in self.repeat_reveal.counts:
                    space_text+=f"\n随机线索重复命中　全箱 {self.repeat_reveal.counts['全部']} 件"
                largest=next(((k,n) for k,n in self.repeat_reveal.counts.items() if k.endswith('格') and n),None)
                if largest:space_text+=f'\n随机线索重复命中　最大 {largest[0]}，共 {largest[1]} 件'
                grades,_=peak_evidence(state)
                names=dict(zip(GRADES,('绿','蓝','紫','金','红')))
                for k,a,b in state[1]:
                    if k=='全部/最高品质' and a==b:
                        top=GRADES[int(a)]
                        space_text+=f'\n本场最高品质 {names[top]}（{top}）'
                        if top!='Z':space_text+='　·　红 0 件'
                        elif self.red_clue_seen:
                            red_count=next(((lo,hi) for key,lo,hi in state[1] if key=='Z/件数'),None)
                            if red_count and red_count[0]==red_count[1]:space_text+=f'　·　红 {int(red_count[0])} 件'
                            else:
                                lower=max(1,dict(state[2]).get('Z/件数',0),int(red_count[0]) if red_count else 0)
                                space_text+=f'　·　Z级线索，红至少 {lower} 件'
                    elif k=='全部/最高品质' and b<GRADES.index('Z'):
                        space_text+=f'\n本场最高品质至多为{names[GRADES[int(b)]]}　·　红 0 件'
                    if grades and k=='全部/最高品质单件占格' and a==b:
                        space_text+=f'\n线索证实　至少一件 {int(a)} 格'+ '或'.join(names[GRADES[g]] for g in grades)
            valuables,items=valuable_items(self.board_memory,marks or [])
            tables['金红']=(('品质','藏品','位置','图鉴价','依据'),items)
            tables['位置']=(('虚线位置','品类','候选品质','候选占格','模型估计'),positions or [('—','—','—','暂无待判位置','—')])
            if stage=='藏品详情':
                details=r.get('detail_cards',[])
                tables['位置']=(('详情候选','品质','品类','轮廓','图鉴价'),details or [('读取中','—','—','—','—')])
                action=('详情候选　'+'、'.join(f'{name}（{grade}，{price} 币）' for name,grade,_,_,price in details[:2])
                        +(f' 等 {len(details)} 种' if len(details)>2 else '')) if details else '正在读取详情候选'
            for pos,cat,grades,areas,hint in positions:
                if grades in ('S','Z') and areas.count('、')<=1:
                    label='金' if grades=='S' else '红'
                    space_text+=f'\n{pos} {label} · {cat} · 可占 {areas}'
                elif len(positions)==1 and hint.startswith('四格金'):
                    space_text+=f'\n{pos} 可放{hint}'
            if gap_notes:
                space_text+='\n金红空位　'+'　'.join(gap_notes)
            tables['未知品类']=(('位置','品质','轮廓','候选品类','依据'),category_rows or [('—','—','—','暂无待判定藏品','—')])
            for cat,fields in tracker.skill_fields.items():
                shown='、'.join(f for f in ('轮廓','品质','品类') if f in fields)
                evidence+=f'\n{role or "角色"}技能　{cat} · {shown}已揭示'
            other=[c for c in CATEGORIES if c in tracker.promised and c not in tracker.skill_fields]
            if other:evidence+='\n整类已揭示　'+'、'.join(other)
            closed,_=category_inventory(state[0],state[1],sample_key(state))
            if closed and len(closed)<len(CATEGORIES) and distribution:
                evidence+='\n待补未知藏品　'+'、'.join(c for c in CATEGORIES if c not in closed)
            counts={k[:-3]:int(lo) for k,lo,hi in state[1] if k.endswith('/件数') and lo==hi}
            labels={}
            for cat,fields in tracker.promised.items():
                named=[m for m in active_marks if (m.get('cat') or ITEM_BY_ID.get(m.get('id'),{}).get('cat'))==cat]
                if cat in counts:label=f'{cat} {counts[cat]} 件'
                elif cat in tracker.read_counts:label=f'{cat} 已点 {tracker.read_counts[cat]} 件，待核全盘'
                else:continue
                if {'品类','品质'}<=fields and named and len(named)==counts.get(cat) and all(m.get('q') for m in named):
                    colors=zip('ZSABC','红金紫蓝绿')
                    breakdown=[f'{color}{n}' for grade,color in colors if (n:=sum(m['q']==grade for m in named))]
                    label+='（'+'、'.join(breakdown)+'）'
                labels[cat]=label
            counted_labels=list(labels.values())
            if counted_labels:evidence+='\n按品类点数　'+'　'.join(counted_labels)
            notice=self.clue_notice
            details=[labels[c] for c in self.notice_categories if c in labels]
            if role=='南宫羽':
                role_counts=[labels[c] for c in ('珠宝饰品','收藏纪念') if c in labels]
                if role_counts:space_text+='\n南宫羽点数　'+'　'.join(role_counts)
            other_counts=[labels[c] for c in labels if role!='南宫羽' or c not in ('珠宝饰品','收藏纪念')]
            if other_counts:space_text+='\n品类点数　'+'　'.join(other_counts)
            if details:notice+='\n'+'　'.join(details)
            source=distribution.reliability_source if distribution else ''
            accepted=None
            if result and not distribution:
                accepted=len(result.samples[0]) if result.samples is not None else 0
                source=('本盘组合已结算' if result.finished else '本盘组合计算中')
                if result.failed:source='本盘推演中断'
            elif state.turn>=2 and not distribution and interval and not pairs and not self.live:
                source='等待读取盘面' if not state.tiles else '本盘模拟'
                trials=board_price_trials(state,True)
                accepted=len(trials[0]) if trials is not None else 0
            view=Display(status,role,display_caption,main_amount,evidence,cards,action=action,space=space_text,
                         tables=tables,entry=entry,shop_until=self.shop_until,valuables=valuables,clue_notice=notice,
                         bands=ranked_bands(distribution),reliability_pct=distribution.reliability_pct if distribution else None,
                         reliability_tolerance_pct=FORECAST_TOLERANCE_PCT if distribution else None,
                         reliability_source=source,accepted_trials=accepted)
            if eligible_stage or stage in ('公共线索','最终拍卖'):
                self.round_views[(s.turn,stage)]=replace(view,shop_until=None)
            if stage=='最终拍卖' and (interval or self.operator.submitted is not None):
                bid=self.operator.submitted
                action='\n'.join(filter(None,(f'我的出价 {bid:,}' if bid is not None else '',view.action)))
                final=replace(view,action=action,shop_until=None)
                self.round_views[(s.turn,stage)]=final
                if (final,)!=self.last_final or self.replay_error:
                    self.last_final=(final,)
                    self.save_pages(self.final_path,self.last_final)
            return view
        if job:
            result=job.current()
            self.refresh=(job,result,render)
            return render(result)
        return render(None)

    def refresh_forecast(self):
        if self.refresh:
            job,previous,render=self.refresh
            result=job.current()
            if result is not previous:
                self.refresh=(job,result,render)
                self.output=render(result)

    def run(self):
        self.live=LiveForecast()
        source=GameSource(minimum_update_interval=75)
        stamp_used=0;last_lookup=0;hwnd=None;attached=0;last_game_frame=0
        try:
            vision=CalculatorVision()
            while not self.stop.wait(.04):
                if self.paused.is_set():continue
                now=time.monotonic()
                if now-last_lookup>1:
                    found=find_game()
                    if found!=hwnd and hwnd:
                        source.close();self.reset();self.preview_role=''
                    hwnd=found;last_lookup=now
                if not hwnd or u.IsIconic(hwnd):
                    if source.control:source.close()
                    self.output=Display('游戏已最小化' if hwnd else '等待游戏窗口');continue
                if source.window!=hwnd:
                    try:source.attach(hwnd)
                    except (OSError,RuntimeError):
                        self.output=Display('正在连接游戏窗口');self.stop.wait(.6);continue
                    attached=now;stamp_used=0
                self.refresh_forecast()
                image,stamp=source.read()
                if (stamp_used and stamp==stamp_used and self.previous_stage=='结算' and self.receipt_total is None
                        and now-max(stamp,attached)>.55):
                    # A static receipt may stop generating capture events.
                    # Reopen capture for a fresh frame instead of confirming a cached image.
                    source.close()
                    continue
                if image is None or now-stamp>2:
                    if now-max(attached,stamp)>6:source.close()
                    if self.previous_stage=='结算' and self.output.stage=='结算':continue
                    if image is not None and stamp==stamp_used and self.output.amount!='—':continue
                    self.output=Display('等待读取画面');continue
                if stamp!=stamp_used:
                    frame=vision.inspect(image,game_window=True)
                    if frame is not None:
                        frame['captured']=stamp
                        frame['_read_started']=now
                        self.output=self.feed(frame);last_game_frame=now
                    elif self.previous_stage=='结算':
                        self.output=self.settlement({})
                    elif now-last_game_frame<=2 and (self.output.cards or self.output.amount!='—'):
                        self.refresh=None
                        self.output=replace(self.output,stage='上一帧',action='')
                    else:
                        self.refresh=None
                        self.output=Display('等待拍卖画面')
                    stamp_used=stamp
        except Exception as e:self.output=Display('读取已停止',note=str(e)[:120])
        finally:
            self.live.close()
            source.close()


class Panel:
    def __init__(self,root,reader,preferences=None):
        self.root=root;self.reader=reader;self.last=None
        self.review_pages=()
        self.review_mode=''
        self.review_index=0
        body=self.body=tk.Frame(root,bg=hud.BG,padx=12,pady=8);body.pack(fill='both',expand=True)
        header=tk.Frame(body,bg=hud.BG);header.pack(fill='x')
        self.role=self.label(header,hud.LIME,11);self.role.pack(side='left')
        self.status=self.label(header,hud.MUTED,10);self.status.pack(side='right')
        self.room_name=tk.StringVar(value='自动选场')
        picker=tk.Menubutton(header,textvariable=self.room_name,bg=hud.PANEL,fg=hud.TEXT,bd=0,padx=5,
                             indicatoron=True,font=(hud.UI,9),cursor='hand2',activebackground=hud.EDGE)
        menu=tk.Menu(picker,tearoff=0)
        for entry,name in [(0,'自动选场'),*((e,r[0]) for e,r in ROOMS.items())]:
            menu.add_command(label=name,command=lambda e=entry:self.choose_room(e))
        picker.configure(menu=menu);picker.pack(side='left',padx=6)
        self.picker=picker
        self.review_button=tk.Button(body,text='上局结算',command=self.toggle_review,font=(hud.UI,11,'bold'),
                                     bg=hud.EDGE,fg=hud.TEXT,activebackground=hud.MUTED,activeforeground=hud.INK,
                                     bd=0,pady=5,cursor='hand2',takefocus=True)
        self.review_button.pack(fill='x',pady=(4,0))
        root.bind('<F8>',lambda event:self.toggle_review())
        self.review_bar=tk.Frame(body,bg=hud.PANEL)
        self.earlier=tk.Button(self.review_bar,text='‹ 上一阶段',command=lambda:self.step_review(-1),bg=hud.PANEL,fg=hud.TEXT,bd=0)
        self.earlier.pack(side='left')
        self.later=tk.Button(self.review_bar,text='下一阶段 ›',command=lambda:self.step_review(1),bg=hud.PANEL,fg=hud.TEXT,bd=0)
        self.later.pack(side='right')
        self.switch_review=tk.Button(self.review_bar,text='终拍暂存',command=self.switch_record,bg=hud.PANEL,fg=hud.MINT,bd=0)
        self.switch_review.pack(side='right')
        self.page_number=self.label(self.review_bar,hud.MUTED,9);self.page_number.config(anchor='center',bg=hud.PANEL)
        self.page_number.pack(fill='x',expand=True)
        self.totals=tk.Frame(body,bg=hud.BG);self.totals.pack(fill='x',pady=(8,0))
        self.caption=self.label(self.totals,hud.TEXT,10);self.caption.pack(fill='x')
        self.amount=self.label(self.totals,hud.LIME,20);self.amount.pack(fill='x')
        self.price_delta=self.label(self.totals,hud.RARITY['Z'],15)
        self.price_delta.configure(font=(hud.UI,15,'bold'))
        self.actual_result=self.label(self.totals,hud.TEXT,15)
        self.actual_result.configure(font=(hud.UI,15,'bold'))
        self.mean_line=tk.Frame(self.totals,bg=hud.BG)
        self.mean_label=self.label(self.mean_line,hud.TEXT,10);self.mean_label.pack(side='left')
        self.mean_number=self.label(self.mean_line,hud.LIME,17)
        self.mean_number.config(font=(hud.NUM,18,'bold'))
        self.mean_number.pack(side='left',padx=(6,0))
        self.reliability=self.label(self.totals,hud.TEXT,10)
        self.other_bands=self.label(self.totals,hud.MUTED,9)
        self.band_font=font.Font(font=self.other_bands['font'])
        self.price_font=font.Font(family=hud.NUM,size=20,weight='bold')
        self.amount.configure(font=self.price_font)
        self.action=self.label(body,hud.AMBER,10);self.action.pack(fill='x')
        self.read_feedback=self.label(body,hud.LIME,10)
        self.shop=tk.Frame(body,bg=hud.BG)
        self.shop.columnconfigure(0,weight=1)
        self.shop_labels=[]
        for i in range(3):
            title=self.label(self.shop,hud.TEXT,10)
            price=self.label(self.shop,hud.TEXT,9)
            reason=self.label(self.shop,hud.MUTED,9)
            title.grid(row=i,column=0,sticky='w',padx=(0,5))
            price.grid(row=i,column=1,sticky='e',padx=(0,6))
            reason.grid(row=i,column=2,sticky='w')
            self.shop_labels.append((title,price,reason))
        self.space=self.label(body,hud.MUTED,9);self.space.pack(fill='x')
        self.valuable_labels={g:self.label(body,hud.RARITY[g],10) for g in ('Z','S')}
        self.details=tk.Frame(body,bg=hud.BG)
        self.evidence=self.label(self.details,hud.MUTED,9);self.evidence.pack(fill='x')
        self.tables=LiveTables(self.details,hud.BG,titles=TABLE_TITLES)
        for button in self.tables.buttons.values():button.configure(padx=4)
        self.tables.pack(fill='x');self.tables.fold.pack_forget()
        self.details.bind('<<LiveTableChanged>>',lambda _:self.resize())
        self.tables.bind('<<LiveTableChanged>>',lambda _:self.resize())
        # Keep the controls on a solid input surface. Windows passes clicks
        # through pixels painted in the main window's transparent colour.
        foot=tk.Frame(body,bg=hud.PANEL);foot.pack(fill='x')
        self.opened=False
        self.detail_button=tk.Button(foot,text='表格 ▾',command=self.fold,bg=hud.PANEL,fg=hud.TEXT,bd=0,padx=6)
        self.detail_button.pack(side='left',fill='y')
        self.foot=foot
        self.pause=tk.Button(foot,text='暂停',command=self.toggle,bg=hud.PANEL,fg=hud.TEXT,bd=0,padx=6)
        self.pause.pack(side='right',fill='y')
        self.backdrop=CalculatorBackdrop(root,self.tables.table,preferences)
        self.auto_dock=tk.BooleanVar(root,self.backdrop.auto_dock)
        self.dock_toggle=tk.Checkbutton(header,text='自动贴边',variable=self.auto_dock,command=self.toggle_dock,
                                        font=(hud.UI,9),bg=hud.PANEL,fg=hud.TEXT,selectcolor=hud.PANEL,
                                        activebackground=hud.EDGE,activeforeground=hud.TEXT,bd=0,cursor='hand2')
        self.dock_toggle.pack(side='left')
        self.show_clues=tk.BooleanVar(root,self.backdrop.show_recommendations)
        self.clue_toggle=tk.Checkbutton(foot,text='线索推荐',variable=self.show_clues,command=self.toggle_clues,
                                        font=(hud.UI,9),bg=hud.PANEL,fg=hud.TEXT,selectcolor=hud.PANEL,
                                        activebackground=hud.EDGE,activeforeground=hud.TEXT,bd=0,cursor='hand2')
        self.clue_toggle.pack(side='left',fill='y',padx=(3,0))
        self.opacity_label=self.label(foot,hud.MUTED,9)
        self.opacity_label.configure(width=15,bg=hud.PANEL)
        self.opacity_label.pack(side='left',padx=(12,2))
        self.transparency=tk.Scale(foot,from_=0,to=100,orient='horizontal',resolution=1,showvalue=False,
                                   length=90,width='5p',sliderlength='9p',bd=0,highlightthickness=1,
                                   bg=hud.PANEL,troughcolor=hud.MUTED,activebackground=hud.LIME,
                                   highlightbackground=hud.PANEL,highlightcolor=hud.LIME,takefocus=True,
                                   command=self.change_transparency)
        self.transparency.pack(side='left',fill='both',expand=True)
        self.transparency.set(self.backdrop.saved)
        self.change_transparency(self.backdrop.saved)
        self.transparency.bind('<ButtonPress-1>',self.move_transparency)
        self.transparency.bind('<B1-Motion>',self.move_transparency)
        self.transparency.bind('<ButtonRelease-1>',self.release_transparency)
        self.transparency.bind('<KeyRelease>',lambda _:self.root.after_idle(self.backdrop.save))
        self.width=min(root.winfo_screenwidth()-20,max(442,round(root.winfo_fpixels('4.3i'))))
        self.dock=EdgeDock(root,self.backdrop,self.width)
        root.geometry(f'+{max(0,root.winfo_screenwidth()-self.width-35)}+50')
        self.paint_timer=None
        root.bind('<Destroy>',self.stop_paint,add='+')
        self.paint()
    def label(self,parent,color,size):
        return tk.Label(parent,bg=hud.BG,fg=color,font=(hud.UI,size),bd=0,anchor='w',justify='left')
    def change_transparency(self,value):
        self.backdrop.set(value)
        self.opacity_label.config(text=f'背景透明度 {self.backdrop.percent}%')
    def move_transparency(self,event):
        scale=self.transparency
        if event.type==tk.EventType.ButtonPress:scale.focus_set()
        # Tk's default trough click advances one step. Map the full control
        # rectangle to an absolute value, using Tk's DPI-aware thumb endpoints.
        scale.set(scale.tk.call(scale._w,'get',event.x,event.y))
        return 'break'
    def release_transparency(self,event):
        self.move_transparency(event)
        self.root.after_idle(self.backdrop.save)
        return 'break'
    def choose_room(self,entry):
        self.reader.room_choice=entry
        self.room_name.set(ROOMS[entry][0] if entry else '自动选场')
    def toggle_clues(self):
        self.backdrop.show_recommendations=self.show_clues.get()
        self.backdrop.save()
        self.last=None
        self.render()
    def toggle_dock(self):
        self.backdrop.auto_dock=self.auto_dock.get()
        self.dock.expand()
        self.backdrop.save()
    def fold(self):
        self.opened=not self.opened
        if self.opened:self.details.pack(fill='x',before=self.foot)
        else:self.details.pack_forget()
        self.detail_button.configure(text='收起 ▴' if self.opened else '表格 ▾')
        self.resize()
    def resize(self):
        self.root.update_idletasks()
        self.root.geometry(f'{self.width}x{self.body.winfo_reqheight()}')
    def toggle(self):
        if self.reader.paused.is_set():self.reader.paused.clear();self.pause.config(text='暂停')
        else:self.reader.paused.set();self.pause.config(text='继续')
    def toggle_review(self):
        self.dock.expand()
        if self.review_mode:
            self.review_mode=''
            self.review_pages=()
            self.review_bar.pack_forget()
            self.review_button.config(text='上局结算')
            self.picker.config(state='normal')
        else:
            self.review_mode='结算' if self.reader.last_game or not self.reader.last_final else '终拍暂存'
            self.review_pages=self.reader.last_game if self.review_mode=='结算' else self.reader.last_final
            self.review_index=len(self.review_pages)-1
            self.review_bar.pack(fill='x',before=self.totals,pady=(4,0))
            self.review_button.config(text='返回本局')
            self.picker.config(state='disabled')
        self.last=None
        self.render()
    def switch_record(self):
        self.review_mode='终拍暂存' if self.review_mode=='结算' else '结算'
        self.review_pages=self.reader.last_final if self.review_mode=='终拍暂存' else self.reader.last_game
        self.review_index=len(self.review_pages)-1
        self.render()
    def step_review(self,delta):
        self.review_index=max(0,min(len(self.review_pages)-1,self.review_index+delta))
        self.render()
    def show_total(self,v):
        headline=v.amount
        caption=v.caption
        expected_label,expected=v.expectation_label,v.expectation_amount
        if v.bands and v.caption=='预计藏品总值 · 期望':
            label,pct=v.bands[0]
            headline=f'{label}　{pct}'
            caption='预计藏品总值 · 最可能区间'
            expected_label,expected='期望总值',v.amount
        if v.price_delta:
            self.price_delta.config(text=f'实价差 {v.price_delta}')
            self.price_delta.pack(fill='x',after=self.amount)
        else:self.price_delta.pack_forget()
        above=self.price_delta if v.price_delta else self.amount
        if v.actual_net is not None:
            self.actual_result.config(text=f'本人实际净收益 {v.actual_net:+,}',
                                      fg=hud.RARITY['Z'] if v.actual_net<0 else hud.LIME)
            self.actual_result.pack(fill='x',after=above)
            above=self.actual_result
        else:self.actual_result.pack_forget()
        if expected:
            self.mean_line.pack(fill='x',after=above)
            self.mean_label.config(text=('拍前'+expected_label if v.stage=='结算' else expected_label))
            self.mean_number.config(text=expected,fg=hud.RARITY['Z'] if expected.startswith('-') else hud.LIME)
        else:self.mean_line.pack_forget()
        self.caption.config(text=caption,wraplength=self.width-30)
        for size in range(20,11,-1):
            self.price_font.configure(size=size)
            if self.price_font.measure(headline)<self.width-30:break
        self.amount.config(text=headline)
        if v.reliability_pct is not None:
            pct=f'约 {v.reliability_pct:.1f}%'
            if v.caption=='藏品总值' or v.reliability_source=='线索已确定':pct='100%'
            elif v.reliability_pct>=99.95:pct='≥99.9%'
            label=v.reliability_source or '原模型估计'
            reliability=f'{label} · 实价落在期望值 ±{v.reliability_tolerance_pct}% 内的概率 {pct}'
        elif v.reliability_source=='等待读取盘面':
            reliability='已保留本局线索，等待读取盘面后计算概率'
        elif v.reliability_source in ('本盘组合计算中','本盘组合已结算','本盘推演中断'):
            if v.reliability_source=='本盘推演中断':reliability='推演中断，保留当前结果'
            elif v.accepted_trials:reliability=f'已验证 {v.accepted_trials:,} 个组合'
            elif v.caption=='本盘快速估值':reliability='正在核算完整组合' if v.reliability_source=='本盘组合计算中' else '限时估值，采用盘面暂估'
            else:reliability='正在按本盘线索组合' if v.reliability_source=='本盘组合计算中' else '暂未得到完整组合，显示参考范围'
        elif v.reliability_source=='本盘模拟':
            if v.accepted_trials:
                reliability=f'本盘有 {v.accepted_trials:,} 次推演符合线索，概率尚未算稳'
            elif v.accepted_trials==0:
                reliability='本次推演尚未找到符合全部线索的组合'
            else:reliability='本盘模拟的概率尚未算稳'
        elif v.caption in ('游戏参考范围','盘面与游戏参考范围'):
            reliability='当前线索下的有效样本不足，暂显示参考范围'
        elif v.amount!='—' and v.caption.startswith(('预计藏品总值','藏品总值')):
            reliability='有效估值样本不足，暂不显示概率'
        else:
            reliability=''
        if reliability:
            self.reliability.config(text=reliability,wraplength=self.width-30)
            self.reliability.pack(fill='x',after=self.mean_line if expected else self.amount)
        else:self.reliability.pack_forget()
        if len(v.bands)>1:
            lines=['']
            for label,pct in v.bands[1:5]:
                piece=f'{label} {pct}'
                joined=f'{lines[-1]}　　{piece}' if lines[-1] else piece
                if lines[-1] and self.band_font.measure(joined)>self.width-30:lines.append(piece)
                else:lines[-1]=joined
            self.other_bands.config(text='\n'.join(lines))
            self.other_bands.pack(fill='x')
        else:self.other_bands.pack_forget()
    def paint(self):
        if self.paint_timer is not None:self.root.after_cancel(self.paint_timer)
        self.render()
        self.dock.tick(self.auto_dock.get(),bool(self.review_mode))
        self.paint_timer=self.root.after(80,self.paint)
    def stop_paint(self,event):
        if event.widget==self.root and self.paint_timer is not None:
            self.root.after_cancel(self.paint_timer)
            self.paint_timer=None
    def render(self):
        if self.review_mode:
            archive=self.reader.last_game if self.review_mode=='结算' else self.reader.last_final
            if archive and (not self.review_pages or archive[:-1]==self.review_pages[:-1]):
                if not self.review_pages:self.review_index=len(archive)-1
                self.review_pages=archive
            v=self.review_pages[self.review_index] if self.review_pages else Display('结算记录',caption='上局结算',amount='暂无已读结算')
            self.earlier.config(state='normal' if self.review_index>0 else 'disabled')
            self.later.config(state='normal' if self.review_index+1<len(self.review_pages) else 'disabled')
            other='终拍暂存' if self.review_mode=='结算' else '结算'
            available=self.reader.last_final if other=='终拍暂存' else self.reader.last_game
            self.switch_review.config(text=other,state='normal' if available else 'disabled')
            title='最近已读结算' if self.review_mode=='结算' else '最近终拍暂存'
            self.page_number.config(text=self.reader.replay_error or (f'{title}　{self.review_index+1}/{len(self.review_pages)}' if self.review_pages else title))
        else:v=self.reader.output.at_time(time.monotonic())
        if self.last!=v:
            self.last=v
            forecast=self.reader.forecast
            mean=forecast[1] if v.stage=='结算' and forecast and (
                self.reader.operator.distribution or forecast[0][0]==forecast[0][1]) else None
            self.dock.show(v,self.show_clues.get(),mean)
            entry=v.entry if self.review_pages else self.reader.room_choice or v.entry
            self.room_name.set((ROOMS[entry][0]+('' if self.review_pages or self.reader.room_choice else ' · 自动')) if entry in ROOMS else '自动选场')
            self.role.config(text=v.role);self.status.config(text=v.stage)
            self.show_total(v)
            self.evidence.config(text=v.evidence,wraplength=self.width-28)
            action=v.action or v.note
            if action and (self.show_clues.get() or not action.startswith('先选 ')):
                if not self.action.winfo_manager():self.action.pack(fill='x',after=self.totals)
                self.action.config(text=v.action or v.note,wraplength=self.width-25)
            else:self.action.pack_forget()
            if v.clue_notice:
                self.read_feedback.config(text=v.clue_notice,wraplength=self.width-25)
                self.read_feedback.pack(fill='x',after=self.totals)
            else:self.read_feedback.pack_forget()
            tail=self.details if self.opened else self.foot
            valuable_lines=dict(v.valuables)
            for grade in ('S','Z'):
                label=self.valuable_labels[grade]
                if grade in valuable_lines:
                    label.config(text=valuable_lines[grade],wraplength=self.width-25)
                    label.pack(fill='x',before=tail)
                    tail=label
                else:label.pack_forget()
            if v.space:
                self.space.config(text=v.space,wraplength=self.width-25)
                if not self.space.winfo_manager():self.space.pack(fill='x',before=tail)
                tail=self.space
            else:self.space.pack_forget()
            if v.cards and self.show_clues.get():
                if not self.shop.winfo_manager():self.shop.pack(fill='x',before=tail)
                for i,(title,price,reason) in enumerate(self.shop_labels):
                    if i>=len(v.cards):
                        for widget in (title,price,reason):widget.grid_remove()
                        continue
                    name,cost,tag=v.cards[i]
                    for widget in (title,price,reason):widget.grid()
                    color=hud.CLUE_COLORS.get(hud.clue_priority(tag),hud.MUTED)
                    title.config(text=name,fg=color,wraplength=int(self.width*.6))
                    price.config(text=cost,fg=color)
                    reason.config(text=tag,fg=color,font=(hud.UI,10,'bold'))
            else:self.shop.pack_forget()
            if v.tables:
                tables=v.tables
                if not self.show_clues.get() and '在售' in tables:
                    _,rows=tables['在售']
                    plain=[(r[0],str(r[1]).split(' · ')[0],r[2]) for r in sorted(rows,key=lambda r:r[0])]
                    tables={**tables,'在售':(('号','线索','价格'),plain)}
                self.tables.update_data(tables)
            else:
                self.tables.data=None
                self.tables.table.delete(*self.tables.table.get_children())
            self.resize()
        if self.reader.paused.is_set() and not self.review_mode:self.status.config(text='已暂停')
        else:self.status.config(text=v.stage)


def main():
    try:u.SetProcessDpiAwarenessContext(ctypes.c_void_p(-4))
    except (AttributeError,OSError):pass
    mutex=ctypes.windll.kernel32.CreateMutexW(None,False,'Local\\ZZZOwnAuctionCalculator-v6')
    if ctypes.windll.kernel32.GetLastError()==183:
        window=u.FindWindowW(None,TITLE)
        if window:u.ShowWindow(window,9);u.SetForegroundWindow(window)
        return
    root=tk.Tk();root.title(TITLE);root.attributes('-topmost',True);root.resizable(False,False)
    folder=Path(os.environ['LOCALAPPDATA'])/'拍卖计算器'
    reader=Calculator(folder/'上局结算.json',folder/'上一盘.json')
    Panel(root,reader);hud.dark_caption(root)
    def close():
        reader.stop.set();root.destroy()
    root.protocol('WM_DELETE_WINDOW',close);Thread(target=reader.run,daemon=True).start()
    root.mainloop()


if __name__=='__main__':main()

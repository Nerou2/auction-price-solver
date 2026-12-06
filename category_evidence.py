"""Follow exhaustive reveals on the player's board, retaining ambiguous positions."""
import re
from functools import lru_cache

from calculator_space import ITEMS
from clue_rules import CATEGORIES, GRADES


def reveal_message(text):
    text=text.strip('。.！ ').replace('服饰日用','日用服饰')
    cats='(?:'+'|'.join(CATEGORIES)+')'
    field=r'(?:轮廓|品质|品类|完整信息)'
    m=re.fullmatch(r'(?:已揭示|已显示|显示)((?:所有|全部)?'+cats+r'(?:(?:、|和|与)'+cats+r')*)(?:品类下|类下|类)?(?:的)?(?:全部|所有)?藏品的('+field+r'(?:(?:与|和|、)'+field+r')*)(?:信息)?',text)
    if not m:return {}
    fields=re.split('[与和、]',m[2])
    shown=frozenset(('轮廓','品质','品类','完整信息') if '完整信息' in fields else (f for f in fields if f))
    return {cat:shown for cat in CATEGORIES if cat in m[1]}


def missing_reveal(m,fields):
    return (('轮廓' in fields and m.get('confirmed_dashed') and not m.get('w')) or
            ('品质' in fields and m.get('confirmed_ungraded') and not m.get('q')) or
            ('品类' in fields and m.get('confirmed_no_category') and not m.get('cat')))


def grade_reveal(text):
    match=re.fullmatch(r'(?:显示|已显示|已揭示)(?:所有|全部)(?:([CBASZ])级)?藏品的(轮廓|品质|轮廓与品质)[。.！]?',text.strip())
    return (match[1] or '全部',frozenset(match[2].split('与'))) if match else None


def footprint(m):
    return (m['x'],m['y'],m.get('w') or 0,m.get('h') or 0)


def compatible_position(a,b):
    x,y,w,h=a;u,v,s,t=b
    if w and s:return a==b
    if w:return x<=u<x+w and y<=v<y+h
    if s:return u<=x<u+s and v<=y<v+t
    # Two partial clues may mark different cells of one item.
    return any(abs(x-u)<w and abs(y-v)<h for w,h in SHAPES)


SHAPES={(a['w'],a['h']) for a in ITEMS}
BY_ID={a['id']:a for a in ITEMS}


@lru_cache(maxsize=2048)
def catalog_categories(w,h,q,item_id):
    pool=[BY_ID[item_id]] if item_id in BY_ID else ITEMS
    return frozenset(a['cat'] for a in pool if (not w or (w,h)==(a['w'],a['h'])) and (not q or q==a['q']))


class CategoryReveals:
    def __init__(self):
        self.promised={}
        self.clued_categories=set()
        self.category_outlines=set()
        self.placements={}
        self.last_messages=set()
        self.turn=0
        self.previous_tiles={}
        self.round_start={}
        self.previous_pulse=None
        self.last_board=None
        self.last_pixels=None
        self.last_count_layout=None
        self.last_attributes=None
        self.drawer_blanks=set()
        self.absent={}
        self.skill_fields={}
        self.nicole_fourth=False
        self.stable_board=None
        self.last_award=None
        self.awards=set()
        self.stable_shop=None
        self.pending_outline=None
        self.attributed={}
        self.counted={}
        self.read_counts={}
        self.grade_fields={}
        self.grade_attributed={}
        self.grade_counts={}
        self.exact_areas={}
        self.size_counts={}

    def role_reveal(self,role,turn,cat,fields):
        attrs=self.skill_fields.get(cat,frozenset())|fields
        if role=='叶瞬光' and '轮廓' in fields:self.category_outlines.add(cat)
        if role=='妮可' and turn>=4:attrs=attrs|{'轮廓'}
        self.skill_fields[cat]=attrs
        self.promised[cat]=self.promised.get(cat,frozenset())|attrs

    def observe(self,frame,role,turn,marks,memory=()):
        stage=frame['stage']
        remembered={footprint(m):m for m in memory}
        if role=='妮可' and turn==4 and not self.nicole_fourth:
            self.nicole_fourth=True
            # The fourth-round pulse outlines everything whose quality was
            # already known, including grades disclosed by earlier public clues.
            for cat,attrs in self.promised.items():
                if '品质' in attrs:self.role_reveal(role,turn,cat,{'轮廓'})
        texts=set(frame.get('skill_text',()))|set(frame.get('confirmed_text',()))
        messages=(self.last_messages & texts)|set(frame.get('confirmed_reveals',()))|set(frame.get('awarded_reveals',()))
        # Only delivered receipts/reveals are in messages. A shop offer by
        # itself supplies no information about the category it advertises.
        self.clued_categories.update(cat for cat in CATEGORIES if any(cat in text for text in messages))
        acquired=[]
        record_order=frame.get('skill_text',()) if stage=='线索记录' else ()
        for text in sorted(messages,key=lambda t:(t in record_order,-record_order.index(t) if t in record_order else 0,t)):
            revealed=reveal_message(text)
            grade=grade_reveal(text)
            if grade:
                scope,fields=grade
                if scope in tuple(GRADES) and scope not in self.grade_fields:acquired.append({scope:fields})
                self.grade_fields[scope]=self.grade_fields.get(scope,frozenset())|fields
            source=frame.get('clue_sources',{}).get(text,{'公共线索':'公共','线索购买':'个人','线索拍卖':'竞拍'}.get(stage,'记录'))
            for cat,fields in revealed.items():
                if len(revealed)==1 and fields=={'轮廓'}:self.category_outlines.add(cat)
                if source=='角色':self.role_reveal(role,turn,cat,fields)
                else:self.promised[cat]=self.promised.get(cat,frozenset())|fields
            award=(turn,source,tuple((cat,tuple(sorted(v))) for cat,v in revealed.items()))
            if revealed and award not in self.awards:
                self.awards.add(award)
                self.last_award=(source,text,tuple(revealed))
                acquired.append(revealed)
            if stage=='线索记录' and revealed and self.stable_board and self.stable_board[0]==turn:
                _,board,phase=self.stable_board
                # Only count a cached board if the award predates it. A
                # pre-bid board can contain none of the newly revealed icons.
                if (text in frame.get('prior_reveals',()) or phase=='最终拍卖' or source=='公共' and phase=='线索拍卖' or
                    source=='个人' and phase in ('公共线索','线索拍卖') or
                    source=='角色' and role in ('妮可','叶瞬光','南宫羽','艾莲')):
                    self.count_board(board,revealed,remembered)
        self.last_messages=texts
        if role=='雅':
            for grade in GRADES[:max(0,min(turn or 0,3))]:self.grade_fields[grade]=frozenset(('品质','轮廓'))
        if role=='蕾米埃尔' and turn>=4:
            self.grade_fields['全部']=self.grade_fields.get('全部',frozenset())|{'品质'}
        if role=='南宫羽' and turn:
            for cat in ('珠宝饰品','收藏纪念'):
                self.category_outlines.add(cat)
                self.role_reveal(role,turn,cat,{'轮廓'})
        if role=='艾莲' and turn>=2:
            self.role_reveal(role,turn,'收藏纪念',{'轮廓','品质','品类'} if turn>=3 else {'轮廓'})
        blanks={(cat,p) for p in frame.get('record_blank_outlines',()) for cat in self.category_outlines
                if p in self.placements.get(cat,()) and p not in self.attributed}
        for cat,p in self.drawer_blanks & blanks:self.absent.setdefault(cat,set()).add(p)
        self.drawer_blanks=blanks
        if stage not in ('线索购买','线索拍卖','公共线索','最终拍卖','查看盘面') or marks is None:
            self.last_board=self.last_attributes=self.last_pixels=self.last_count_layout=None
            self.stable_shop=self.pending_outline=None
            return
        if self.stable_shop and self.stable_shop[0]!=(turn,stage):self.stable_shop=None
        if stage not in ('线索购买','公共线索','线索拍卖') or self.turn!=turn:self.pending_outline=None
        if acquired:
            self.pending_outline=None
            if stage in ('线索购买','线索拍卖') and len(acquired)==1 and len(acquired[0])==1 and self.stable_shop is not None:
                cat,fields=next(iter(acquired[0].items()))
                _,before,receipts=self.stable_shop
                new_slots={o['slot'] for o in frame.get('offers',()) if o.get('obtained') or o.get('won') and o.get('who')==1}-receipts
                bonus=stage=='线索拍卖' and role=='赛维里安'
                if len(new_slots)==1 and not bonus and fields & {'品质','轮廓'}:self.pending_outline=(cat,before,fields)
            elif stage=='公共线索' and len(acquired)==1 and len(acquired[0])==1 and self.stable_board and self.stable_board[0]==turn and self.stable_board[2]=='线索购买':
                cat,fields=next(iter(acquired[0].items()))
                self.pending_outline=(cat,self.stable_board[1],fields)
        if turn!=self.turn:
            self.round_start=(self.previous_tiles if self.turn and self.turn+1==turn else {} if turn==1 else None)
            self.turn=turn
            self.previous_pulse=None
        indexed={footprint(m):(m.get('q'),m.get('cat')) for m in marks}
        nicole=frame.get('own_nicole_banner') and role in ('','妮可') and 1<=turn<=2
        ye=frame.get('own_category_banner') and role in ('','叶瞬光') and 1<=turn<=3
        if (nicole or ye) and self.round_start is not None:
            changes=[cat for pos,(q,cat) in indexed.items() if cat and (nicole or pos[2]) and q and self.round_start.get(pos)!=(q,cat)]
            selected=changes[0] if changes and len(set(changes))==1 else None
            if selected and selected==self.previous_pulse:
                fields={'品质','品类'} if nicole else {'轮廓','品质'}
                self.role_reveal('妮可' if nicole else '叶瞬光',turn,selected,fields)
            self.previous_pulse=selected
        else:self.previous_pulse=None
        if indexed and frame.get('board_complete'):self.previous_tiles=indexed
        attributes=tuple((footprint(m),m.get('q'),m.get('cat'),bool(m.get('confirmed_dashed')),
                          bool(m.get('confirmed_ungraded')),bool(m.get('confirmed_no_category'))) for m in marks)
        effects=tuple(sorted((c,tuple(sorted(v))) for c,v in {**self.promised,**self.grade_fields}.items()))
        if (effects,attributes)==self.last_attributes:
            for cat,fields in self.promised.items():
                positions=self.absent.setdefault(cat,set())
                for m in marks:
                    if m.get('cat')==cat:positions.discard(footprint(m))
                    elif not m.get('cat') and missing_reveal(m,fields):positions.add(footprint(m))
        self.last_attributes=(effects,attributes)
        # A covered board region or a missed item is insufficient evidence of absence.
        pixels=(turn,stage,frame.get('rows'),attributes)
        if frame.get('board_complete') and self.last_pixels==pixels:
            self.stable_board=(turn,tuple(dict(m) for m in marks),stage)
        self.last_pixels=pixels if frame.get('board_complete') else None
        signature=(turn,effects,frame.get('rows'),attributes)
        if frame.get('board_complete') and signature==self.last_board:
            if self.pending_outline:
                cat,before,fields=self.pending_outline
                new=[]
                for m in marks:
                    x,y,w,h=footprint(m)
                    prior=[b for b in before if footprint(b)==footprint(m) or w and not b.get('w') and
                           x<=b['x']<x+w and y<=b['y']<y+h or not w and b.get('w') and
                           b['x']<=x<b['x']+b['w'] and b['y']<=y<b['y']+b['h']]
                    if ('完整信息' in fields and (m.get('illustrated') or m.get('id')) and
                            not any(b.get('illustrated') or b.get('id') for b in prior)) or any(m.get(key) and not any(b.get(key) for b in prior)
                           for field,key in (('品质','q'),('轮廓','w')) if field in fields):new.append(m)
                attr='q' if cat in tuple(GRADES) else 'cat'
                if all(not m.get(attr) or m[attr]==cat for m in new):
                    for m in new:
                        if attr=='q' and any(i['q']==cat and (not m.get('w') or (m['w'],m['h'])==(i['w'],i['h']))
                                and (not m.get('cat') or m['cat']==i['cat']) for i in ITEMS):
                            self.grade_attributed[footprint(m)]=cat
                        elif attr=='cat' and cat in catalog_categories(m.get('w') or 0,m.get('h') or 0,m.get('q'),m.get('id')):
                            self.attributed[footprint(m)]=cat
                self.pending_outline=None
            if stage in ('线索购买','线索拍卖'):
                self.stable_shop=((turn,stage),tuple(dict(m) for m in marks),
                                  {o['slot'] for o in frame.get('offers',()) if o.get('obtained') or o.get('won') and o.get('who')==1})
            self.count_board(marks,self.promised,remembered)
            self.count_grades(marks)
        # Icon animations need not settle together. Two complete frames with
        # the same footprints establish coverage. Read each footprint's verified
        # attributes from board memory and revisit it on subsequent frames.
        layout=(turn,stage,effects,tuple(sorted(indexed))) if frame.get('board_complete') else None
        if layout is not None and layout==self.last_count_layout and signature!=self.last_board:
            board=[]
            for m in marks:
                pos=footprint(m)
                cached=remembered.get(pos) or dict(zip(('x','y','w','h'),pos))
                board.append(dict(cached,confirmed_no_category=bool(cached.get('confirmed_no_category') and m.get('confirmed_no_category'))))
            self.count_board(board,self.promised)
        self.last_count_layout=layout
        self.last_board=signature if frame.get('board_complete') else None

    def count_grades(self,marks):
        if not marks:return
        marks=self.apply_grade_attribution(marks)
        all_fields=self.grade_fields.get('全部',())
        full_shape=all(m.get('w') and not m.get('dashed') for m in marks)
        full_quality=all(m.get('q') in tuple(GRADES) for m in marks)
        if ('轮廓' in all_fields and full_shape) or ('品质' in all_fields and full_quality):
            self.grade_counts['全部']=len(marks)
            if full_shape:
                areas=[m['w']*m['h'] for m in marks]
                self.exact_areas['全部']=sum(areas)
                self.size_counts={f'{a}格':areas.count(a) for a in {i['w']*i['h'] for i in ITEMS}}
        for grade in GRADES:
            fields=self.grade_fields.get(grade,())
            if not fields and not ('品质' in all_fields and full_quality):continue
            members=[m for m in marks if m.get('q')==grade]
            if '轮廓' in fields and any(not m.get('w') for m in members):continue
            if fields and '品质' not in fields and any(not m.get('q') and not missing_reveal(m,fields)
                    and any(i['q']==grade and (not m.get('w') or (i['w'],i['h'])==(m['w'],m['h']))
                            and (not m.get('cat') or m['cat']==i['cat']) for i in ITEMS) for m in marks):continue
            self.grade_counts[grade]=len(members)
            if all(m.get('w') and not m.get('dashed') for m in members):
                self.exact_areas[grade]=sum(m['w']*m['h'] for m in members)
            else:self.exact_areas.pop(grade,None)

    def apply_grade_attribution(self,marks):
        return [dict(m,q=self.grade_attributed[footprint(m)]) if not m.get('q') and footprint(m) in self.grade_attributed else m for m in marks]

    def count_board(self,marks,reveals,remembered=None):
        for cat,fields in reveals.items():
            possible=[];named=[];other=set();animating=False
            for m in marks:
                prior=(remembered or {}).get(footprint(m))
                if prior and not m.get('cat') and prior.get('cat') and prior.get('q')==m.get('q'):
                    m=dict(m,cat=prior['cat'])
                name=m.get('cat') or BY_ID.get(m.get('id'),{}).get('cat') or self.attributed.get(footprint(m))
                # A single-category outline reveals its symbol too. A previously
                # outlined tile whose centre is positively blank stays unassigned.
                # Missing OCR on a covered or animated symbol is not a blank centre.
                blank_symbol=(cat in self.category_outlines and m.get('w') and m.get('confirmed_no_category')
                              and not m.get('illustrated') and not name)
                if (name and name!=cat) or blank_symbol:
                    other.add(footprint(m))
                elif name==cat or (not name and not missing_reveal(m,fields) and
                    cat in catalog_categories(m.get('w') or 0,m.get('h') or 0,m.get('q'),m.get('id'))):
                    possible.append(footprint(m))
                    if name==cat:
                        named.append(footprint(m))
                        if missing_reveal(m,fields):animating=True
            if animating:continue
            prior=self.placements.get(cat)
            if len(possible)<self.counted.get(cat,0):
                # A later confirmed symbol can correct an old classification.
                # A missing rectangle alone cannot reduce an established count.
                if not prior or not set(prior).difference(possible)<=other:continue
                self.counted.pop(cat,None)
            if len(named)==len(possible):
                self.counted[cat]=len(named)
                if all(w and h for x,y,w,h in named):self.exact_areas[cat]=sum(w*h for x,y,w,h in named)
                else:self.exact_areas.pop(cat,None)
            elif len(named)>self.counted.get(cat,len(named)):self.counted.pop(cat,None)
            if (prior is None or len(possible)<len(prior) or len(named)>len(prior) or
                any(not any(compatible_position(p,q) for q in prior) for p in named)):
                self.placements[cat]=tuple(possible)

    def infer(self,marks,stats):
        marks=self.apply_grade_attribution(marks)
        marks=[dict(m,cat=self.attributed[footprint(m)]) if not m.get('cat') and not m.get('id') and
               self.attributed.get(footprint(m)) in catalog_categories(m.get('w') or 0,m.get('h') or 0,m.get('q'),m.get('id'))
               else m for m in marks]
        stats=list(stats)
        peak_grades={GRADES[int(float(s['value']))] for s in stats if s['scope']=='全部' and s['kind']=='最高品质'
                     and 0<=float(s['value'])==float(s.get('upper',s['value']))<len(GRADES)}
        for scope,n in {**self.grade_counts,**self.size_counts}.items():
            if not n and scope in peak_grades:continue
            seen=len(marks) if scope=='全部' else sum(m.get('q')==scope for m in marks)
            if seen<=n and all(float(s['value'])<=n<=float(s.get('upper',s['value'])) for s in stats if s['scope']==scope and s['kind']=='件数'):
                stats.append(dict(scope=scope,kind='件数',value=str(n)))
                if scope in self.exact_areas:stats.append(dict(scope=scope,kind='占格',value=str(self.exact_areas[scope])))
        fixed={s['scope']:float(s.get('upper',s['value'])) for s in stats if s['kind']=='件数'}
        known={c:sum(m.get('cat')==c or BY_ID.get(m.get('id'),{}).get('cat')==c for m in marks) for c in CATEGORIES}
        for cat in self.promised:
            # Board memory merges repeat sightings at the same position. A
            # partial drawer or a missed icon cannot undo a prior reading.
            if cat in self.counted and known[cat]<=self.counted[cat]:
                self.read_counts[cat]=self.counted[cat]
            elif known[cat]:
                self.read_counts[cat]=max(self.read_counts.get(cat,0),known[cat])
            peak=self.read_counts.get(cat,0)
            if peak>known[cat] and cat not in self.counted and peak<=fixed.get(cat,144):
                stats.append(dict(scope=cat,kind='件数',value=str(peak),upper=fixed.get(cat,144)))
        for cat,count in self.counted.items():
            compatible=all(float(s['value'])<=count<=float(s.get('upper',s['value'])) for s in stats
                           if s['scope']==cat and s['kind']=='件数')
            if known[cat]<=count and compatible:
                stats.append(dict(scope=cat,kind='件数',value=str(count)))
                if cat in self.exact_areas:stats.append(dict(scope=cat,kind='占格',value=str(self.exact_areas[cat])))
                fixed[cat]=count
        seen=[footprint(m) for m in marks]
        # Directly identified items override a prior imperfect screen read.
        verified={cat:slots for cat,slots in self.placements.items() if
                  all(any(compatible_position(footprint(m),p) for p in slots)
                      for m in marks if (m.get('cat') or BY_ID.get(m.get('id'),{}).get('cat'))==cat)
                  and all(float(s['value'])<=len(slots) for s in stats if s['scope']==cat and s['kind']=='件数')}
        for cat,slots in verified.items():
            # A partial anchor is represented if its cell is still present, or is
            # now inside a full outline. Two different partials cannot prove this.
            matches=[{q for q in seen if p==q or (p[2] or q[2]) and compatible_position(p,q)} for p in slots]
            represented=all(len(v)==1 for v in matches) and len(set().union(*matches))==len(slots)
            if represented:stats.append(dict(scope=cat,kind='隐藏件数',value='0'))
            if cat not in fixed:
                upper=len(slots)
                by_pos={footprint(m):m for m in marks}
                for match in matches:
                    if len(match)!=1:continue
                    pos=next(iter(match))
                    if sum(pos in other for other in matches)!=1:continue
                    m=by_pos[pos]
                    name=m.get('cat') or BY_ID.get(m.get('id'),{}).get('cat')
                    if (name and name!=cat) or (not name and pos in self.absent.get(cat,())):upper-=1
                if upper>=known[cat]:
                    stats.append(dict(scope=cat,kind='件数',value=str(known[cat]),upper=upper))
                    fixed[cat]=upper
        assigned=[];rows=[]
        for m,pos in zip(marks,seen):
            if m.get('cat'):assigned.append(m);continue
            possible=catalog_categories(pos[2],pos[3],m.get('q'),m.get('id'))
            actual=BY_ID.get(m.get('id'),{}).get('cat')
            options={c for c in possible if c==actual or (fixed.get(c,float('inf'))>known[c] and
                     not any((p==pos or (p[2] or pos[2]) and compatible_position(pos,p))
                             for p in self.absent.get(c,())) and
                     (c not in verified or any(compatible_position(pos,p) for p in verified[c])))}
            if not options:options=possible
            narrowed=len(options)<len(possible)
            cats=tuple(c for c in CATEGORIES if c in options)
            record=dict(m)
            if len(cats)==1:record['cat']=cats[0]
            elif narrowed:record['excluded_cats']=tuple(sorted(possible-options))
            assigned.append(record)
            rows.append((f'{pos[0]}列{pos[1]}行',m.get('q') or '—',
                         f'{pos[2]}×{pos[3]}' if pos[2] else '未知','、'.join(cats) or '待核对',
                         '排除后唯一' if narrowed and len(cats)==1 else '技能或件数排除' if narrowed else '图鉴'))
        return assigned,stats,rows

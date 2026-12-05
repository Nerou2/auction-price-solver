"""Resolve awarded highest-quality clues against this player's board."""
from collections import Counter
from functools import lru_cache
from time import monotonic

from calculator_space import ITEMS,candidate_indices
from clue_rules import GRADES,personal_exhausted,rule


FULL_PEAK='随机显示1件最高品质的藏品的完整信息'
OUTLINE_PEAK='随机显示1件最高品质藏品的轮廓'


def peak_outline(text):
    return text.strip(' 。.！').replace('品质的藏品','品质藏品')==OUTLINE_PEAK


def outline_rect(m):
    if m.get('w') and m.get('h') and not (m.get('dashed') or m.get('confirmed_dashed')):
        return (m['x'],m['y'],m['w'],m['h'])


@lru_cache(maxsize=1024)
def catalog_ranks(w,h,q,cat,item_id):
    return frozenset(GRADES.index(ITEMS[i]['q']) for i in candidate_indices(w,h,q,cat,item_id))


def new_peak_outline(before,after):
    former={p for m in before if (p:=outline_rect(m))}
    current={p for m in after if (p:=outline_rect(m))}
    added=current-former
    if not former<=current or len(added)!=1:return None
    target=next(iter(added))
    x,y,w,h=target
    def outside(marks):
        return {(m['x'],m['y'],m.get('w'),m.get('h'),m.get('q'),m.get('cat'),m.get('id'))
                for m in marks if not (x<=m['x']<x+w and y<=m['y']<y+h)}
    return target if outside(before)==outside(after) else None


class PeakOutline:
    def __init__(self):
        self.received=False
        self.previous_record=False
        self.last_board=None
        self.before=None
        self.target=None
        self.proposal=None
        self.ranks=frozenset(range(len(GRADES)))
        self.receipt_time=None
        self.public_baseline=None
        self.purchase_signature=None
        self.purchase_time=None

    def observe(self,frame,turn,marks,complete,text_by_id,role):
        stage=frame['stage']
        phase=(turn,stage)
        offers=frame.get('offers',())
        slots={o['slot'] for o in offers if peak_outline(text_by_id.get(o.get('id'),''))}
        receipts={o['slot'] for o in offers if stage=='线索购买' and o.get('obtained') or
                  stage=='线索拍卖' and o.get('won') and o.get('who')==1}
        won=slots & receipts
        record=stage=='线索记录' and any(peak_outline(t) for t in frame.get('skill_text',()))
        public=stage=='公共线索' and any(peak_outline(t) for t in frame.get('confirmed_text',()))
        now=frame.get('captured',monotonic())
        if (won or public) and not self.received:self.receipt_time=now
        self.received |= bool(won or public or record and self.previous_record)
        self.previous_record=record
        if self.before and self.before[0]!=phase:self.before=None
        if self.public_baseline and (turn!=self.public_baseline[0] or stage not in ('线索购买','公共线索')):
            self.public_baseline=None
        if stage=='线索购买':
            signature=(turn,receipts)
            if signature!=self.purchase_signature:
                self.purchase_signature=signature
                self.purchase_time=now
                self.public_baseline=None
        elif stage!='公共线索':self.purchase_signature=None
        if complete:
            self.last_board=(turn,stage,marks)
            if stage=='线索购买':
                self.public_baseline=(turn,marks) if personal_exhausted(offers) and now-self.purchase_time>=2 else None
            elif public and self.public_baseline:
                previous=self.public_baseline[1]
                if marks!=previous:
                    self.target=new_peak_outline(previous,marks) or self.target
                    self.public_baseline=None
            if slots and not won:
                self.before=(phase,receipts,marks)
            elif self.before and receipts!=self.before[1]:
                _,previous_receipts,old=self.before
                isolated=len(won)==1 and receipts-previous_receipts==won and role!='赛维里安'
                if isolated:self.target=new_peak_outline(old,marks) or self.target
                # Receipt and animation may be captured on different frames.
                if not isolated or marks!=old:self.before=None
        if not self.received:return
        # The prior auction precedes the newer personal clue in the drawer.
        # Only a complete board from this turn can stand in for the covered columns.
        prior=record and any(peak_outline(t) for t in frame.get('prior_reveals',()))
        whole=marks if complete else None
        if prior and self.last_board and self.last_board[0]==turn:
            whole=self.last_board[2]
        observed=whole if whole is not None else frame.get('record_outlines',())
        target=next((m for m in observed if self.target and outline_rect(m)==self.target),None)
        if target:
            witnesses=[target]
        elif whole is not None:
            # The peak has a solid outline somewhere. A marker whose dashed
            # border could not be verified may still be the target.
            if self.receipt_time is not None and now-self.receipt_time<2:
                self.proposal=None
                return
            witnesses=[m for m in whole if not m.get('confirmed_dashed') and not m.get('dashed')]
        else:
            self.proposal=None
            return
        ranks=set()
        for m in witnesses:
            p=outline_rect(m)
            possible=catalog_ranks(p[2] if p else 0,p[3] if p else 0,
                                   m.get('q') or '',m.get('cat') or '',m.get('id') or 0)
            if not possible:
                self.proposal=None
                return
            ranks.update(possible)
        if ranks and ranks==self.proposal:
            common=self.ranks & ranks
            if common:self.ranks=common
        self.proposal=ranks


def cells(m):
    return {(m['x']+x,m['y']+y) for x in range(m.get('w') or 1) for y in range(m.get('h') or 1)}


def repeat_census(marks,effect):
    """An unchanged targeted reveal exhausts its pool only if the pool can be counted."""
    if not effect.take or effect.measure or not effect.fields:return ()
    largest=effect.select=='占格最多'
    if effect.scope=='全部' and not effect.select and not effect.categories:
        return (('全部',len(marks)),) if any(m.get('id') or m.get('illustrated') for m in marks) else ()
    if not largest and not (effect.scope=='Z' or effect.select=='最高品质'):return ()
    if effect.scope not in ('全部','Z') or (largest and effect.scope!='全部'):return ()
    sizes={a['w']*a['h'] for a in ITEMS}
    def area(m):
        rect=outline_rect(m)
        return rect[2]*rect[3] if rect else 0
    maximum=max(map(area,marks),default=0)
    group=[m for m in marks if (area(m)==maximum if largest else m.get('q')=='Z')]
    if not group or largest and not maximum:return ()
    def already_shown(m):
        if m.get('illustrated') or m.get('id'):return True
        fields={'shape':area(m),'q':m.get('q'),'cat':m.get('cat'),'id':False}
        return all(fields[k] for k in effect.fields)
    if not any(map(already_shown,group)):return ()
    for m in marks:
        if m in group or not already_shown(m):continue
        if (largest and not area(m)) or (not largest and not m.get('q')):
            rect=outline_rect(m)
            indices=candidate_indices(*(rect[2:] if rect else (0,0)),m.get('q') or '',m.get('cat') or '',m.get('id') or 0)
            if not indices or any(ITEMS[i]['w']*ITEMS[i]['h']>=maximum if largest else ITEMS[i]['q']=='Z' for i in indices):
                return ()
    if largest:
        return ((f'{maximum}格',len(group)),*((f'{s}格',0) for s in sorted(sizes) if s>maximum))
    return (('Z',len(group)),)


class RepeatReveal:
    """Keep the complete before/after boards for a single awarded random reveal."""
    def __init__(self):
        self.before=None
        self.pending=None
        self.seen=set()
        self.counts={}

    def observe(self,frame,turn,marks,complete,text_by_id):
        stage=frame['stage'];phase=(turn,stage)
        now=frame.get('captured',monotonic())
        offers=frame.get('offers',())
        receipts={o['slot']:text_by_id.get(o.get('id'),'') for o in offers if
                  stage=='线索购买' and o.get('obtained') or stage=='线索拍卖' and o.get('won') and o.get('who')==1}
        new=[(k,t) for k,t in receipts.items() if (*phase,k) not in self.seen]
        self.seen.update((*phase,k) for k,_ in new)
        if self.pending and self.pending[0]!=phase:self.pending=None
        if new:
            self.pending=None
            if len(new)==1 and self.before:
                k,t=new[0]
                old_phase,old,slots=self.before
                eligible=old_phase==phase and slots.get(k)==t
                if eligible and t and '随机' in t:
                    effect=rule(t)
                    counts=repeat_census(old,effect)
                    if counts:self.pending=(phase,old,now,counts)
        if not complete:
            # A drawer may cover the after image. It is never itself a before image.
            if self.before and self.before[0]!=phase:self.before=None
            return
        board=sorted(({k:m.get(k) for k in ('x','y','w','h','q','cat','id','illustrated','dashed','confirmed_dashed')}
                      for m in marks),key=lambda m:(m['y'],m['x']))
        if self.pending:
            _,old,start,counts=self.pending
            if board!=old:self.pending=None
            elif now-start>=2.:
                self.counts.update(counts)
                self.pending=None
        slots={o['slot']:text_by_id.get(o.get('id'),'') for o in offers if o['slot'] not in receipts and not o.get('won')}
        self.before=(phase,board,slots) if stage in ('线索购买','线索拍卖') else None
        # A stronger subsequent sighting supersedes an earlier absence inference.
        if self.counts.get('Z',len(board))<sum(m.get('q')=='Z' for m in board):
            del self.counts['Z']
        if self.counts.get('全部',len(board))<len(board):
            del self.counts['全部']
        observed=Counter(f'{r[2]*r[3]}格' for m in board if (r:=outline_rect(m)))
        if any(observed[k]>n for k,n in self.counts.items() if k.endswith('格')):
            self.counts={k:n for k,n in self.counts.items() if not k.endswith('格')}


class PeakReveal:
    def __init__(self):
        self.phase=None
        self.before=None
        self.received=False
        self.previous_record=False
        self.proposal=None
        self.grade=''
        self.highest_seen=-1
        self.receipt_time=None
        self.outline=PeakOutline()

    def observe(self,frame,turn,marks,complete,text_by_id,role=''):
        self.outline.observe(frame,turn,marks,complete,text_by_id,role)
        stage=frame['stage']
        phase=(turn,stage)
        if self.phase!=phase:
            self.before=self.proposal=None
            self.receipt_time=None
            self.phase=phase
        def is_peak(o):
            return text_by_id.get(o.get('id'),'').rstrip('。')==FULL_PEAK
        offers=frame.get('offers',())
        receipts={o['slot'] for o in offers if stage=='线索购买' and o.get('obtained') or
                  stage=='线索拍卖' and o.get('won') and o.get('who')==1}
        won=[o['slot'] for o in offers if o['slot'] in receipts and is_peak(o)]
        public=stage=='公共线索' and any(t.rstrip('。')==FULL_PEAK for t in frame.get('confirmed_text',()))
        record=stage=='线索记录' and any(t.rstrip('。')==FULL_PEAK for t in frame.get('skill_text',()))
        self.received |= bool(won or public or record and self.previous_record)
        if (won or public) and self.receipt_time is None:self.receipt_time=frame.get('captured')
        self.previous_record=record
        if marks is None:return
        if not won and any(is_peak(o) for o in offers):
            incomplete=set(map(tuple,frame.get('unmarked_cells',())))
            for m in marks:
                if m.get('confirmed_ungraded') or m.get('confirmed_dashed'):
                    incomplete.update(cells(m))
            self.before=(receipts,incomplete)
        if not self.received:return
        known=[GRADES.index(m['q']) for m in marks if m.get('q') in tuple(GRADES)]
        full=[m for m in marks if m.get('q') and (m.get('illustrated') or m.get('id'))]
        highest=max(known,default=-1)
        if self.grade and highest>GRADES.index(self.grade):self.grade=''
        self.highest_seen=max(self.highest_seen,highest)
        candidate=''
        if len(won)==1 and self.before and receipts-self.before[0]==set(won):
            # Only this purchase changed the board. A formerly dark cell or
            # incomplete marker is now inside the newly illustrated item.
            changed=[m for m in full if cells(m)&self.before[1]]
            if len(changed)==1:candidate=changed[0]['q']
        # On attaching after the click, let the reveal animation finish before
        # inferring from absence. A positive change above can be used earlier.
        settled=(not (won or public) or self.receipt_time is not None and
                 frame.get('captured',self.receipt_time)-self.receipt_time>=2.)
        if not candidate and settled and won and frame.get('excluded_red_art') and highest==GRADES.index('S'):
            candidate='S'
        if not candidate and settled and complete and highest>=0:
            # Even on a later turn the result remains illustrated. A fully
            # read board must contain a full item at its highest visible grade.
            if all(m.get('q') or m.get('confirmed_ungraded') for m in marks):
                if any(m['q']==GRADES[highest] for m in full):candidate=GRADES[highest]
        if candidate and GRADES.index(candidate)>=self.highest_seen and candidate==self.proposal:
            self.grade=candidate
        self.proposal=candidate

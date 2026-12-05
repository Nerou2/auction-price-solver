from functools import lru_cache
import json
import re
from difflib import SequenceMatcher
import cv2
import numpy as np
from clue_rules import names_red_grade

def number(reader,roi):
    if roi.size==0:return None
    txt,conf=reader.read(roi)
    txt=txt.strip('。').replace('，',',')
    if txt in ('o','O','0') and conf>.50:return 0
    if conf>.79 and re.fullmatch(r'(?:\d+|\d{1,3}(?:[.,]\d{3})+)',txt):
        return int(re.sub(r'\D','',txt))
    return None

def signed_coins(reader,roi):
    _,g,r=cv2.split(roi.astype(float))
    ink=np.abs(r-g)
    glyph=np.clip((ink-15)*2,0,255).astype('uint8')
    text,conf=reader.read(cv2.cvtColor(glyph,cv2.COLOR_GRAY2BGR))
    text=text.replace('，',',').replace('−','-')
    if conf<.80 or not re.fullmatch(r'[+-]?(?:\d+|\d{1,3}(?:[,.]\d{3})+)',text):
        return 0 if number(reader,roi)==0 else None
    value=int(re.sub(r'\D','',text))
    negative=(r>g+60).sum()>(g>r+60).sum()
    if value and ((negative and text.startswith('+')) or (not negative and text.startswith('-'))):return None
    return -value if negative else value

def receipt_amount(reader,roi):
    # The receipt identity checks all three amounts. OCR may omit a comma.
    value=number(reader,roi)
    if value is not None:return value
    for digits in (roi,cv2.resize(roi,None,fx=2,fy=2,interpolation=cv2.INTER_CUBIC)):
        text,confidence=reader.read(digits)
        if confidence>.80 and re.fullmatch(r'\d+(?:[,，]\d+)*',text):
            return int(text.replace(',','').replace('，',''))
    return None

def receipt_signed(reader,roi):
    value=signed_coins(reader,roi)
    if value is None:value=signed_coins(reader,cv2.resize(roi,None,fx=2,fy=2,interpolation=cv2.INTER_CUBIC))
    return value

def after_coin(reader,im,x1,y1,x2,y2,retry=False):
    roi=im[y1:y2,x1:x2];b,g,r=cv2.split(roi.astype(float))
    xs=np.flatnonzero(((b>r+35)&(b>138)&(g>72)).sum(0)>=2)
    if not len(xs):return None
    digits=roi[:,xs[-1]+1:]
    value=number(reader,digits)
    if value is None and retry and digits.size:
        value=number(reader,cv2.resize(digits,None,fx=2,fy=2,interpolation=cv2.INTER_CUBIC))
    return value

def compact(raw,kind,scope):
    s=raw.strip(' 。').upper().replace(',','').replace('，','')
    m=re.fullmatch(r'(\d+(?:\.\d{1,3})?)([KM]?)',s)
    if not m:return None
    base=float(m[1]);unit={'K':1000,'M':1000000,'':1}[m[2]];value=base*unit
    row=dict(kind=kind,scope=scope,owner='1P',value=str(int(value)) if value.is_integer() else str(value))
    if kind in ('件数','占格'):
        if m[2] or not value.is_integer() or value>120:return None
    elif m[2]:
        # Keep both rounding and abbreviation uncertainty. Counts and exact clue cards
        # can narrow this conservative interval later.
        step=unit*10**(-len(m[1].partition('.')[2]))
        lo=max(0,value-step/2);hi=value+step
        if kind=='总价':
            lo=np.ceil(lo/50)*50;hi=(np.ceil(hi/50)-1)*50
        row['value']=str(round(lo,4));row['upper']=round(hi,4)
        if kind=='总价' and lo==hi:row.pop('upper');row['value']=str(int(lo))
    return row

class Evidence:
    def __init__(self,root,reader,assets):
        self.a=assets;self.reader=reader;self.extra=dict(np.load(root/'evidence.npz'));self.faces={}
        self.clues=json.loads((root/'auction-data-3.4.json').read_text(encoding='utf8'))['clues']
    @lru_cache(maxsize=400)
    def clue(self,text):
        def clean(t):return re.sub(r'[\s。，、,.：:？?{}]','',t.replace('{0}','').replace('减品','藏品').replace('服饰日用','日用服饰'))
        text=re.sub(r'(?<=为)\d[\d,，]*(?:\.\d+)?(?=(?:件|格)?[。.！]?$)','?',text)
        s=clean(text)
        if not s:return None
        ranked=[]
        for c in self.clues:
            forms={clean(c['text']),clean(c.get('preview',c['text']))}
            ratio=max(SequenceMatcher(None,s,t,autojunk=False).ratio() for t in forms)
            ranked.append((ratio,c['id']))
        ranked.sort(reverse=True)
        return ranked[0][1] if ranked[0][0]>=.86 and ranked[0][0]-ranked[1][0]>.003 else None
    def players(self,im,seats=4):
        names=[]
        for i,y in enumerate([183,297,410,524][:seats]):
            patch=cv2.cvtColor(im[y-12:y+14,81:114],cv2.COLOR_BGR2GRAY)
            key=(i,);cache=self.faces.get(key)
            if cache is not None and np.mean(cv2.absdiff(patch,cache[0]))<4:
                names.append(cache[1]);continue
            best={}
            for name,ref in self.extra.items():
                if not name.startswith('face_'):continue
                agent=name.split('_')[1]
                for scale in [.78,.88,1,1.10,1.22,1.36]:
                    ref2=cv2.resize(ref,None,fx=scale,fy=scale)
                    if ref2.shape[0]<26 or ref2.shape[1]<33:continue
                    sim=float(cv2.matchTemplate(ref2,patch,cv2.TM_CCOEFF_NORMED).max())
                    best[agent]=max(best.get(agent,0.),sim)
            ranks=sorted(best,key=best.get,reverse=True)
            name=ranks[0] if len(ranks)>1 and best[ranks[0]]>.70 and best[ranks[0]]-best[ranks[1]]>.055 else ''
            self.faces[key]=(patch.copy(),name);names.append(name)
        return names
    def table(self,im):
        # Register the table independently of which kinds of clue have been unlocked.
        g=cv2.cvtColor(im,cv2.COLOR_BGR2GRAY);search=g[65:380,:]
        template=self.extra['tableHead'];best=(0,0,0,0)
        for factor in (.46,.50,.54,.42,.58):
            t=cv2.resize(template,None,fx=factor,fy=factor,interpolation=cv2.INTER_AREA)
            _,s,_,(x,y)=cv2.minMaxLoc(cv2.matchTemplate(search,t,cv2.TM_CCOEFF_NORMED))
            if s>best[0]:best=(s,x,y+65,factor)
        score,x,y,f=best
        if score<.76:return None
        ox=x-200*f;oy=y-255*f
        panel=cv2.warpAffine(im,np.float32([[f,0,ox],[0,f,oy]]),(1150,1510),flags=cv2.WARP_INVERSE_MAP | cv2.INTER_LINEAR)
        ys=np.flatnonzero((panel[324:,82:182].max(2)>175).sum(1)>=5)+324
        result=[]
        for group in np.split(ys,np.where(np.diff(ys)>8)[0]+1):
            if len(group)<6:continue
            top,bottom=int(group[0]),int(group[-1])
            if bottom+26>=panel.shape[0]:continue
            scope,cy=self.table_scope(panel,top,bottom)
            if not scope:continue
            row={}
            for left,right,kind in [(201,322,'件数'),(374,622,'总价'),(617,870,'单件均价'),(898,1040,'占格')]:
                roi=panel[cy-26:cy+27,left:right]
                if kind in ('总价','单件均价'):
                    b,g,r=cv2.split(roi.astype(float));coin=np.flatnonzero(((b>r+35)&(b>135)&(g>70)).sum(0)>=2)
                    if len(coin):roi=roi[:,coin[-1]+2:]
                if roi.size==0:continue
                value,conf=self.reader.read(roi)
                if conf<=.80 or value.lower()=='o':
                    fallback=self.single_digit(roi)
                    if fallback is not None:value,conf=fallback,1
                entry=compact(value,kind,scope)
                if entry and conf>.77:row[kind]=entry
            if '单件均价' in row and float(row['单件均价']['value'])==0:
                del row['单件均价']
            if row.get('件数',{}).get('value')=='0' and all(float(cell['value'])==0 for cell in row.values()):
                for kind in ('总价','占格'):
                    row.setdefault(kind,compact('0',kind,scope))
            result.extend(row.values())
        return result

    def single_digit(self,roi):
        def glyph(gray):
            mask=np.uint8(gray>165)*255;pts=cv2.findNonZero(mask)
            if pts is None:return None
            x,y,w,h=cv2.boundingRect(pts)
            if h<8 or w/h>1.02:return None
            return cv2.resize(mask[y:y+h,x:x+w],(23,32),interpolation=cv2.INTER_AREA)>115
        image=glyph(roi.min(2))
        if image is None:return None
        scores=[]
        for d in '02468':
            template=self.extra.get('digit'+d)
            if template is None:continue
            ref=glyph(template)
            if ref is not None:scores.append(((image&ref).sum()/max(1,(image|ref).sum()),d))
        scores.sort(reverse=True)
        return scores[0][1] if scores and scores[0][0]>.83 and (len(scores)==1 or scores[0][0]-scores[1][0]>.05) else None

    def table_scope(self,panel,top,bottom):
        cy=(top+bottom)//2
        # The size icon always has twelve cells. Read their fill, including
        # unlit cells, so a four-cell or twelve-cell row cannot match a two-cell row.
        xs=np.array([109,124,139,153])
        if top+41<panel.shape[0]:
            levels=panel[np.ix_(np.array([top+5,top+20,top+34]),xs)].min(2)
            filled=levels>180;n=int(filled.sum())
            if n in (1,2,4,6,9,12) and np.all(filled.ravel()==(np.arange(12)<n)) and np.all((levels>180)|((levels>48)&(levels<150))) and panel[top+5,98].max()<60 and panel[top+5,165].max()<60:
                return str(n)+'格',top+20
        roi=panel[max(0,cy-40):cy+41,82:182]
        hsv=cv2.cvtColor(roi,cv2.COLOR_BGR2HSV);h,s,v=cv2.split(hsv)
        mask=(s>150)&(v>150)
        if mask.sum()>160:
            hue=h[mask];counts={q:int(ok.sum()) for q,ok in [('Z',(hue<7)|(hue>172)),('S',(hue>=8)&(hue<36)),('A',(hue>125)&(hue<170)),('B',(hue>=88)&(hue<=125)),('C',(hue>=36)&(hue<88))]}
            q=max(counts,key=counts.get)
            if counts[q]>.70*len(hue):return q,cy
        white=np.uint8(roi.min(2)>165)*255;pts=cv2.findNonZero(white)
        if pts is not None:
            x,y,w,h=cv2.boundingRect(pts)
            if h>=38:
                icon=cv2.resize(white[y:y+h,x:x+w],(28,28),interpolation=cv2.INTER_AREA)>120
                scores={}
                for c,ref in zip(('工业物资','日用服饰','战术装备','珠宝饰品','收藏纪念','音像文件','战术装备'),self.a['icons']):
                    scores[c]=max(scores.get(c,0),(icon&ref).sum()/max(1,(icon|ref).sum()))
                order=sorted(scores,key=scores.get,reverse=True)
                if scores[order[0]]>.70 and scores[order[0]]-scores[order[1]]>.045:return order[0],cy
        return None,cy
    def personal_counter(self,im,require_label=False):
        text,confidence=self.reader.read(im[642:677,920:1075])
        if require_label and '本轮已购' not in text:return None
        match=re.search(r'(\d+)\s*/\s*(\d+)',text)
        if confidence>.75 and match:
            used,limit=map(int,match.groups())
            if 0<=used<=limit<=4 and limit:return used,limit

    def offers(self,im,stage,own_only=False,counter=None):
        rows=[]
        for i,top in enumerate((201,346,493)):
            text,conf=self.reader.read(im[top+6:top+62,903:1202])
            clue=self.clue(text) if conf>.70 else None
            price=after_coin(self.reader,im,929,top+102,1052,top+136)
            # If no next-price coin is visible, keep the offer unknown.
            badge=im[top+71:top+93,904:927].astype(float);b,g,r=cv2.split(badge)
            col=[((r>175)&(g<55)&(b<55)).sum()] if own_only else [((r>160)&(g<90)&(b<100)).sum()]
            if not own_only:
                col.extend([((r>165)&(g>92)&(g<210)&(b<85)).sum(),((r>155)&(b>165)&(g<100)).sum(),
                            ((b>160)&(r<100)&(g<175)).sum()])
            who=int(np.argmax(col))+1 if stage=='线索拍卖' and max(col)>10 else 0
            bidders=[who] if who else []
            if who and not own_only:
                blue,gr,red=cv2.split(im[top+72:top+92,949:1080].astype(float))
                for seat,mask in enumerate(((red>165)&(gr<90)&(blue<100),(red>170)&(gr>90)&(gr<205)&(blue<70),
                                            (red>155)&(blue>165)&(gr<100),(blue>160)&(red<100)&(gr<175)),1):
                    if seat!=who and mask.sum()>14:bidders.append(seat)
            current=number(self.reader,im[top+70:top+94,931:998]) if who and not own_only else None
            badge=im[top+58:top+138,1130:1203]
            green=((badge[:,:,1]>138)&(badge[:,:,0]<110)&(badge[:,:,2]<115)).sum()>100
            label,lc=self.reader.read(im[top+105:top+132,1072:1189])
            if stage=='线索购买' and label.strip()=='免费' and lc<=.88:
                button=im[top+105:top+132,1072:1189]
                retry,confidence=self.reader.read(cv2.resize(button,None,fx=2,fy=2,interpolation=cv2.INTER_CUBIC))
                if retry.strip()=='免费':lc=max(lc,confidence)
            if stage=='线索购买' and price is None and '免费' in label and lc>.88:price=0
            receipt=who==1 and green and clue and conf>.80 and '?' not in text and '？' not in text
            won=bool(who and ((lc>.85 and any(k in label for k in ('已成交','已拍得','已获拍','竞拍成功'))) or receipt))
            closing=False
            if stage=='线索拍卖' and who and current and clue and not won:
                roi=im[top+9:top+92,779:880].astype(float)
                blue,gr,red=cv2.split(roi)
                if ((red>gr*1.5)&(red>blue*1.6)&(red>100)).mean()>.56:
                    mask=np.uint8(im[top+18:top+80,788:873].min(2)>175)*255
                    contours,_=cv2.findContours(mask,cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_SIMPLE)
                    glyphs=[cv2.boundingRect(c) for c in contours if 27<=cv2.boundingRect(c)[3]<=52]
                    if glyphs:
                        x,y,w,h=max(glyphs,key=lambda g:g[2]*g[3])
                        closing=w/h<.73
                        if not closing:
                            glyph=cv2.copyMakeBorder(cv2.cvtColor(mask[y:y+h,x:x+w],cv2.COLOR_GRAY2BGR),4,4,4,4,cv2.BORDER_CONSTANT)
                            digit,sc=self.reader.read(glyph);closing=digit=='0' and sc>.70
            rows.append(dict(slot=i+1,id=clue,cost=price,who=who,bidders=bidders,bid=current,won=won,obtained=bool(green),closing=closing,locked='上限' in label or won,text=text))
            if conf>.78 and names_red_grade(text):rows[-1]['red_clue_visible']=True
            if stage=='线索购买' and lc>.88 and label.strip() in ('购买','免费'):
                rows[-1]['buy_enabled']=True
                rows[-1]['obtained']=False
        if stage=='线索购买':
            counter=counter or self.personal_counter(im)
            if counter:
                used,limit=counter
                remaining=limit-used
                for row in rows:
                    row['remaining_purchases']=remaining
                    row['purchase_limit']=limit
                    if used==0:row['obtained']=False
                    if not remaining:row['locked']=True
        return rows
    def is_lobby(self,im):
        gray=cv2.cvtColor(im,cv2.COLOR_BGR2GRAY);t=self.extra.get('lobby')
        title=t is not None and cv2.matchTemplate(gray[50:113,35:240],t,cv2.TM_CCOEFF_NORMED).max()>=.79
        if not title and self.reader.read(im[51:96,106:230])[0]!='拍卖大亨':return False
        # This fixed card title identifies the lobby for every selection.
        return '新贵场' in self.reader.read(im[417:453,534:745])[0]

    def settlement(self,im,total,own_only=False):
        button=im[615:644,605:675]
        label,confidence=self.reader.read(button)
        if label!='下一步' or confidence<.76:
            label,confidence=self.reader.read(cv2.resize(button,None,fx=2,fy=2,interpolation=cv2.INTER_CUBIC))
        pending=dict(final_ready=False,winner=None,nets={},net=None)
        if label!='下一步' or confidence<.76 or not total or total%50:return pending
        seats=[];nets={}
        expense=receipt_amount(self.reader,255-im[363:383,441:541])
        gain=receipt_signed(self.reader,im[425:452,350:482])
        if expense is None or gain is None or total-expense!=gain:return pending
        for x in (327,417,507):
            badge=im[529:541,x-26:x+26].astype(float)
            b,g,r=cv2.split(badge)
            counts=[((r>155)&(g<95)&(b<90)).sum(),((r>155)&(g>100)&(g<215)&(b<80)).sum(),
                    ((r>150)&(b>140)&(g<110)).sum(),((b>152)&(r<104)&(g<185)).sum()]
            if max(counts)<30:continue
            seat=int(np.argmax(counts))+1;seats.append(seat)
            roi=im[544:571,x-44:x+44]
            amount=receipt_signed(self.reader,roi)
            if amount is None:return pending
            if not own_only or seat==1:nets[seat]=amount
        valid=len(set(seats))==len(seats)
        winner=next(iter(set(range(1,5))-set(seats))) if valid and len(seats)==3 else None
        # All three payouts appear after the inventory reveal, including when it is skipped.
        # The Next button and the winner's arithmetic are already valid during the count-up.
        if winner is None:return pending
        if own_only:
            net=gain if winner==1 else nets.get(1)
            return dict(final_ready=True,net=net,own_won=winner==1,own_expense=expense if winner==1 else None)
        if len(nets)!=3:return pending
        nets[winner]=gain
        return dict(final_ready=True,winner=winner,winner_expense=expense,winner_gain=gain,nets=nets,net=nets.get(1))

    def role_dialog(self,im,read_names=True):
        title,cf=self.reader.read(im[174:208,218:330])
        if title!='角色选择' or cf<.86:return None
        if not read_names:return dict(stage='角色选择')
        selected,cf=self.reader.read(im[260:302,740:866]);available={}
        gray=cv2.cvtColor(im,cv2.COLOR_BGR2GRAY)
        for low,high,ty in ((256,296,308),(346,413,446),(479,551,583)):
            for x in (248,363,478,593):
                name,score=self.reader.read(im[ty-12:ty+16,x-2:x+96])
                if score<.82 or 'face_'+name+'_select' not in self.extra:
                    patch=gray[low:high,x:x+94]
                    ratings=sorted([(float(cv2.matchTemplate(patch,cv2.resize(img,(94,high-low)),cv2.TM_CCOEFF_NORMED)[0,0]),tag.split('_')[1])
                                    for tag,img in self.extra.items() if tag.endswith('_select')],reverse=True)
                    name=ratings[0][1] if ratings[0][0]>.85 and ratings[0][0]-ratings[1][0]>.07 else ''
                if name:available[name]=(x+45,ty-27)
        ok,oc=self.reader.read(im[566:606,751:1002])
        return dict(stage='角色选择',selected=selected if cf>.85 else '',available=available,confirm=ok=='确定' and oc>.86)

    def final(self,im,read_names=True):
        g=cv2.cvtColor(im,cv2.COLOR_BGR2GRAY);bids=[];seats=[];roles=['']*4
        for y in (235,306,378,449):
            value=after_coin(self.reader,im,993,y-16,1147,y+15)
            if value is None:value=number(self.reader,im[y-15:y+16,1034:1146])
            bids.append(value)
            b,green,r=cv2.split(im[y-12:y+12,1156:1183].astype(float))
            sizes=[((r>155)&(green<95)&(b<90)).sum(),((r>164)&(green>98)&(green<216)&(b<85)).sum(),
                   ((r>150)&(b>140)&(green<120)).sum(),((b>152)&(r<104)&(green<182)).sum()]
            seat=int(np.argmax(sizes))+1 if max(sizes)>14 else 0
            seats.append(seat)
            if seat and read_names:
                rated=sorted([(float(cv2.matchTemplate(g[y-25:y+23,856:974],tmp,cv2.TM_CCOEFF_NORMED).max()),tag[10:]) for tag,tmp in self.extra.items() if tag.startswith('finalface_')],reverse=True)
                if rated and rated[0][0]>.83:roles[seat-1]=rated[0][1]
        f=dict(bids=bids,seats=seats,leading=bool(bids[0] and seats[0]==1),empty=all(p==0 for p in bids))
        if bids[0] is not None and all(b is None or b<=bids[0] for b in bids[1:]):
            f['highest']=bids[0]
            f['leader']=seats[0] if bids[0] else 0
        f.update(self.final_controls(im))
        return f,roles

    def own_final(self,im):
        # The standing market price sets the first reachable tick. Read only the
        # public top price and the red self seat when looking up amounts.
        def amount(y):
            value=after_coin(self.reader,im,993,y-16,1147,y+15)
            return value if value is not None else number(self.reader,im[y-15:y+16,1034:1146])
        f=self.final_controls(im)
        highest=amount(235)
        if highest is not None:f.update(highest=highest,empty=highest==0)
        for y in (235,306,378,449):
            b,g,r=cv2.split(im[y-12:y+12,1156:1183].astype(float))
            if ((r>175)&(g<55)&(b<55)).sum()>25:
                own=highest if y==235 else amount(y)
                f.update(seats=[1],bids=[own],leading=y==235 and bool(highest))
                break
        return f

    def final_controls(self,im):
        f={}
        label,conf=self.reader.read(im[486:525,841:1148])
        price=re.search(r'(?:我的出价|出价预览)[：:]?([\d,.，]+)',label)
        if price and conf>.8:f['preview']=int(re.sub(r'\D','',price[1]))
        else:
            roi=im[488:522,875:1145].copy()
            b,green,r=cv2.split(roi.astype(float));roi[(r<132)|(green<80)|(r-b<75)]=0
            val=number(self.reader,roi)
            if val is not None:f['preview']=val
        step_text,cf=self.reader.read(im[545:585,926:1055]);m=re.search(r'\+([\d,.，]+)',step_text)
        if m and cf>.75:
            step=int(re.sub(r'\D','',m[1]))
            if step in (20000,250000,500000):f['step']=step
        txt,cf=self.reader.read(im[641:678,900:1095]);left=re.search(r'(?:次数|次数耗尽)[：:]?([0-5])',txt)
        if left and cf>.75:f['left']=int(left[1])
        if '次数耗尽' in txt and cf>.8:f['left']=0
        sec=self.clock_seconds(im)
        if sec is not None:f['seconds']=sec
        return f

    def clock_seconds(self,im):
        sec=number(self.reader,im[64:99,622:656])
        if sec is None:sec=number(self.reader,im[60:104,614:664])
        return sec if sec is not None and 0<=sec<=120 else None

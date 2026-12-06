from collections import deque, OrderedDict
from hashlib import blake2s
from pathlib import Path
import math
import re

import cv2
import numpy as np
import onnxruntime as ort
from evidence import Evidence,after_coin,number,receipt_amount
from gold_art import GoldArt
from category_evidence import reveal_message,grade_reveal
from clue_rules import names_red_grade

BASE = Path(__file__).resolve().parent
CATS = ['工业物资','日用服饰','战术装备','珠宝饰品','收藏纪念','音像文件']
COUNT_SUBJECT = re.compile(r'(?:(?:所有|全部)?(?:[CBASZ]级|(?:'+'|'.join(CATS)+r')类)|所有|全部)藏品的',re.I)
RECORD_PREFIX = re.compile(r'^(公共|个人|竞拍)线[索素]{1,2}[:：]')
X0,Y0,DX,DY=179,199,45.1,45.35
def normalize(bgr):
    h,w=bgr.shape[:2]
    # Use the centered 16:9 game viewport, registered against a static HUD label below.
    aw,ah=min(w,round(h*16/9)),min(h,round(w*9/16))
    x,y=(w-aw)//2,(h-ah)//2
    scaled=cv2.resize(bgr[y:y+ah,x:x+aw,:3],(1280,720),interpolation=cv2.INTER_AREA)
    return cv2.copyMakeBorder(scaled,40,40,0,0,cv2.BORDER_CONSTANT)

def icon_mask(im,x,y,w,h,radius=16,contrast=None):
    cx,cy=round(X0+(x+w/2)*DX),round(Y0+(y+h/2)*DY)
    roi=im[cy-radius:cy+radius+1,cx-radius:cx+radius+1].astype(np.float32)
    # Category symbols are light and nearly neutral on top of the quality tint.
    light=roi.min(axis=2)
    if contrast is None:
        threshold=max(55,np.percentile(light,18)+24)
    else:
        low,high=np.percentile(light,[15,85])
        if high-low<50:return None
        threshold=low+contrast*(high-low)
    mask=np.uint8(light>threshold)*255
    n,labels,stats,_=cv2.connectedComponentsWithStats(mask)
    for i in range(1,n):
        if stats[i,4]<3:mask[labels==i]=0
    pts=cv2.findNonZero(mask)
    if pts is None:return None
    ox,oy,ow,oh=cv2.boundingRect(pts)
    if min(ow,oh)<6 or np.count_nonzero(mask)<32:return None
    return cv2.resize(mask[oy:oy+oh,ox:ox+ow],(28,28),interpolation=cv2.INTER_AREA)>120

def tile_quality(bgr):
    b,g,r=map(float,bgr)
    if max(b,g,r)-min(b,g,r)<20:return '?' if 42<min(b,g,r)<170 else ''
    if b>1.35*g and r>g*1.8 and b>r*1.22:return 'A'
    if r>g*2 and r>b*2:return 'Z'
    if r>1.5*b and g>1.6*b and r>g*1.08:return 'S'
    if g>r*1.35 and g>b*1.27:return 'C'
    if b>r*1.7 and b>g*1.35 and g>r*1.3:return 'B'
    return ''

def grid_rows(im):
    # Detect the dark bezel against its metal surround. Filled, unfilled and
    # unrevealed cells all share this edge, so a blank row cannot imply a bottom.
    gray=cv2.cvtColor(im,cv2.COLOR_BGR2GRAY)
    for n in range(3,13):
        y=round(Y0+n*DY)
        if y+10>=gray.shape[0]:break
        across=gray[y+5:y+9,185:704]
        if np.percentile(across,20)>38:
            for x in (175,718):
                if np.median(gray[y-8:y-4,x:x+3])<34 and np.median(gray[y+5:y+9,x:x+3])>40:
                    return n
    return None


def complete_board(im,rows,marks):
    if not rows:return False
    covered={(x,y) for m in marks for x in range(m['x']-1,m['x']-1+(m['w'] or 1))
             for y in range(m['y']-1,m['y']-1+(m['h'] or 1))}
    for y in range(rows):
        for x in range(12):
            if (x,y) in covered:continue
            i,j=round(X0+x*DX),round(Y0+y*DY)
            interior=im[j+5:j+39:2,i+5:i+39:2]
            # The empty slot has a dark textured interior. An unparsed icon,
            # black border, dialog or overlay must not count as an empty slot.
            if interior.max()>28 or not 3<=interior.mean()<=18 or interior.std()<.8:return False
    return True


def red_art_absent(im,rows,marks):
    # Used on native game-window captures only. Search the entire warehouse
    # for a possible red card, including regions the tile segmenter missed.
    if not rows or any(m.get('q')=='Z' for m in marks):return False
    x0,y0=int(X0),int(Y0)
    crop=im[y0:round(Y0+rows*DY),x0:round(X0+12*DX)]
    b,g,r=cv2.split(crop.astype(np.float32))
    red=np.uint8((r>44)&(r>1.4*g+5)&(r>1.4*b+5))
    for m in marks:
        if not m.get('q') or not (m.get('id') or m.get('illustrated')):continue
        x,y=m['x']-1,m['y']-1
        left,right=round(X0+x*DX)-x0,round(X0+(x+m['w'])*DX)-x0
        top,bottom=round(Y0+y*DY)-y0,round(Y0+(y+m['h'])*DY)-y0
        red[top:bottom,left:right]=0
    regions=cv2.connectedComponentsWithStats(red)[2][1:]
    return not any(w>=3 and h>=3 and size>=12 for _,_,w,h,size in regions)


def exposed_tile(im,m):
    x,y=m['x']-1,m['y']-1
    if not m['w']:
        left,top=round(X0+x*DX),round(Y0+y*DY)
        corners=[im[top+j:top+j+4,left+i:left+i+4] for i in (6,33) for j in (6,33)]
        return dashed_marker(im,x,y) and all(tile_quality(np.median(c,axis=(0,1)))==(m['q'] or '?') for c in corners)
    if m.get('id') or m.get('catalog_art_category'):return True
    left,top=round(X0+x*DX),round(Y0+y*DY)
    right,bottom=round(X0+(x+m['w'])*DX)-2,round(Y0+(y+m['h'])*DY)-2
    edges=(im[top:top+5,left+5:right-5].max(axis=(0,2)),
           im[bottom-5:bottom,left+5:right-5].max(axis=(0,2)),
           im[top+5:bottom-5,left:left+5].max(axis=(1,2)),
           im[top+5:bottom-5,right-5:right].max(axis=(1,2)))
    return all(np.count_nonzero(edge>=100)>=.8*len(edge) for edge in edges)

def blank_category_center(im,m):
    cx=round(X0+(m['x']-1+(m['w'] or 1)/2)*DX)
    cy=round(Y0+(m['y']-1+(m['h'] or 1)/2)*DY)
    patch=im[cy-12:cy+12,cx-12:cx+12]
    return patch.shape[:2]==(24,24) and np.ptp(patch,axis=(0,1)).max()<22

def dashed_marker(im,x,y):
    left,top=round(X0+x*DX),round(Y0+y*DY)
    def broken(strip):
        low,high=np.percentile(strip,(15,85))
        if high-low<24:return False
        bright=strip>(low+high)/2
        return np.count_nonzero(bright[1:]!=bright[:-1])>=3
    horizontal=im[top:top+5,left+6:left+39].max(axis=(0,2))
    vertical=im[top+6:top+39,left:left+5].max(axis=(1,2))
    return broken(horizontal) and broken(vertical)

def match_category(mask,assets,minimum,margin):
    if mask is None:return ''
    best={}
    for i,t in zip((0,1,2,3,4,5,2),assets['icons']):
        best[i]=max(best.get(i,0),np.logical_and(mask,t).sum()/max(np.logical_or(mask,t).sum(),1))
    scores=sorted(((s,i) for i,s in best.items()),reverse=True)
    return CATS[scores[0][1]] if scores[0][0]>minimum and scores[0][0]-scores[1][0]>margin else ''


def category_at(im,assets,x,y,w,h,radius=16,plain_outline=False):
    cat=match_category(icon_mask(im,x,y,w,h,radius),assets,.72,.04)
    if not cat and plain_outline:
        # The shadow of a white rim can enter the outermost pixels of the
        # symbol crop. Check the inner glyph on both sides of its midtone.
        first=match_category(icon_mask(im,x,y,w,h,15,.43),assets,.77,.095)
        if first and first==match_category(icon_mask(im,x,y,w,h,15,.56),assets,.77,.095):return first
    if cat or radius!=14:return cat
    # A translucent window dims the dashed marker while its symbol can
    # still be legible. Require agreement at two local contrast levels.
    first=match_category(icon_mask(im,x,y,w,h,16,.22),assets,.75,.1)
    if first and first==match_category(icon_mask(im,x,y,w,h,16,.32),assets,.75,.1):return first
    return ''


def has_card_checks(card):
    # Full artwork is printed on a fine checkerboard. Silhouettes have a
    # smooth fill, even when the reveal animation tints both kinds of card.
    gray=cv2.cvtColor(card[5:-5,5:-5],cv2.COLOR_BGR2GRAY).astype(np.float32)
    matches=0
    for corner in (gray[:13,:13],gray[:13,-13:],gray[-13:,:13],gray[-13:,-13:]):
        detail=corner-cv2.GaussianBlur(corner,(0,0),1.5)
        if detail.std()<.8:continue
        def alternates(lines):
            for shift in (2,3):
                a,b=lines[shift:],lines[:-shift]
                if (a*b).sum()<-.45*np.linalg.norm(a)*np.linalg.norm(b):return True
            return False
        if alternates(detail) and alternates(detail.T):matches+=1
    return matches>=3


def illustrated_items(im,rows,gold_art=None,assets=None):
    # A revealed illustration spans a single card. Its artwork can have a
    # completely different hue in every cell. Locate its enclosing card first.
    x0,y0=int(X0),int(Y0)
    crop=im[y0:round(Y0+rows*DY),x0:round(X0+12*DX)]
    mask=np.uint8(crop.max(2)>18)
    components=cv2.connectedComponentsWithStats(mask,8)[2]
    items=[]
    for left,top,width,height,pixels in components[1:]:
        x,y=round(left/DX),round(top/DY)
        w,h=round(width/DX),round(height/DY)
        if not (1<=w<=4 and 1<=h<=4 and x+w<=12 and y+h<=rows):continue
        if abs(left-x*DX)>4 or abs(top-y*DY)>4 or not (-7<=width-w*DX<=1 and -7<=height-h*DY<=1):continue
        card=crop[top:top+height,left:left+width]
        corners=[card[a:a+4,b:b+4] for a in (4,height-8) for b in (4,width-8)]
        grades=[tile_quality(np.median(c,axis=(0,1))) for c in corners]
        q=next((v for v in 'CBASZ' if grades.count(v)>=3),'')
        if not q and grades.count('')==2 and len(set(grades))==2 and has_card_checks(card):
            q=next((v for v in 'CBASZ' if v in grades),'')
        if w==h==1 and dashed_marker(im,x,y):continue
        hsv=cv2.cvtColor(card,cv2.COLOR_BGR2HSV)
        colored=(hsv[:,:,1]>90)&(hsv[:,:,2]>60)
        bins=np.bincount(hsv[:,:,0][colored]//15,minlength=12)
        tile=dict(x=x+1,y=y+1,w=w,h=h,q=q,cat='',id=0,owner='1P')
        # Newly exposed silhouettes can still be dim while their borders fade in.
        # A continuous four-sided rim distinguishes these from individual black slots.
        if not q and pixels>=.94*width*height:
            samples=np.array([np.median(c,axis=(0,1)) for c in corners])
            if samples.max()<=45:
                edges=(card[:3,5:-5].max(axis=0),card[-3:,5:-5].max(axis=0),
                       card[5:-5,:3].max(axis=1),card[5:-5,-3:].max(axis=1))
                if all(np.percentile(edge.max(axis=1),10)>=52 for edge in edges):
                    rims={tile_quality(np.median(edge,axis=0)) for edge in edges}
                    if samples.min()>=20 and np.ptp(samples,axis=1).max()<6:
                        tile['confirmed_ungraded']=True
                    elif len(rims)==1 and next(iter(rims)) in tuple('CBASZ') and {tile_quality(s*2) for s in samples}==rims:
                        tile['q']=next(iter(rims))
                    else:continue
                    if assets:tile['cat']=category_at(im,assets,x,y,w,h,plain_outline=True)
                    items.append(tile)
                    continue
        if pixels<.70*width*height or np.sum(bins>max(12,width*height*.018))<3:
            # A monochrome illustration may have a disconnected dark interior.
            # Verify the catalog sprite across the whole rectangle before
            # trying to segment its interior into individual items.
            if not q:continue
            if q in ('S','Z') and gold_art is not None:
                gold_art.read(im,[tile],X0,Y0,DX,DY)
            if not tile['id'] and has_card_checks(card):tile['illustrated']=True
            elif not tile['id']:
                if not assets or w*h==1 or grades.count(q)!=4 or pixels<.88*width*height:continue
                # A continuous rectangle with four matching corners still proves
                # one item when its illustration cannot be named.
                tile['cat']=category_at(im,assets,x,y,w,h,plain_outline=True)
        else:tile['illustrated']=True
        if tile.get('illustrated') and not tile['q'] and grades.count('')==2 and len(set(grades))==2:
            tile['q']=next((v for v in 'CBASZ' if v in grades),'')
        items.append(tile)
    return items

def board(im,assets,rows=10,gold_art=None):
    art=illustrated_items(im,rows,gold_art,assets)
    covered={(x,y) for m in art for x in range(m['x']-1,m['x']-1+m['w']) for y in range(m['y']-1,m['y']-1+m['h'])}
    colors={}
    for y in range(rows):
        for x in range(12):
            if (x,y) in covered:continue
            left,top=round(X0+x*DX),round(Y0+y*DY)
            q=tile_quality(np.median(im[top+6:top+14,left+6:left+14],axis=(0,1)))
            if q:colors[x,y]=q
    partial={pos for pos in colors if dashed_marker(im,*pos)}
    def connected(x,y,nx,ny):
        if (x,y) in partial or (nx,ny) in partial:return False
        if colors.get((x,y))!=colors.get((nx,ny)):return False
        if x!=nx:
            i,j=round(X0+max(x,nx)*DX),round(Y0+y*DY)
            line=im[j+7:j+16,i-3:i+4].max(axis=2).min(axis=1)
        else:
            i,j=round(X0+x*DX),round(Y0+max(y,ny)*DY)
            line=im[j-3:j+4,i+7:i+16].max(axis=2).min(axis=0)
        return np.median(line)>28
    seen=set(); marks=[]
    for pos,q in colors.items():
        if pos in seen:continue
        queue=deque([pos]);seen.add(pos);cells=[]
        while queue:
            x,y=queue.popleft();cells.append((x,y))
            for nx,ny in ((x-1,y),(x+1,y),(x,y-1),(x,y+1)):
                if (nx,ny) in colors and (nx,ny) not in seen and connected(x,y,nx,ny):
                    seen.add((nx,ny));queue.append((nx,ny))
        x,y=min(a for a,b in cells),min(b for a,b in cells)
        w,h=max(a for a,b in cells)-x+1,max(b for a,b in cells)-y+1
        if w*h!=len(cells) or max(w,h)>4:continue
        if q in ('S','Z'):
            left,top=round(X0+x*DX),round(Y0+y*DY)
            right,bottom=round(X0+(x+w)*DX),round(Y0+(y+h)*DY)
            corners=[im[t:t+4,l:l+4] for t in (top+6,bottom-12) for l in (left+6,right-12)]
            if sum(tile_quality(np.median(c,axis=(0,1)))==q for c in corners)<3:continue
        cat=category_at(im,assets,x,y,w,h,14 if (x,y) in partial else 16,
                        plain_outline=q=='?' and (x,y) not in partial)
        if w==h==1:
            i,j=round(X0+x*DX),round(Y0+y*DY)
            strip=im[j:j+5,i+6:i+39].max(axis=2).max(axis=0).astype(float)
            # A dashed rim has repeated troughs. Solid rims are uniform even on green items.
            if (x,y) in partial or np.percentile(strip,90)-np.percentile(strip,12)>27:w=h=0
        marks.append(dict(x=x+1,y=y+1,w=w,h=h,q='' if q=='?' else q,cat=cat,id=0,owner='1P'))
    return sorted(marks+art,key=lambda m:(m['y'],m['x']))

def line_images(im):
    # Segment the white and amber card labels into their one or two printed lines.
    b,g,r=cv2.split(im)
    mask=((r>155)&(g>78)&((b<115)|((b>142)&(g>145)))).astype(np.uint8)
    ys=np.flatnonzero(mask.sum(axis=1)>=3)
    if not len(ys):return []
    groups=np.split(ys,np.where(np.diff(ys)>3)[0]+1);out=[]
    for grp in groups:
        if len(grp)<4:continue
        y1,y2=int(grp[0]),int(grp[-1])+1
        xs=np.flatnonzero(mask[y1:y2].sum(axis=0)>0)
        if len(xs)<2:continue
        x1,x2=int(xs[0]),int(xs[-1])+1
        line=im[max(0,y1-2):y2+2,max(0,x1-2):x2+2]
        # Invert light text onto a clean white background for the scene text model.
        value=line.max(axis=2)
        clean=cv2.cvtColor(255-np.clip((value.astype(float)-50)*1.38,0,255).astype('uint8'),cv2.COLOR_GRAY2BGR)
        out.append(cv2.copyMakeBorder(clean,3,3,4,4,cv2.BORDER_CONSTANT,value=(255,255,255)))
    return out

class Reader:
    def __init__(self,model):
        opts=ort.SessionOptions();opts.intra_op_num_threads=3;opts.inter_op_num_threads=1
        self.session=ort.InferenceSession(str(model),opts,providers=['CPUExecutionProvider'])
        self.keys=['']+self.session.get_modelmeta().custom_metadata_map['character'].splitlines()+[' ']
        self.cache=OrderedDict()
        self.input=self.session.get_inputs()[0].name
    def read(self,im):
        token=im.shape,blake2s(im.tobytes(),digest_size=16).digest()
        if token in self.cache:
            self.cache.move_to_end(token)
            return self.cache[token]
        result=[];confidence=[]
        for line in line_images(im):
            width=max(12,round(48*line.shape[1]/line.shape[0]))
            norm=cv2.resize(line,(width,48)).astype('float32').transpose(2,0,1)/127.5-1
            pred=self.session.run(None,{self.input:norm[None]})[0][0]
            indices=pred.argmax(1);keep=(indices!=0)&np.r_[True,indices[1:]!=indices[:-1]]
            result.append(''.join(self.keys[i] for i in indices[keep]));confidence.extend(pred.max(1)[keep])
        value=''.join(result).replace(' ','').replace('轮廊','轮廓').replace('减品','藏品'),float(np.mean(confidence)) if confidence else 0.
        self.cache[token]=value
        if len(self.cache)>300:self.cache.popitem(last=False)
        return value

def parse_stat(text):
    text=text.replace('，',',').replace('．','.').replace('：','为').replace('服饰日用','日用服饰')
    top=re.fullmatch(r'本场藏品的最高品质为([CBASZ])级?[。.]?',text)
    if top:return dict(scope='全部',kind='最高品质',value=str('CBASZ'.index(top[1])),owner='1P')
    witness=re.fullmatch(r'随机1件(最高品质|占格最多)藏品的(价值|占格数)为(\d+(?:,\d{3})*)(格)?[。.]?',text)
    if witness:
        n=int(witness[3].replace(',',''))
        kind=witness[1]+('单价' if witness[2]=='价值' else '单件占格')
        if (witness[2]=='价值' and n>=50 and n%50==0) or (witness[2]=='占格数' and 1<=n<=120):
            return dict(scope='全部',kind=kind,value=str(n),owner='1P')
    if any(s in text for s in ['?','？','随机','最高','最多','最少']):return None
    # Read the value after the metric. The preceding scope can itself contain "为4格".
    label=re.search(r'(?:平均单件价值|平均单价|每格(?:的)?均价|总占格数|总?数量|总?件数|总价值)',text)
    if not label:return None
    if label[0] in ('数量','件数') and not COUNT_SUBJECT.fullmatch(text[:label.start()]):return None
    m=re.fullmatch(r'(?:为|是)(\d[\d,]*(?:\.\d{1,2})?)(件|格)?[。.！]?',text[label.end():])
    if not m:return None
    raw=m[1]
    if ',' in raw and not re.fullmatch(r'\d{1,3}(?:,\d{3})+(?:\.\d{1,2})?',raw):return None
    v=raw.replace(',','')
    grade=re.search(r'([CBASZ])级',text,re.I)
    size=re.search(r'恰好为?(\d+)格',text)
    scope=next((c for c in CATS if c in text),'')
    if not scope:scope=grade[1].upper() if grade else size[1]+'格' if size else '全部' if '所有藏品' in text or '全部藏品' in text else ''
    kind={'平均单件价值':'单件均价','平均单价':'单件均价','每格均价':'每格均价','每格的均价':'每格均价',
          '总占格数':'占格','总价值':'总价'}.get(label[0],'件数')
    if not kind or not scope:return None
    if (kind=='件数' and m[2]=='格') or (kind=='占格' and m[2]=='件'):return None
    if kind in ('占格','件数') and ('.' in v or int(v)>120):return None
    if kind=='总价' and ('.' in v or int(v)%50):return None
    if '均价' in kind and float(v)==0:return None
    return dict(scope=scope,kind=kind,value=v,owner='1P')

def score(im,template,x,y):
    h,w=template.shape[:2];roi=im[y-2:y+h+2,x-2:x+w+2]
    return float(cv2.matchTemplate(roi,template,cv2.TM_CCOEFF_NORMED).max())

class Vision:
    def __init__(self,root=BASE):
        self.manual_roles=None
        self.valuation_only=False
        self.own_only=False
        self.assets=dict(np.load(root/'templates.npz'))
        self.reader=Reader(root/'reader.onnx')
        self.evidence=Evidence(root,self.reader,self.assets)
        self.gold_art=GoldArt(root)
        self.receipt_board=None
        self.receipt_candidate=None
        self.board_pixels=None
        self.board_marks=[]
    def read_board(self,im,rows):
        # Keep only the last board. Clocks and clue cards outside it can change
        # on every frame while the item boundaries and icons stay identical.
        crop=im[int(Y0)-2:round(Y0+rows*DY)+3,int(X0)-2:round(X0+12*DX)+3]
        if self.board_pixels is None or not np.array_equal(crop,self.board_pixels):
            self.board_marks=board(im,self.assets,rows,self.gold_art)
            self.board_pixels=crop.copy()
        return [m.copy() for m in self.board_marks]
    def seat_names(self,im):
        if self.own_only:return self.evidence.players(im,seats=1)+['']*3
        return list(self.manual_roles) if self.manual_roles is not None else self.evidence.players(im)
    def read_final_bid(self,im,result):
        result['final']=self.evidence.own_final(im)
        wallet=im[64:90,1040:1136]
        balances=[number(self.reader,roi) for roi in (wallet,cv2.resize(wallet,None,fx=2,fy=2,interpolation=cv2.INTER_CUBIC))]
        result['wallet']=min((v for v in balances if v is not None),default=None)
        result['spent']=after_coin(self.reader,im,929,148,1130,178,retry=True)
        return result

    def inspect(self,im,on_clue=None,*,saved_board=False,final_locked=False):
        a=self.assets
        labels=self.evidence.extra
        receipt_screen=(score(im,labels['settlement'],305,338)>.89 and np.std(im[338:359,305:389])>22
                        or score(im,labels['settlementExpense'],451,340)>.89
                        and score(im,labels['settlementGain'],375,407)>.89)
        if receipt_screen:
            if self.valuation_only:return dict(stage='结算')
            pending=dict(stage='结算',total=None,final_ready=False)
            if self.own_only:
                warehouse=im[233:578,591:1004]
                hsv=cv2.cvtColor(warehouse,cv2.COLOR_BGR2HSV)
                filled=(hsv[:,:,1]>65)&(hsv[:,:,2]>50)
                # Compare occupied grid cells. The illustrated items and their
                # highlights can still animate after all the cells are open.
                outline=cv2.resize(filled.astype('float32'),(12,10),interpolation=cv2.INTER_AREA)>.22
                stable=self.receipt_board is not None and np.count_nonzero(outline!=self.receipt_board)<=1
                self.receipt_board=outline
                if not stable or not outline.any():
                    self.receipt_candidate=None
                    return pending
                pending['warehouse_visible']=True
            digits=255-im[363:383,296:394]
            total=receipt_amount(self.reader,digits)
            receipt=self.evidence.settlement(im,total,own_only=self.own_only)
            if self.own_only:
                candidate=(total,receipt.get('net'),receipt.get('own_won'),receipt.get('own_expense')) if receipt['final_ready'] else None
                confirmed=candidate is not None and candidate==self.receipt_candidate
                self.receipt_candidate=candidate
                if not confirmed:return pending
            return dict(stage='结算',total=total if receipt['final_ready'] else None,**receipt)
        self.receipt_board=self.receipt_candidate=None
        banner=self.evidence.extra.get('early_enter')
        if banner is not None and score(cv2.cvtColor(im,cv2.COLOR_BGR2GRAY),banner,639,426)>.87:
            matched=[]
            if not (self.valuation_only or self.own_only):
                gray=cv2.cvtColor(im,cv2.COLOR_BGR2GRAY)
                matched=[name.removeprefix('earlyPortrait_') for name,t in self.evidence.extra.items()
                         if name.startswith('earlyPortrait_') and score(gray,t,477,354)>.87]
            return dict(stage='抢拍公示',turn=0,early_role=matched[0] if len(matched)==1 else '',
                        rows=None,marks=None,stats=[],text=['即将进入终拍环节'],spent=None,reference=None,
                        roles=['']*4,offers=[],fee=None,wallet=None,final={})
        header=score(im,a['header'],410,130)>.76 and np.std(im[130:150,410:485])>np.std(a['header'])*.48
        official=score(im,self.evidence.extra['finalTitle'],486,70)>.89 or score(im,self.evidence.extra['finalStage'],701,70)>.90
        if self.own_only and saved_board and official:
            return self.read_final_bid(im,dict(stage='最终拍卖',turn=0,rows=None,marks=None,
                                               reference=None,stats=[],text=[],offers=[],fee=None))
        if not header and not official:
            if self.evidence.is_lobby(im):return dict(stage='选场')
            roles=self.evidence.role_dialog(im,read_names=self.manual_roles is None)
            if roles:return roles
        stages=['线索购买','公共线索','线索拍卖']
        phases=[score(im,a['p'+str(i)],700,69) for i in range(3)]
        stage=stages[int(np.argmax(phases))] if max(phases)>.70 else '竞拍界面'
        rounds=[score(im,a['r'+str(i)],491,69) for i in range(1,5)]
        turn=int(np.argmax(rounds))+1 if max(rounds)>.83 else 0
        if final_locked and not (turn and stage in stages):
            # Stickers and open drawers can hide the title. Only read prices
            # when the bid controls themselves identify the final auction.
            bottom=self.reader.read(im[684:726,815:966])[0]
            if '最低出价' in bottom or '确认出价' in bottom:
                return self.read_final_bid(im,dict(stage='最终拍卖',turn=0,marks=None,rows=None,
                                                   reference=None,stats=[],text=[],offers=[],fee=None))
            return None
        panel=float(cv2.matchTemplate(im[149:177,853:1030],a['spentHeader'],cv2.TM_CCOEFF_NORMED).max())>.75
        counter=None
        if self.own_only and not official and (not panel or not header) and stage in ('线索购买','竞拍界面'):
            # The floating window may cover the investment header. The personal
            # purchase counter stays visible even after the player buys one card.
            counter=self.evidence.personal_counter(im,require_label=True)
            if counter:stage='线索购买';panel=True
        if self.own_only and header and not official and (stage=='线索拍卖' and not panel or stage=='竞拍界面'):
            # The overlay can cover the title or investment label while the
            # public clue bid buttons and the round numeral stay visible.
            for top in (201,346,493):
                label,confidence=self.reader.read(im[top+105:top+132,1072:1189])
                if label=='竞价' and confidence>.85:
                    panel=True;stage='线索拍卖'
                    if not turn:
                        digits=[score(im,a['r'+str(i)][:,:45],491,69) for i in range(1,5)]
                        next_best,best=sorted(digits)[-2:]
                        if best>.93 and best-next_best>.06:turn=digits.index(best)+1
                    break
        result=dict(turn=turn,stage=stage,stats=[],text=[],spent=None,reference=self.reference(im) if header else None,
                    offers=[],fee=None,wallet=None,final={})
        if self.own_only and stage=='线索购买' and panel and not official:
            result['shop_seconds']=self.evidence.clock_seconds(im)
        if not official and not panel and self.read_records(im,result):
            result.update(stage='线索记录',marks=None,rows=None)
            return result
        if self.own_only and stage=='线索购买' and (header or counter) and panel and not official:
            result['offers']=self.evidence.offers(im,stage,own_only=True,counter=counter)
        fast=header and panel and not official and stage in ('线索购买','公共线索')
        if fast:self.read_cards(im,stage,result,on_clue)
        partial_board=not header and self.own_only and counter and stage=='线索购买'
        rows=grid_rows(im) if header or partial_board else None
        marks=self.read_board(im,rows or 10) if header or partial_board and rows else None
        if partial_board and marks:marks=[m for m in marks if exposed_tile(im,m)]
        result.update(rows=rows,marks=marks,
                      roles=self.seat_names(im) if header or counter or self.manual_roles is not None else ['']*4)
        if result['marks']:
            self.gold_art.read(im,result['marks'],X0,Y0,DX,DY)
        if self.own_only and (header or partial_board) and rows:
            for m in result['marks']:
                if not m['w'] and not m['h'] and dashed_marker(im,m['x']-1,m['y']-1):
                    m['confirmed_dashed']=True
                x,y=m['x']-1,m['y']-1
                if not m['q']:
                    i,j=round(X0+x*DX),round(Y0+y*DY)
                    sample=im[j+6:j+14,i+6:i+14]
                    if tile_quality(np.median(sample,axis=(0,1)))=='?' and sample.std()<9:
                        m['confirmed_ungraded']=True
                if not m['cat'] and blank_category_center(im,m):m['confirmed_no_category']=True
            result['board_complete']=bool(header and complete_board(im,rows,result['marks']))
            if stage=='线索购买' and turn in (1,2,3):
                tag=im[208:224,206:228].astype(int)
                if ((tag[:,:,2]>150)&(tag[:,:,1]<60)&(tag[:,:,0]<65)).sum()>80:
                    name,confidence=self.reader.read(im[200:224,107:179])
                    result['own_category_banner']=name=='品类揭示' and confidence>.83
                    result['own_nicole_banner']=name=='轮廓透视' and confidence>.83
        if official or not panel or not header or stage=='竞拍界面':
            table=None if official and panel else self.evidence.table(im)
            if table is not None:
                result.update(stage='表格',stats=table,marks=None)
                return result
            bottom='' if official else self.reader.read(im[684:726,815:966])[0]
            g=cv2.cvtColor(im,cv2.COLOR_BGR2GRAY)
            ranks=not self.own_only and all(cv2.matchTemplate(g[y-8:y+49,768:862],self.evidence.extra[tag],cv2.TM_CCOEFF_NORMED).max()>.77 for tag,y in [('rank1',213),('rank2',288)])
            if official or ranks or '最低出价' in bottom or '确认出价' in bottom:
                result['stage']='最终拍卖'
                result['turn']=0
                if self.own_only:
                    return self.read_final_bid(im,result)
                result['wallet']=number(self.reader,im[64:90,1040:1136])
                result['spent']=after_coin(self.reader,im,929,148,1130,178)
                result['final'],faces=self.evidence.final(im,read_names=self.manual_roles is None)
                result['roles']=[face or prior for face,prior in zip(faces,result['roles'])]
                if not header:result['reference']=self.reference(im)
                return result
            if not header and counter is None:return None
            if not panel:
                result['stage']='查看盘面'
                return result
        result['wallet']=number(self.reader,im[64:90,1040:1136])
        result['fee']=after_coin(self.reader,im,354,698,536,735)
        if not result['offers'] and (stage=='线索拍卖' or (stage=='线索购买' and not self.valuation_only)):
            result['offers']=self.evidence.offers(im,stage,own_only=True,counter=counter) if self.own_only else self.evidence.offers(im,stage)
        b,g,r=cv2.split(im[152:177,940:1070].astype(float))
        coin=np.flatnonzero(((b>r+32)&(b>145)&(g>75)).sum(0)>2)
        if len(coin):
            st,sc=self.reader.read(im[151:177,940+coin[-1]+2:1130])
            if re.fullmatch(r'\d{1,3}(?:[.,，]\d{3})*',st) and sc>.82:
                result['spent']=int(re.sub(r'\D','',st))
        if result['spent'] is None:result['spent']=after_coin(self.reader,im,942,150,1118,177)
        if stage not in ('线索购买','公共线索','线索拍卖'):return result
        if not fast:self.read_cards(im,stage,result,on_clue)
        return result

    def read_records(self,im,result,*,read_tiles=True):
        # The active yellow tab registers the drawer even when the board is covered.
        b,g,r=cv2.split(im[48:120,640:1030])
        tabs=cv2.connectedComponentsWithStats(np.uint8((r>95)&(g>145)&(b<75)))[2][1:]
        for x,y,w,h,_ in tabs:
            if not (128<=w<=220 and 3.4<=w/h<=4.8):continue
            # Hover expands the active tab equally on all four sides. The
            # card rows and the distance between tab labels stay fixed.
            scale=(w-h)/(176-43)
            x=round(x+640+(w-176*scale)/2)
            y=round(y+48+(h-43*scale)/2)
            px=lambda dx:x+round(dx*scale)
            py=lambda dy:y+round(dy*scale)
            if px(523)>im.shape[1]:continue
            label=im[py(9):py(33),px(54):px(122)]
            tab,conf=self.reader.read(label)
            if tab!='记录' or conf<.85:
                ink=label.max(axis=2)<.55*np.percentile(label.max(axis=2),85)
                tab,conf=self.reader.read(cv2.cvtColor(np.uint8(ink)*255,cv2.COLOR_GRAY2BGR))
            if tab!='记录' or conf<.85:continue
            break
        else:return False
        roles=result['roles']=self.seat_names(im)
        top=py(86);panel=im[top:py(642),px(63):px(521)]
        # Separate card backgrounds from the dark gaps. Whole cards can wrap to
        # several lines or scroll, so their vertical positions are not fixed.
        # The right part of the drawer may be under the calculator. The left
        # strip is shared by every card, including wrapped skill receipts.
        ys=np.flatnonzero(np.median(panel[:,:round(125*scale):4].max(2),axis=1)>15)
        # Dark one-pixel scanlines cross the textured cards; the gaps between
        # actual cards are wider. Keep wrapped results in the same OCR crop.
        # Rows are newest first. A personal clue above an auction receipt
        # places that auction in a completed round.
        newer_personal=False
        for group in np.split(ys,np.where(np.diff(ys)>max(2,round(3*scale)))[0]+1):
            if not 32*scale<=len(group)<=120*scale:continue
            if group[0]==0 or group[-1]==len(panel)-1:continue
            roi=panel[group[0]:group[-1]+1]
            text,confidence=self.reader.read(roi)
            prefix=RECORD_PREFIX.match(text)
            if prefix:
                if confidence<.85:continue
                owner='公共' if prefix[1]=='公共' else '1P'
                content=text[prefix.end():]
            else:
                cy=top+(int(group[0])+int(group[-1]))//2
                half=round(8*scale)
                icon=im[cy-half:cy+half,px(45)-half:px(45)+half]
                if not self.own_record_portrait(im,icon):continue
                owner='1P';content=text
                # These two skills have a fixed effect and a randomly named
                # category. Read that variable where it remains visible.
                if roles[0] in ('叶瞬光','妮可') and (confidence<.89 or not reveal_message(content)):
                    effect='品质和轮廓' if roles[0]=='叶瞬光' else '品质与品类信息'
                    heads=[]
                    for width in (135,145):
                        head,quality=self.reader.read(cv2.resize(roi[:,:round(width*scale)],None,fx=1.5,fy=1.5,interpolation=cv2.INTER_CUBIC))
                        heads.append(next((c for c in CATS if quality>=.85 and head.startswith('已揭示'+c+'品')),None))
                    if heads[0] and heads[0]==heads[1]:
                        content=f'已揭示{heads[0]}品类下全部藏品的{effect}。'
                        result.setdefault('confirmed_reveals',[]).append(content)
                        confidence=1.
                if confidence<.85:continue
            if names_red_grade(content):result['red_clue_visible']=True
            fact=parse_stat(content)
            if fact is None:
                if re.fullmatch(r'(?:已揭示|已显示|显示|随机显示).{1,80}(?:轮廓|品质|品类|信息)[。.！]?',content):
                    result.setdefault('skill_text',[]).append(content)
                    result.setdefault('clue_sources',{})[content]=prefix[1] if prefix else '角色'
                    if newer_personal and prefix and prefix[1]=='竞拍' and '最高品质' in content:
                        result.setdefault('prior_reveals',[]).append(content)
                    if prefix and prefix[1]=='个人':newer_personal=True
                    reveal=reveal_message(content) or grade_reveal(content)
                    if reveal:
                        enlarged=cv2.resize(roi,None,fx=1.5,fy=1.5,interpolation=cv2.INTER_CUBIC)
                        check,score=self.reader.read(enlarged)
                        checked_prefix=RECORD_PREFIX.match(check)
                        if (score>=.89 and (checked_prefix[1] if checked_prefix else None)==(prefix[1] if prefix else None)
                                and (reveal_message(RECORD_PREFIX.sub('',check)) or grade_reveal(RECORD_PREFIX.sub('',check)))==reveal):
                            result.setdefault('confirmed_reveals',[]).append(content)
                            if newer_personal and prefix and prefix[1] in ('公共','竞拍'):
                                result.setdefault('prior_reveals',[]).append(content)
                continue
            enlarged=cv2.resize(roi,None,fx=1.5,fy=1.5,interpolation=cv2.INTER_CUBIC)
            check,confidence=self.reader.read(enlarged)
            check=RECORD_PREFIX.sub('',check)
            if confidence<.89 or parse_stat(check)!=fact:continue
            fact.update(owner=owner,source='线索记录' if prefix else '技能记录')
            if prefix:
                fact['record_source']=prefix[1]
                if prefix[1]=='个人':newer_personal=True
            if not prefix and roles[0]:fact['actor']=roles[0]
            result['stats'].append(fact)
            result.setdefault('verified_stats',[]).append(fact)
        if self.own_only and read_tiles:
            rows=grid_rows(im)
            if rows:
                # The drawer covers the last columns. Only read individual
                # rectangles fully to its left, never treat this as a full board.
                visible=[m for m in self.read_board(im,rows) if
                         X0+(m['x']-1+(m['w'] or 1))*DX<=px(-16)]
                self.gold_art.read(im,visible,X0,Y0,DX,DY)
                visible=[m for m in visible if exposed_tile(im,m)]
                result['record_marks']=[m for m in visible if m['cat']]
                result['record_outlines']=[m for m in visible if m.get('w') and m.get('h')]
                result['record_blank_outlines']=[(m['x'],m['y'],m['w'],m['h']) for m in visible if
                    m['w'] and not (m['cat'] or m['id'] or m.get('illustrated')) and blank_category_center(im,m)]
        return True

    @staticmethod
    def own_record_portrait(im,icon):
        # The circular portrait rim and the seat badges have different artwork
        # on the two surfaces. Match the coloured interior against all seats.
        patch=cv2.resize(icon,(16,16),interpolation=cv2.INTER_AREA)[2:14,2:14]
        if patch.std()<18:return False
        scores=[]
        for top in (139,252,366,480):
            face=im[top:top+87,55:147]
            scores.append(max(float(cv2.matchTemplate(cv2.resize(face,None,fx=scale,fy=scale,interpolation=cv2.INTER_AREA),
                                                      patch,cv2.TM_CCOEFF_NORMED).max())
                              for scale in (.28,.30,.32,.34,.36,.38)))
        if scores[0]<=.90:return False
        # Two seats can use the same agent. Verify the face itself before
        # exempting that seat from the margin against different portraits.
        own=im[155:199,72:128]
        for top,other in zip((252,366,480),scores[1:]):
            if scores[0]-other>.06:continue
            face=im[top+4:top+72,64:140]
            if cv2.matchTemplate(face,own,cv2.TM_CCOEFF_NORMED).max()<.92:return False
        return True

    def read_cards(self,im,stage,result,on_clue):
        for i,top in enumerate((201,) if stage=='公共线索' else (201,346,493)):
            if stage=='线索购买':
                if self.own_only and result['offers'] and not result['offers'][i].get('obtained'):continue
                badge=im[top+58:top+138,1130:1203]
                if ((badge[:,:,1]>138)&(badge[:,:,0]<110)&(badge[:,:,2]<115)).sum()<100:continue
            if stage=='线索拍卖':
                offer=result['offers'][i]
                if not (offer['won'] and offer['who']==1):continue
            result['clue_visible']=True
            if on_clue:on_clue('正在读取线索',i,im[top+6:top+62,903:1202])
            roi=im[top+6:top+62,903:1202]
            txt,conf=self.reader.read(roi)
            if conf>.78 and names_red_grade(txt):result['red_clue_visible']=True
            if not txt or conf<=.78 or '?' in txt or '？' in txt:continue
            reveal=reveal_message(txt) or grade_reveal(txt)
            if self.own_only and reveal:
                enlarged=cv2.resize(roi,None,fx=1.5,fy=1.5,interpolation=cv2.INTER_CUBIC)
                checked,quality=self.reader.read(enlarged)
                if quality>.88 and (reveal_message(checked) or grade_reveal(checked))==reveal:
                    result.setdefault('confirmed_reveals',[]).append(txt)
            fact=parse_stat(txt)
            if fact:
                fact['owner']='公共' if stage=='公共线索' else '1P'
                result['stats'].append(fact)
                if conf>.94:self.verify_fact(roi,fact,result)
            elif self.evidence.clue(txt) and conf>.88 and not re.search('价值为|格数为|数量为|件数为',txt):
                result.setdefault('confirmed_text',[]).append(txt)
            if fact is None and re.fullmatch(r'(已揭示|已显示).{1,64}(品质|品类|轮廓|完整信息|品类信息)[。.]?',txt):
                result.setdefault('skill_text',[]).append(txt)
            result['text'].append(txt)
            if on_clue and (fact in result.get('verified_stats',[]) or txt in result.get('confirmed_text',[])):
                on_clue('已识别　'+txt,i,roi)
    def verify_fact(self,roi,fact,result):
        enlarged=cv2.resize(roi,None,fx=1.5,fy=1.5,interpolation=cv2.INTER_CUBIC)
        txt,conf=self.reader.read(enlarged);again=parse_stat(txt)
        if again and conf>.92 and all(again[k]==fact[k] for k in ('scope','kind','value')):
            result.setdefault('verified_stats',[]).append(fact)

    def reference(self,im):
        txt,sc=self.reader.read(im[153:182,313:594])
        ref=re.search(r'([\d,]+)[~～一\-—至]([\d,]+)',txt)
        if ref and sc>.80:
            if any(',' in v and not re.fullmatch(r'\d{1,3}(?:,\d{3})+',v) for v in ref.groups()):return None
            lo,hi=[int(v.replace(',','')) for v in ref.groups()]
            if 0<lo<=hi:return [lo,hi]

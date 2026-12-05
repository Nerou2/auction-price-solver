"""Match visible S/Z artwork against transparent catalog sprites at its grid location."""
from collections import OrderedDict
from functools import lru_cache
from hashlib import blake2s
import json
import cv2
import numpy as np


class GoldArt:
    def __init__(self,root):
        items=json.loads((root/'auction-data-3.4.json').read_bytes())['items']
        with np.load(root/'gold-icons.npz') as refs:
            self.refs={int(cid):refs[cid] for cid in refs.files}
        self.groups={}
        self.atlas={a['id']:a for a in items}
        for a in items:
            self.groups.setdefault((a['q'],a['w'],a['h']),[]).append(a['id'])
        self.cache=OrderedDict()
        self.sift=cv2.SIFT_create(contrastThreshold=.025)

    @lru_cache(maxsize=192)
    def sprite_points(self,cid):
        ref=self.refs[cid]
        return self.sift.detectAndCompute(cv2.cvtColor(ref[:,:,:3],cv2.COLOR_BGR2GRAY),np.uint8(ref[:,:,3]>195)*255)

    def animated_match(self,card,pool):
        points,des=self.sift.detectAndCompute(cv2.cvtColor(card,cv2.COLOR_BGR2GRAY),None)
        if des is None or len(des)<5:return 0
        matches=[]
        for cid in pool:
            rp,rd=self.sprite_points(cid)
            if rd is None or len(rd)<5:continue
            pairs=[m for m,n in cv2.BFMatcher().knnMatch(rd,des,k=2) if m.distance<.8*n.distance]
            if len({m.trainIdx for m in pairs})<5:continue
            src=np.float32([rp[m.queryIdx].pt for m in pairs])
            dst=np.float32([points[m.trainIdx].pt for m in pairs])
            affine,inliers=cv2.estimateAffine2D(src,dst,ransacReprojThreshold=3)
            if affine is None:continue
            keep=inliers.ravel().astype(bool)
            ref=self.refs[cid];rh,rw=ref.shape[:2];h,w=card.shape[:2]
            if keep.sum()<5 or cv2.contourArea(cv2.convexHull(src[keep]))<.07*rw*rh:continue
            axes=np.linalg.svd(affine[:,:2],compute_uv=False)
            center=affine@np.array([rw/2,rh/2,1])
            if np.linalg.det(affine[:,:2])<=0 or axes[0]>1.65*axes[1] or max(abs(center/[w,h]-.5))>.16:continue
            warped=cv2.warpAffine(ref,affine,(w,h))
            mask=warped[:,:,3]>200
            if mask.sum()<.12*w*h:continue
            a=card[mask].astype(float);b=warped[:,:,:3][mask].astype(float)
            if np.max(np.abs(a.mean(0)-b.mean(0)))>45:continue
            a-=a.mean(0);b-=b.mean(0)
            corr=(a*b).sum()/max(1,np.linalg.norm(a)*np.linalg.norm(b))
            if corr>.49:matches.append(cid)
        return matches[0] if len(matches)==1 else 0

    @lru_cache(maxsize=6500)
    def variants(self,cid,width,height):
        ref=self.refs[cid]
        h,w=ref.shape[:2]
        fit=min(width/w,height/h)
        result=[]
        for ratio in (.58,.65,.72,.78,.82,.85,.88,.91,.94,.98):
            size=(max(1,round(w*fit*ratio)),max(1,round(h*fit*ratio)))
            icon=cv2.resize(ref,size,interpolation=cv2.INTER_AREA)
            mask=np.uint8(icon[:,:,3]>195)
            if mask.sum()>=30:
                result.append((np.ascontiguousarray(icon[:,:,:3]),mask,int(mask.sum())))
        return result

    def identify(self,card,grade,w,h):
        return self.identify_art(card,grade,w,h)[0]

    def identify_art(self,card,grade,w,h):
        key=(grade,w,h,blake2s(card.tobytes(),digest_size=12).digest())
        if key in self.cache:
            self.cache.move_to_end(key)
            return self.cache[key]
        pool=self.groups.get((grade,w,h),[])
        answer=0
        category=''
        original=card
        height,width=card.shape[:2]
        if max(height,width)>78:
            factor=78/max(height,width)
            card=cv2.resize(card,(max(1,round(width*factor)),max(1,round(height*factor))),interpolation=cv2.INTER_AREA)
            height,width=card.shape[:2]
        core=card[3:-3,3:-3]
        # Silhouettes and category symbols have almost no internal colour detail.
        if pool and min(core.shape[:2])>=9 and np.count_nonzero(cv2.Canny(core,55,105))>35:
            ranked=[]
            for cid in pool:
                if cid not in self.refs:continue
                best=(float('inf'),0.)
                for icon,mask,n in self.variants(cid,width,height):
                    score=cv2.matchTemplate(card,icon,cv2.TM_SQDIFF,mask=mask)
                    ih,iw=icon.shape[:2]
                    # Centered artwork, with a few pixels' registration tolerance.
                    midx,midy=(width-iw)//2,(height-ih)//2
                    dx,dy=max(2,width//12),max(2,height//12)
                    x0,y0=max(0,midx-dx),max(0,midy-dy)
                    part=score[y0:midy+dy+1,x0:midx+dx+1]
                    mse,_,(x,y),_=cv2.minMaxLoc(part)
                    mse=max(0,mse)/(3*n)
                    if mse>=best[0]:continue
                    pixels=card[y0+y:y0+y+ih,x0+x:x0+x+iw][mask!=0].astype(float)
                    ref=icon[mask!=0].astype(float)
                    pixels-=pixels.mean(0);ref-=ref.mean(0)
                    corr=(pixels*ref).sum()/max(1,np.linalg.norm(pixels)*np.linalg.norm(ref))
                    best=mse,float(corr)
                ranked.append((*best,cid))
            ranked.sort()
            if ranked:
                err,corr,cid=ranked[0]
                runner=ranked[1][0] if len(ranked)>1 else float('inf')
                # Missing comparable artwork leaves the identity unresolved.
                complete=all(i in self.refs for i in pool)
                if complete and err<1450 and corr>.86 and err<.79*runner and runner-err>135:
                    answer=cid
                elif complete and min(original.shape[:2])>=65:
                    answer=self.animated_match(original,pool)
                if complete and not answer and err<1450 and corr>.80:
                    cat=self.atlas[cid]['cat']
                    competitor=min((e for e,_,i in ranked if self.atlas[i]['cat']!=cat),default=float('inf'))
                    if competitor>2*err and competitor-err>600:category=cat
        self.cache[key]=(answer,category)
        if len(self.cache)>512:self.cache.popitem(last=False)
        return answer,category

    @staticmethod
    def silhouette(mask):
        contours,_=cv2.findContours(mask,cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_SIMPLE)
        if not contours:return None
        contour=max(contours,key=cv2.contourArea)
        if cv2.contourArea(contour)<.16*mask.size:return None
        x,y,w,h=cv2.boundingRect(contour)
        filled=np.zeros_like(mask)
        cv2.drawContours(filled,[contour],0,255,-1)
        size=max(w,h)
        square=np.zeros((size,size),np.uint8)
        left,top=(size-w)//2,(size-h)//2
        square[top:top+h,left:left+w]=filled[y:y+h,x:x+w]
        return cv2.resize(square,(48,48),interpolation=cv2.INTER_AREA)>127

    @lru_cache(maxsize=192)
    def sprite_silhouette(self,cid):
        return self.silhouette(np.uint8(self.refs[cid][:,:,3]>127))

    @lru_cache(maxsize=192)
    def red_icon_category(self,height,width,pixels):
        # The one-cell red gem variants share a silhouette and a category.
        # A colour flash can hide their identity while preserving that outline.
        pool=self.groups.get(('Z',1,1),())
        if not pool or any(cid not in self.refs for cid in pool):return ''
        card=np.frombuffer(pixels,np.uint8).reshape(height,width,3)
        core=card[3:-3,3:-3].astype(float)
        if min(core.shape[:2])<18:return ''
        border=np.concatenate((core[0],core[-1],core[:,0],core[:,-1]))
        background=np.median(border,axis=0)
        if background[2]<max(background[:2])+65:return ''
        distance=np.linalg.norm(core-background,axis=2)
        strength=np.percentile(distance,90)
        if strength<70:return ''
        # Flat category glyphs lack the internal shading of an illustration.
        ink=core[distance>.55*strength]
        if np.max(np.percentile(ink,80,axis=0)-np.percentile(ink,20,axis=0))<25:return ''
        agreed=''
        cool=np.max(core[:,:,:2]-background[:2],axis=2)
        for foreground in (distance>strength*.5,cool>max(20,np.percentile(cool,90)*.3)):
            mask=self.silhouette(foreground.astype(np.uint8))
            if mask is None:return ''
            scores={}
            for cid in pool:
                ref=self.sprite_silhouette(cid)
                if ref is None:return ''
                cat=self.atlas[cid]['cat']
                score=(mask&ref).sum()/max(1,(mask|ref).sum())
                scores[cat]=max(scores.get(cat,0),score)
            ranked=sorted(scores,key=scores.get,reverse=True)
            cat=ranked[0]
            if scores[cat]<.85 or any(scores[cat]-scores[c]<.1 for c in ranked[1:]):return ''
            if agreed and agreed!=cat:return ''
            agreed=cat
        return agreed

    def read(self,im,marks,x0,y0,dx,dy):
        for m in marks:
            if not m['w'] or not m['h'] or not m.get('q'):continue
            if m['q'] not in ('S','Z') and not m.get('illustrated'):continue
            x,y=m['x']-1,m['y']-1
            card=im[round(y0+y*dy)+1:round(y0+(y+m['h'])*dy)-1,
                    round(x0+x*dx)+1:round(x0+(x+m['w'])*dx)-1]
            cid,cat=self.identify_art(card,m['q'],m['w'],m['h'])
            if cid:
                m.update(id=cid,cat=self.atlas[cid]['cat'])
            elif cat and m.get('illustrated') and not m.get('cat'):
                m.update(cat=cat,catalog_art_category=True)
            elif not m.get('cat') and m['q']=='Z' and m['w']==m['h']==1:
                m['cat']=self.red_icon_category(*card.shape[:2],card.tobytes())


def revealed_gold(marks,atlas):
    rows=[]
    for m in sorted(marks,key=lambda tile:(not bool(tile.get('id')),tile.get('q')!='Z',tile['y'],tile['x'])):
        if m['q'] not in ('S','Z'):continue
        a=atlas.get(m.get('id'))
        where=f"{m['y']}行{m['x']}列"
        label='金' if m['q']=='S' else '红'
        if a:
            text=f"{a['name']} · {a['price']:,}币"
        else:
            shape=f"{m['w']}×{m['h']} · " if m['w'] and m['h'] else '占格未知 · '
            text=shape+(m.get('cat')+' · ' if m.get('cat') else '')+'物名待确认'
        rows.append(f'{label} · {where}　{text}')
    return '\n'.join(rows)

"""Connect mixed candidates to a common classifier and causal track evidence."""
from collections import deque
import numpy as np
from scipy.optimize import linear_sum_assignment
from species_common import proposals, iou
from rta_adapter import motion, center

def overlap(a,b):
    x,y,w,h=a; X,Y,W,H=b
    inter=max(0,min(x+w,X+W)-max(x,X))*max(0,min(y+h,Y+H)-max(y,Y))
    return inter/max(1e-6,min(w*h,W*H))

def deduplicate(ds):
    # Same image, two proposals are not two independent observations.
    # Keep accepted boxes ahead of tentative ones; rank by classifier evidence.
    def rank(q):
        return (q.get('species') is not None,
                q.get('similarity',-2)-q.get('unknown_score',2))
    out=[]
    for q in sorted(ds,key=rank,reverse=True):
        if any(iou(np.asarray([q['box']]),p['box'])[0]>.35 or
               (overlap(q['box'],p['box'])>.85 and
                np.linalg.norm(center(q['box'])-center(p['box']))<.35*max(*q['box'][2:],*p['box'][2:]))
               for p in out):continue
        out.append(q)
    return out

class Tracks:
    def __init__(self):
        self.next=1;self.reset()
    def reset(self):
        self.last=None;self.mask=None;self.tracks=[]
    def update(self,im,mask,ds,clf,allowed,policy):
        targets,flow=motion(self.last,im,self.tracks,self.mask) if self.last is not None else ([],0)
        cost=np.full((len(self.tracks),len(ds)),1e6)
        for i,(old,p) in enumerate(zip(self.tracks,targets)):
            for j,d in enumerate(ds):
                a=np.asarray(old['box'][2:]);b=np.asarray(d['box'][2:])
                ratio=float(np.abs(np.log(np.maximum(b,1)/np.maximum(a,1))).max())
                dist=float(np.linalg.norm(center(d['box'])-p));gate=max(8,min(25,5+.40*max(*a,*b)))
                if dist<=gate and ratio<.9:cost[i,j]=dist/gate+.25*ratio
        matches={};ambiguous=set()
        if cost.size:
            ii,jj=linear_sum_assignment(cost)
            for i,j in zip(ii,jj):
                if cost[i,j]>=1e5:continue
                rivals=np.r_[np.delete(cost[i],j),np.delete(cost[:,j],i)]
                if len(rivals) and rivals.min()-cost[i,j]<.15:
                    ambiguous.add(int(j));continue
                matches[int(j)]=self.tracks[i]
        new=[]; observations=[]; tentative=[]
        for j,q in enumerate(ds):
            old=matches.get(j); ident=old['id'] if old else self.next
            if old is None:self.next+=1
            hist=deque(old['history'] if old else (),maxlen=3)
            # Only one actual frame per track may enter this history.
            hist.append((q['candidate_scores'],q['background_similarity']))
            keys=set.intersection(*(set(s) for s,bg in hist))
            agg={k:float(np.mean([s[k] for s,bg in hist])) for k in sorted(keys)}
            bg=float(np.mean([bg for s,bg in hist]))
            decision=dict(candidate_scores=agg,background_similarity=bg)
            clf.decide(decision,allowed,**policy)
            sid=decision['species']
            # Contradictory current known evidence or ambiguous association
            # prevents a new commitment; never silently relabel a committed ID.
            current=q['species']; committed=old.get('committed') if old else None
            if (current is not None and sid!=current) or j in ambiguous:sid=None
            if committed is not None and sid!=committed:sid=None
            # Require distinct frames for a new AT observation. Unknown tracks
            # still participate, but are not treated as confirmed enemies.
            if len(hist)<2:sid=None
            first=sid is not None and committed is None
            if first:committed=sid
            x,y,w,h=q['box']; m=mask[max(0,int(y)):min(192,int(np.ceil(y+h))),max(0,int(x)):min(256,int(np.ceil(x+w)))]
            result=dict(q,score=float(decision.get('similarity',-2)),species=sid,
                        status='known' if sid is not None else ('missing-teachers' if q['missing_species'] else 'unknown'),
                        temporal_id=ident,id=ident,support=len(hist),
                        aggregate_species=sid,aggregate_margin=decision.get('margin'),
                        aggregate_scores=agg,aggregate_background=bg,
                        arrow_overlap=float(m.mean()) if m.size else 0.,
                        flow_features=flow,association_ambiguous=j in ambiguous,
                        new_observation=first)
            new.append(dict(id=ident,box=q['box'],history=hist,committed=committed))
            (observations if sid is not None else tentative).append(result)
        self.tracks=new;self.last=im.copy();self.mask=mask.copy()
        return observations,tentative

def infer_mixed(a,det,rom,clf,router,arrow,policy,debug_unknown=False):
    tracker=Tracks();rows=[];start=0;last_map=None
    for i,im in enumerate(a):
        upper,lower=im[:,:256],im[:,256:]
        route=router.update(upper,lower);mask,ainfo=arrow(lower)
        key=route['name'] if route['ready'] else None
        if key!=last_map or route.get('reset',False):
            tracker.reset();start=i
        last_map=key
        row=dict(i=i,route=route,arrow=ainfo,detections=[],new_observations=[],
                 status='settlement' if route.get('settlement') else ('warmup' if key else route.get('state','map-unresolved')))
        if key is not None and i-start>=2:
            allowed=route['species_ids']
            ds=proposals(det,rom,a,i)
            clf.scores(lower,ds)
            for q in ds:clf.decide(q,allowed,**policy)
            # Loose track-candidate policy, not a new AT observation.
            ds=[q for q in ds if q['species'] is not None or q.get('old_valid') or
                (q.get('similarity',-2)>=.15 and q.get('background_gap',-2)>=-.12)]
            known,unknown=tracker.update(lower,mask,deduplicate(ds),clf,allowed,policy)
            missing=sorted(set(allowed)-set(clf.ids))
            row.update(status='missing-teachers' if missing else 'inferred',
                       missing_species=missing,unknown_count=len(unknown),
                       detections=known,new_observations=[q for q in known if q['new_observation']])
            if debug_unknown:row['roi_unknown']=unknown
        rows.append(row)
    return rows
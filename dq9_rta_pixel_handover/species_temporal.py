"""External candidate recognition with actual previous crops.

A proposal is not a species vote. Deduplication is approximate and track
IDs are observation hypotheses, not game actor IDs. No gap hallucination.
"""
from collections import deque
import numpy as np
from scipy.optimize import linear_sum_assignment
from species_common import crop,proposals,iou
from species_pipeline import overlap
from rta_adapter import motion,center

def select(ds):
    # Use only foreground/geometry for grouping; no ROM species_hint.
    # A valid old proposal can help select a less fragmented rectangle.
    def quality(q):
        return q['foreground']+.12*bool(q['old_valid'])
    selected=[]
    for q in sorted(ds,key=quality,reverse=True):
        if not (q['foreground']>=.40 or q['old_valid']):continue
        if any(iou(np.asarray([q['box']]),p['box'])[0]>.30 or
               (overlap(q['box'],p['box'])>.8 and np.linalg.norm(center(q['box'])-center(p['box']))<.4*max(*q['box'][2:],*p['box'][2:]))
               for p in selected):continue
        selected.append(q)
    return selected

class Temporal:
    def __init__(self):self.next=1;self.reset()
    def reset(self):self.last=None;self.mask=None;self.tracks=[]
    def update(self,im,mask,ds,clf,allowed,policy):
        targets,flow=motion(self.last,im,self.tracks,self.mask) if self.last is not None else ([],0)
        cost=np.full((len(self.tracks),len(ds)),1e6)
        for i,(old,p) in enumerate(zip(self.tracks,targets)):
            for j,q in enumerate(ds):
                a=np.asarray(old['box'][2:]);b=np.asarray(q['box'][2:])
                ratio=float(np.abs(np.log(np.maximum(b,1)/np.maximum(a,1))).max())
                dist=float(np.linalg.norm(center(q['box'])-p));gate=max(8,min(28,6+.4*max(*a,*b)))
                if dist>gate or ratio>.9:continue
                # Whole appearance distribution helps distinguish two plausible
                # locations. Unknown IDs remain eligible for association.
                keys=old['scores'].keys()&q['candidate_scores'].keys()
                delta=np.mean([abs(old['scores'][k]-q['candidate_scores'][k]) for k in keys]) if keys else .25
                cost[i,j]=dist/gate+.35*ratio+2*delta
        pairs={};ambiguous=set()
        if cost.size:
            ii,jj=linear_sum_assignment(cost)
            for i,j in zip(ii,jj):
                if cost[i,j]>=1e5:continue
                rivals=np.r_[np.delete(cost[i],j),np.delete(cost[:,j],i)]
                if len(rivals) and rivals.min()-cost[i,j]<.12:ambiguous.add(int(j));continue
                pairs[int(j)]=self.tracks[i]
        queries=[];meta=[]
        for j,q in enumerate(ds):
            old=pairs.get(j); ident=old['id'] if old else self.next
            if old is None:self.next+=1
            crops=deque(old['crops'] if old else (),maxlen=3)
            crops.append(crop(im,q['box'])[6:9])
            # Padding is only for network input shape; support remains actual.
            arr=list(crops);inp=np.concatenate([arr[0]]*(3-len(arr))+arr)
            queries.append(dict(box=q['box'],_crop=inp))
            meta.append((q,old,ident,crops,j in ambiguous))
        clf.scores(im,queries)
        known=[];unknown=[];provisional=[];new=[]
        for query,(q,old,ident,crops,ambiguous) in zip(queries,meta):
            clf.decide(query,allowed,**policy)
            sid=query['species'];frame_sid=q['species']
            # Both scores are from overlapping images; no vote counting.
            # Single-frame evidence is exported for audit only.
            if frame_sid is not None:
                provisional.append(dict(box=q['box'],species=frame_sid,temporal_id=ident,
                                        similarity=q['similarity'],foreground=q['foreground']))
            committed=old.get('committed') if old else None
            if len(crops)<2 or ambiguous or (frame_sid is not None and frame_sid!=sid) or (committed is not None and sid!=committed):
                sid=None
            first=sid is not None and committed is None
            if first:committed=sid
            x,y,w,h=q['box'];m=mask[max(0,int(y)):min(192,int(np.ceil(y+h))),max(0,int(x)):min(256,int(np.ceil(x+w)))]
            result=dict(q,species=sid,status='known' if sid is not None else ('missing-teachers' if q['missing_species'] else 'unknown'),
                        single_frame_species=frame_sid,score=float(query.get('similarity',-2)),
                        temporal_id=ident,id=ident,support=len(crops),
                        aggregate_species=sid,aggregate_margin=query.get('margin'),
                        temporal_scores=query['candidate_scores'],temporal_foreground=query['foreground'],
                        arrow_overlap=float(m.mean()) if m.size else 0.,
                        flow_features=flow,association_ambiguous=ambiguous,new_observation=first)
            new.append(dict(id=ident,box=q['box'],scores=q['candidate_scores'],crops=crops,committed=committed))
            (known if sid is not None else unknown).append(result)
        self.tracks=new;self.last=im.copy();self.mask=mask.copy()
        return known,unknown,provisional

def infer_adapted(a,det,rom,clf,router,arrow,policy,debug_unknown=False):
    tracker=Temporal();rows=[];start=0;last_map=None
    for i,im in enumerate(a):
        upper,lower=im[:,:256],im[:,256:];route=router.update(upper,lower);mask,ainfo=arrow(lower)
        key=route['name'] if route['ready'] else None
        if key!=last_map or route.get('reset',False):tracker.reset();start=i
        last_map=key
        row=dict(i=i,route=route,arrow=ainfo,detections=[],new_observations=[],provisional_detections=[],
                 status='settlement' if route.get('settlement') else ('warmup' if key else route.get('state','map-unresolved')))
        if key is not None and i-start>=2:
            allowed=route['species_ids'];ds=proposals(det,rom,a,i)
            clf.scores(lower,ds)
            for q in ds:clf.decide(q,allowed,**policy)
            known,unknown,prov=tracker.update(lower,mask,select(ds),clf,allowed,policy)
            missing=sorted(set(allowed)-set(clf.ids))
            row.update(status='missing-teachers' if missing else 'inferred',missing_species=missing,
                       unknown_count=len(unknown),detections=known,new_observations=[q for q in known if q['new_observation']],
                       provisional_detections=prov)
            if debug_unknown:row['roi_unknown']=unknown
        rows.append(row)
    return rows
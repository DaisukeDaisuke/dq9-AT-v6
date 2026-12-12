"""Decode open-set graph outputs; unknown is not a monster observation."""
import numpy as np

OPEN_OUTPUTS = ['species_known','unknown_score','species_margin','background_similarity']

def decode_open(y, ids, threshold=.625):
    known, unknown = [], []
    allowed = set(map(int, ids))
    for i in np.flatnonzero(y['valid'] & (y['scores'] >= threshold)):
        x,z,X,Z=map(float,y['boxes'][i])
        if X<=x or Z<=z:continue
        box=[x,z,X-x,Z-z]
        sid=int(y['species_id'][i])
        if not bool(y['species_known'][i]) or sid not in allowed or sid <= 0:
            unknown.append({'box':box,'species':None,'status':'unknown'})
            continue
        known.append(dict(box=box,score=float(y['scores'][i]),species=sid,
                          similarity=float(y['best_score'][i]),margin=float(y['species_margin'][i]),
                          unknown_score=float(y['unknown_score'][i]),id=int(y['track_ids'][i]),
                          i=int(i),candidate_scores=y['candidate_scores'][i].tolist()))
    return known,unknown

def decode_unclassified_roi(y, threshold=.625):
    out=[]
    for i in np.flatnonzero(y['valid'] & (y['scores']>=threshold)):
        x,z,X,Z=map(float,y['boxes'][i])
        if X>x and Z>z:out.append({'box':[x,z,X-x,Z-z],'species':None,'status':'teacher-missing'})
    return out
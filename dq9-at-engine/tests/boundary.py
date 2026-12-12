"""An empty-looking screen or arbitrary recording start is not an entry."""
import pathlib,sys,copy
sys.path.insert(0,str(pathlib.Path(__file__).resolve().parents[1]))
from player.boundary import entry_boundary

entry={'map':'F01','source':'M01','raw':[1,2,3],'facing':0,'status':'unique_static_candidate_not_observed_source'}
fade={'map':None,'black':True};scene={'map':{'map_candidates':['F01']},'black':False}
result={'entry':entry,'observations':[fade,fade,scene]}
assert entry_boundary(result)['unknown_history_unresolved']
assert entry_boundary(result)['first_lit_frame']==3
for bad in [dict(result,entry=None),dict(result,observations=[scene]),dict(result,observations=[fade,fade,scene,{'map':{'map_candidates':['F02']},'black':False}])]:
    try:entry_boundary(bad)
    except ValueError:pass
    else:raise AssertionError('unanchored or changed map accepted')
print('PASS entry hypothesis, arbitrary window, multi-map guard')
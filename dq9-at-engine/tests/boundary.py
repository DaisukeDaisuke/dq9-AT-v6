"""An empty-looking screen or arbitrary recording start is not an entry."""
import pathlib,sys,copy
sys.path.insert(0,str(pathlib.Path(__file__).resolve().parents[1]))
from player.boundary import entry_boundary,latest_start_for_birth

entry={'map':'F01','source':'M01','raw':[1,2,3],'facing':0,'status':'unique_static_candidate_not_observed_source'}
fade={'map':None,'black':True};scene={'map':{'map_candidates':['F01']},'black':False}
result={'entry':entry,'observations':[fade,fade,scene]}
assert entry_boundary(result)['unknown_history_unresolved']
assert entry_boundary(result)['first_lit_frame']==3
for bad in [dict(result,entry=None),dict(result,observations=[scene]),dict(result,observations=[fade,fade,scene,{'map':{'map_candidates':['F02']},'black':False}])]:
    b=entry_boundary(bad)
    assert b['kind']=='unresolved_history' and b['virtual_origin'] is None
    assert b['entry_frame_domain'][0] is None and 'continuation' in b['lifetime_hypotheses']
assert latest_start_for_birth([(f,True,33) for f in range(2,301,2)],300,1000)==240
assert latest_start_for_birth([(300,True,33)],300,1000) is None
print('PASS entry hypothesis, unresolved earlier lifetime, timer upper bound')
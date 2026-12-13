"""Node-cell uncertainty and rare cadence hypotheses use only image/ROM data."""
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from player.node_domains import build, cells, direct_spawn_guards, node_at,path_boxes,translated_origin,marker_boxes
from player.image_clock import schedule

nodes=[{"id":9,"xyz":(-1,0,0),"adj":[1]},
       {"id":5,"xyz":(1,0,0),"adj":[0]}]
assert node_at(nodes,(-1,0,0))==0
assert node_at(nodes,(0,0,0))==0 # equal distances: ROM order, not ID
assert node_at(nodes,(4096,0,0))==1
box=((-1,4096),(0,0),(0,0))
assert {c["node"] for c in cells(nodes,box)}=={0,1}
layers=build(nodes,[box,box],0)
for j,c in enumerate(layers[1]):
    assert c["parents"]==[j] # no teleport merely because nodes tie
    assert c["supported"]
g=direct_spawn_guards(nodes,{"node":0,"box":((0,0),(0,0),(0,0))},1)
assert g["projection"]==[False] and g["direct_party_block"]==[True]
obs=[{"changed_pixels":4000 if f in (5,7,9,12,14,16) else 0,
      "map":True,"arrow":True} for f in range(1,21)]
timing,gaps=schedule(obs,20,2,0)
assert gaps==[(9,12)]
assert timing[8:14]==[(0,33),(0,0),(50,0),(0,50),(33,0),(0,33)]
boxes=[((0,4095),(819,819),(0,0)),((4096,8191),(819,819),(0,0)),((8192,12287),(819,819),(0,0))]
assert path_boxes(boxes,1541) is None
assert path_boxes(boxes,2049) is not None
assert translated_origin([((0,2),),((4,6),)],[(0,),(3,)])==((1,2),)
assert translated_origin([((0,2),),((6,8),)],[(0,),(3,)]) is None
fixture={"positions":[{}, {}, {}],"entry":{"raw":[0,0,0]},"chosen_track":{"1":[[0,0],[0,0]],"2":[[1,1],[0,0]]}}
assert marker_boxes(fixture,3,1,0,3)[-1][0]==(-2,4)
wider = marker_boxes(fixture,3,1,0,3,marker_margin=4)
assert wider[0] == ((0,0),(0,0),(0,0))
assert wider[1] == ((-3,3),(0,0),(-3,3))
assert wider[2][0] == (-6,6)
print("ROM node-cell DAG, Q12 guard boundaries, image cadence hypotheses: PASS")
"""Node-cell uncertainty and rare cadence hypotheses use only image/ROM data."""
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from player.node_domains import build, cells, direct_spawn_guards, node_at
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
print("ROM node-cell DAG, Q12 guard boundaries, image cadence hypotheses: PASS")
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from compact_y_dag import replay
# Context 1 and 2 are the same frame and Y but have opposite first-draw
# conditions. They must not share the wrong continuation.
g=dict(source_complete=True,seed_filtered=False,y_vertices=[(0,0),(1,1),(2,2),(2,3)],
       contexts=[[0,0],[1,0],[1,0],[2,0],[3,0]],
       classes=[[0,0,[[0,16383]]],[0,1,[[16384,32767]]],[1,0,[[0,32767]]]],
       edges=[[0,1,1,1,[[1,1,0,0,1,"draw"]]],
              [0,2,1,1,[[1,1,0,1,1,"draw"]]],
              [1,3,2,2,[[2,2,1,0,1,"fixed"]]],
              [2,4,2,3,[[2,2,1,0,1,"fixed"],[2,3,1,0,1,"fixed"]]]],
       terminals=[3,4])
res,frames=replay(g,194290,0,5000)
assert res["complete"] and res["terminal_covered"]==5001
assert sum(res["final_Y"].values())==5001 and set(res["final_Y"])=={2,3}
assert len(frames[1])==1 and frames[1][1].bit_count()==5001
assert frames[2][2]&frames[2][3]==0
print("position Y DAG: fixed consume, same-Y separate context, mask replay PASS")
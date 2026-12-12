import json
from pathlib import Path
import sqlite3
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from persistent_view import Graph,solve,save_revision

prefix=Path(sys.argv[1])
g=Graph(str(prefix)+'.tsv')
a='R_a 70 1 world_xz 0 8 0.1\n'
same='R_a 80 1 world_xz 0 8 0.1\n'
other='R_b 80 1 world_xz 0 8 0.1\n'
contradiction='R_a 80 2 world_xz 0 8 0.1\n'
results=[]
for i,text in enumerate(['',a,a+same,a+other,a+contradiction,a,'']):
    r=solve(g,text,194290,0,5000)
    v=[0,1,2,3,4,1,0][i]
    expected={tuple(map(int,l.split())) for l in Path(str(prefix)+f'.{v}.expected').read_text().splitlines()}
    assert {(z,y) for z,y,A in r['candidates']}==expected
    assert not r['certified'] and not r['incomplete']
    assert save_revision(str(prefix)+'.sqlite',g,text,r)==i+1
    results.append(r)
    print('revision',i+1,'candidates',len(expected),'active edges',len(r['active_edges']))
assert results[1]['active_edges']==results[5]['active_edges']
assert results[0]['active_edges']==results[-1]['active_edges']
assert not results[3]['candidates'] and not results[4]['candidates']
with sqlite3.connect(str(prefix)+'.sqlite') as db:
    rows=db.execute('SELECT evidence,result FROM revisions ORDER BY id').fetchall()
    assert len(rows)==7 and json.loads(rows[-1][1])['candidates']==json.loads(rows[0][1])['candidates']
soft=solve(g,a+'G_test 80 2 species w=0.8\n',194290,0,5000)
assert soft['candidates']==results[1]['candidates'] and soft['soft_groups']==1
soft=solve(g,a+'G_one 80 1 species w=0.8\nG_two 80 1 species w=0.9\n',194290,0,5000)
assert soft['candidates']==results[1]['candidates']
assert all(score==0.9 for z,score in soft['scores']) # only one actor
assert soft['reasons'] and soft['forward'] and soft['backward']
partial=solve(Graph(str(prefix)+'.partial.tsv'),a,194290,0,5000)
assert partial['incomplete'] and len(partial['unresolved_Z'])==5001
limit=solve(g,a,194290,0,5000,context_budget=1)
assert limit['incomplete'] and len(limit['unresolved_Z'])==5001
outside=solve(g,a+'R_a 81 1\n',194290,0,5000)
assert outside['incomplete'] and len(outside['unresolved_Z'])==5001
print('PASS saved graph, natural join, evidence withdrawal, partial and budget semantics')
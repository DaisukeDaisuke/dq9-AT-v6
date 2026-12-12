"""Test correlated histories without ROM; optional ROM fixture is separate."""
import sys
import tempfile
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from pose_region_view import evaluate
from pose_witness import explain
from compact_y_dag import compile_graph,replay

with tempfile.TemporaryDirectory() as tmp:
    p=Path(tmp)/"g"
    def write(s,t):
        Path(str(p)+s).write_text(t,encoding="utf-8")
    write(".meta.tsv","complete\tlast_frame\ttarget_frame\tseed_filtered\tpath_count\n1\t3\t3\t0\t2\n")
    write(".vertices.tsv","id\tframe\tY\tunsupported\n0\t0\t0\t0\n1\t1\t1\t0\n2\t1\t1\t0\n3\t2\t1\t0\n4\t3\t2\t0\n5\t3\t3\t0\n")
    write(".groups.tsv","group\tentries(species:weight)\n12\t57:1,\n")
    write(".nodes.tsv","vertex\tframe\tY\tunsupported\tactors\n"
          "1\t1\t1\t0\t1,53,53,0,0,-1,12,1,1;\n"
          "2\t1\t1\t0\t1,54,54,0,0,-1,12,1,1;\n"
          "3\t2\t1\t0\t1,53,53,0,0,-1,12,1,1;\n"
          "4\t3\t2\t0\t1,53,53,0,0,-1,12,1,1;\n"
          "5\t3\t3\t0\t2,54,54,0,0,-1,12,1,1;\n")
    write(".classes.tsv","shape\tclass\traw_intervals\n0\t0\t0-16383,\n0\t1\t16384-32767,\n1\t0\t0-32767,\n")
    # Two paths coalesce at frame 2. Their allowed exits must not swap.
    # Both paths read k=1; the path-0 exit repeats the same condition.
    write(".edges.tsv","parent\tchild\tend_frame\tend_Y\tsupport\trequests(y:shape:class:consumes:site)\tpaths\n"
          "0\t1\t1\t1\t-1\t1:0:0:1:node,\t1\n"
          "0\t2\t1\t1\t-1\t1:0:1:1:node,\t2\n"
          "1\t3\t2\t1\t-1\t\t1\n2\t3\t2\t1\t-1\t\t2\n"
          "3\t4\t3\t2\t-1\t1:0:0:0:read,2:1:0:1:fixed,\t1\n"
          "3\t5\t3\t3\t-1\t1:0:1:0:read,2:1:0:1:fixed,3:1:0:1:fixed,\t2\n")
    o={"frame":1,"nodes":[53],"track":"a"}
    assert evaluate(p,[])["final_Y"]==[2,3]
    compact=compile_graph(p)
    assert compact["path_count"]==2 and len(compact["observation_contexts"])==5
    cr,_=replay(compact,194290,0,5000)
    assert cr["terminal_covered"]==5001 and cr["joint_ZY"]==5001
    assert sum(cr["path_covered"])==5001
    assert evaluate(p,[o])["final_Y"]==[2]
    assert evaluate(p,[o,{"frame":3,"nodes":[54],"track":"a"}])["final_Y"]==[]
    assert evaluate(p,[o,{"frame":3,"nodes":[54],"optional":True}])["final_Y"]==[2]
    a=evaluate(p,[],194290,0,5000)
    assert a["distinct_Z"]==5001 and len(a["model_joint"])==5001
    weighted=evaluate(p,[{"frame":1,"optional":True,"alternatives":[{"nodes":[53],"weight":.9},{"nodes":[54],"weight":.2}]}],194290)
    assert weighted["distinct_Z"]==5001 and weighted["rank"][0][3]==.9
    w=explain(p,weighted,weighted["rank"][0][0])
    assert w["Y"]==2 and w["chain"][0]["matches"][0]["node"]==53
    assert evaluate(p,[o],194290)["distinct_Z"]+evaluate(p,[{"frame":1,"nodes":[54]}],194290)["distinct_Z"]==5001
    original=Path(str(p)+".edges.tsv").read_text(encoding="utf-8")
    write(".edges.tsv",original.replace("1:0:0:0:read","1:0:1:0:read"))
    assert evaluate(p,[])["final_Y"]==[3]
    write(".edges.tsv",original)
    assert evaluate(p,[])["final_Y"]==[2,3]
print("pose path correlation, repeated raw, track, optional observation, rollback PASS")
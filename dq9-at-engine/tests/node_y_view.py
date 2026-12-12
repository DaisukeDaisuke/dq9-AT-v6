"""Node observation constraints must preserve the state context across a merge."""
import sys
import tempfile
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from node_y_view import evaluate


with tempfile.TemporaryDirectory() as d:
    p = Path(d)/"graph"
    def write(suffix, text):
        Path(str(p)+suffix).write_text(text, encoding="utf-8")
    write(".meta.tsv", "complete\tlast_frame\ttarget_frame\tseed_filtered\n1\t2\t2\t0\n")
    write(".vertices.tsv", "id\tframe\tY\tunsupported\n0\t0\t0\t0\n1\t1\t1\t0\n2\t1\t1\t0\n3\t2\t2\t0\n4\t2\t3\t0\n")
    write(".edges.tsv", "parent\tchild\tend_frame\tend_Y\tsupport\trequests(y:shape:class:consumes:site)\n"
          "0\t1\t1\t1\t-1\t1:0:0:1:node,\n0\t2\t1\t1\t-1\t1:0:1:1:node,\n"
          "1\t3\t2\t2\t-1\t2:1:0:1:fixed,\n2\t4\t2\t3\t-1\t2:1:0:1:fixed,3:1:0:1:fixed,\n")
    write(".classes.tsv", "shape\tclass\traw_intervals\n0\t0\t0-16384,\n0\t1\t16385-32767,\n1\t0\t0-32767,\n")
    write(".groups.tsv", "group\tentries(species:weight)\n12\t1:1,57:1,\n")
    write(".nodes.tsv", "vertex\tframe\tY\tunsupported\tactors\n"
          "1\t1\t1\t0\t1,3,3,0,0,-1,12,1,3;\n"
          "2\t1\t1\t0\t1,54,54,10,0,-1,12,1,3;\n")
    obs = {"frame":1, "species":[57], "nodes":[54], "xz":[10,0], "radius":1}
    original = evaluate(p, [])
    filtered = evaluate(p, [obs])
    assert original["final_Y"] == [2,3]
    assert filtered["final_Y"] == [3]
    assert filtered["checkpoints"][1]["examples"] == [(54,)]
    assert evaluate(p, [obs,obs])["final_Y"] == []  # one actor cannot satisfy two simultaneous objects
    assert evaluate(p, []) == original  # retract observation, no destructive pruning
    seed, lo, hi = 194290, 0, 5000
    state = seed
    expected = set()
    for z in range(lo,hi+1):
        state = (state*0x41c64e6d+0x3039)&0xffffffff
        if (state>>16)&32767 >= 16385:
            expected.add((z,3,z+3))
    seeded = evaluate(p, [obs], seed, lo, hi)
    assert set(map(tuple,seeded["model_joint"])) == expected
    assert seeded["certified"] is False
    assert seeded["unresolved_initial_AT"] == [lo,hi]
print("seed-independent node view, same-Y distinct contexts, simultaneous assignment, slide: PASS")

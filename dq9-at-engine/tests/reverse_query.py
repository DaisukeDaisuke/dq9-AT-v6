"""Small, independent graph exercising raw reuse, paths and assignment."""
import json
import sys
import tempfile
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from reverse_pose import reverse
from pose_region_view import evaluate


def run():
    with tempfile.TemporaryDirectory() as folder:
        prefix = Path(folder)/"g"
        def write(part, data):
            Path(str(prefix)+"."+part+".tsv").write_text(data, encoding="utf-8")
        write("meta","complete\tlast_frame\ttarget_frame\tseed_filtered\tpath_count\n1\t3\t3\t0\t2\n")
        write("vertices","id\tframe\tY\tunsupported\n0\t0\t0\t0\n1\t1\t1\t0\n2\t2\t2\t0\n3\t3\t3\t1\n4\t3\t4\t1\n")
        write("poses","path\tframe\tX\n0\t1\t0\n1\t1\t8192\n0\t3\t0\n1\t3\t8192\n")
        write("classes","shape\tclass\traw_intervals\n0\t0\t0-32767,\n1\t0\t0-16384,\n1\t1\t16385-32767,\n")
        write("groups","group\tentries(species:weight)\n12\t1:1,56:1,\n")
        a="1,6,6,1,3,-1,12,1,3;"
        b="2,78,78,-1,3,-1,12,2,3;"
        c="3,7,7,-2,3,-1,12,3,3;"
        write("nodes",f"vertex\tframe\tY\tunsupported\tactors\n1\t1\t1\t0\t{a}\n2\t2\t2\t0\t{a}{b}\n3\t3\t3\t1\t{a}{b}{c}\n4\t3\t4\t1\t{a}{b}{c}\n")
        edges=("parent\tchild\tend_frame\tend_Y\tsupport\trequests(y:shape:class:consumes:site)\tpaths\n"
               "0\t1\t1\t1\t-1\t1:0:0:1:species,\t3\n"
               "1\t2\t2\t2\t-1\t2:0:0:1:species,\t3\n"
               "2\t3\t3\t3\t-1\t1:1:0:0:species_read,3:0:0:1:species,\t1\n"
               "2\t4\t3\t4\t-1\t1:1:1:0:species_read,3:0:0:1:species,4:0:0:1:fixed,\t1\n"
               "2\t4\t3\t4\t-1\t3:0:0:1:species,4:0:0:1:fixed,\t2\n")
        write("edges",edges)
        first=dict(frame=1,species=1,side=1)
        last=dict(frame=3,species=56,node=7)
        tracks=[[first],[last]]
        free=reverse(prefix,tracks,explain=True)
        assert free["final_Y"]==[3] and free["cases"][0]["path_mask"]==1
        assert free["cases"][0]["draws"]==((1,1,"species",6),(2,2,"species",78),(3,3,"species",7))
        assert reverse(prefix,[[first,last]])["cases"]==[]
        assert reverse(prefix,[[last],[last]])["cases"]==[]
        assert reverse(prefix,[[last],[dict(frame=3,species=1,node=6)]])["cases"]
        assert reverse(prefix,[[dict(first,side=-1)],[last]])["final_Y"]==[4]
        assert reverse(prefix,tracks,budget=1)["status"]=="UNRESOLVED_LIMIT"
        got=reverse(prefix,tracks,194290,37,499)
        state=194290
        r=[]
        for _ in range(503):
            r.append((state>>16)&32767)
            state=(state*0x41c64e6d+0x3039)&0xffffffff
        expected={z+3 for z in range(37,500) if r[z+1]<=16384 and r[z+3]>16384}
        assert set(got["current_AT"])==expected and got["histories"]==len(expected)
        assert not got["certified"]
        assert reverse(prefix,tracks,explain=True)==free
        # Ranking is optional for standalone environments without numpy.
        if "--rank" in sys.argv:
            from rank_pose import rank
            path=Path(folder)/"det.json"
            groups=[dict(species=1,score=.8,alternatives=[dict(species=56,score=.4)]),
                    dict(species=1,score=.6)]
            path.write_text(json.dumps([dict(frame=3,groups=groups)]),encoding="utf-8")
            from pose_pipeline import detector_observations
            obs=detector_observations([dict(frame=3,groups=groups)],3)
            expected_scores={}
            for z,y,at,score in evaluate(prefix,obs,194290,0,80)["rank"]:
                expected_scores[at]=max(expected_scores.get(at,0),round(score*1e6))
            assert rank(prefix,path,194290,80)["scores_by_A_millionths"]==expected_scores
    print("PASS reverse producer, screen side, injective assignments, nonzero Z offset and hidden birth")


if __name__=="__main__":
    run()

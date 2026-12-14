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
        from at_relation import compile_query, slide, advance
        from at_chain import chain, span
        for n in range(10):
            assert span(5,n)==sum(1<<x for x in set(range(n+1))|set(range(2,3+n)))
        plan=json.loads(json.dumps(compile_query(prefix,tracks,explain=True)))
        assert plan["domains"] and plan["suffixes"]
        for seed in (0,194290,0xffffffff):
            for lo,hi in ((0,0),(37,499),(999,1001)):
                direct=reverse(prefix,tracks,seed,lo,hi)
                compiled=slide(plan,seed,lo,hi)
                for field in ("current_AT","histories","distinct_ZY","distinct_Z"):
                    assert compiled[field]==direct[field]
                assert not compiled["certified"]
        assert advance(advance(42,567),10**9)==advance(42,10**9+567)
        both=[[dict(first,species=[1,56],dx=[.5,1.5])],[last]]
        either=slide(compile_query(prefix,both),194290,37,499)
        assert set(got["current_AT"])<=set(either["current_AT"])
        assert all(c["path_mask"]==1 for c in either["cases"])
        assert not slide(compile_query(prefix,[[first,last]]),194290)["current_AT"]
        assert compile_query(prefix,tracks,budget=1)["status"]=="UNRESOLVED_LIMIT"
        opt=slide(compile_query(prefix,[[last],[last]],optional=True),194290,0,40)
        assert opt["histories"]==82 and opt["tiers"][0]["count"]==0
        assert opt["best_matches"]==1
        fragments=compile_query(prefix,[[first],[dict(frame=2,species=1,node=6)]],optional=True)
        assert slide(fragments,194290,require=[0,1])["distinct_A"]>0
        assert slide(fragments,194290,require=[0,1],separate=[(0,1)])["distinct_A"]==0
        assert slide(fragments,194290,separate=[(0,1)])["best_matches"]==1
        assert slide(fragments,194290,ignore=[0,1])["best_matches"]==0
        assert slide(fragments,194290,ignore=[1],require=[0])["current_AT"]==reverse(prefix,[[first]],194290)["current_AT"]
        assert sum(q["histories"] for q in opt["top_support"])<=82
        assert chain(opt,opt)["status"]=="UNRESOLVED_CONTINUATION"
        assert chain(opt,opt,reentry=True)["status"]=="UNRESOLVED_WINDOW"
        later=slide(compile_query(prefix,[],optional=True),194290,0,64)
        joined=chain(opt,later,reentry=True,dmin=2,dmax=4)
        assert joined["status"]=="FINITE_DOMAIN"
        zs={a+d for a in opt["current_AT"] for d in (2,3,4)}
        expected_a={z+c["Y"] for c in later["cases"] for z in zs
                    if int(c["Z_mask_hex"],16)>>z&1}
        assert set(joined["current_AT"])==expected_a
        assert reverse(prefix,tracks,explain=True)==free
        # Ranking is optional for standalone environments without numpy.
        if "--rank" in sys.argv:
            from rank_pose import rank
            path=Path(folder)/"det.json"
            groups=[dict(species=1,score=.8,alternatives=[dict(species=56,score=.4)]),
                    dict(species=1,score=.6)]
            path.write_text(json.dumps([dict(frame=3,groups=groups)]),encoding="utf-8")
            from retired.pose_pipeline import detector_observations
            obs=detector_observations([dict(frame=3,groups=groups)],3)
            expected_scores={}
            for z,y,at,score in evaluate(prefix,obs,194290,0,80)["rank"]:
                expected_scores[at]=max(expected_scores.get(at,0),round(score*1e6))
            assert rank(prefix,path,194290,80)["scores_by_A_millionths"]==expected_scores
    print("PASS reverse producer, screen side, injective assignments, nonzero Z offset and hidden birth")


if __name__=="__main__":
    run()

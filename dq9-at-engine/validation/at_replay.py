"""Regression replay with serialized observations and no ROM, DST or emulator."""
import json
from pathlib import Path
import sys

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from at_relation import slide


def load(path):
    return json.loads(path.read_text(encoding="utf-8"))


def main(folder):
    seed=194290
    expected={"prefix":(19,None), "slime":(9,2414), "moomon":(5,1942)}
    for name,(count,leader) in expected.items():
        plan=load(folder/(name+".json"))
        result=slide(plan,seed)
        best=result["tiers"][0]
        assert result["histories"]==15*5001 and not result["certified"]
        assert best["count"]==count and result["outcome"]=="AMBIGUOUS"
        if leader is None:
            assert {2414,1942,4874}<=set(best["current_AT"])
        else:
            assert result["support_leaders"]==[leader]
            other=1942 if leader==2414 else 2414
            assert leader in best["current_AT"] and other not in best["current_AT"]
            assert other in result["current_AT"]
            z=leader-82
            cases=[c for c in result["cases"] if c["matches"]==5 and c["path_mask"]&8
                   and c["Y"]==82 and (int(c["Z_mask_hex"],16)>>z)&1]
            assert any(c["births"][-2:]==[[80,660,7],[82,732,8]] for c in cases)
            no_right=slide(plan,seed,ignore=[4])
            assert {2414,1942}<=set(no_right["tiers"][0]["current_AT"])
            required=slide(plan,seed,require=range(5))
            assert required["current_AT"]==best["current_AT"]
            assert slide(plan,seed,ignore=[0,1])["tiers"][0]["count"]==(160 if name=="slime" else 134)
        print(name,best["count"],best["current_AT"],"certified",result["certified"])
    print("PASS")


if __name__=="__main__":
    main(Path(sys.argv[1]))

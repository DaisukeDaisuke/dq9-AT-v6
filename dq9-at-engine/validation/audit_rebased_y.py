"""Independent evaluation ONLY, after the image+ROM candidate run.

An oracle frame defines the evaluation origin, not a production reset detector.
Report per-frame Y agreement, and distinguish Y agreement from identity and
from the model's unsupported interval. Never feed this output into run.py.
"""
import argparse
import csv
import json
from collections import Counter, defaultdict
from pathlib import Path


def audit(candidates, truth, origin, end, trace=None):
    with Path(truth).open(encoding="utf-8") as f:
        actual = [json.loads(line)["atDraws"] for line in f]
    if not (1 <= origin <= end <= len(actual)):
        raise ValueError("invalid evaluation interval")
    z, a = actual[origin - 1], actual[end - 1]
    rows = 0
    zs, aa, yy, statuses = set(), set(), set(), Counter()
    true_joint = []
    with Path(candidates).open(encoding="utf-8") as f:
        for r in csv.DictReader(f, delimiter="\t"):
            if int(r["frame"]) != end or int(r["entry_draws"]) != 0:
                raise ValueError("expected matching endpoint and zero pre-field entry draws")
            rz, y, ra = (int(r[k]) for k in ("Z", "Y_model", "A_model"))
            if rz + y != ra:
                raise ValueError("inconsistent joint history")
            rows += 1
            zs.add(rz)
            aa.add(ra)
            yy.add(y)
            statuses[r["status"]] += 1
            if rz == z and ra == a:
                true_joint.append(r["path"])
    result = dict(origin_frame=origin, end=end, oracle_Z=z, oracle_A=a,
                  oracle_Y=a-z, joint=rows, distinct_Z=len(zs),
                  distinct_A_model=len(aa), Y_values=sorted(yy),
                  status=dict(statuses), true_joint_paths=true_joint,
                  certified=False)
    if trace is not None:
        groups = defaultdict(list)
        with Path(trace).open(encoding="utf-8") as f:
            for r in csv.DictReader(f, delimiter="\t"):
                if int(r["Z"]) != z:
                    raise ValueError("diagnostic trace must be conditioned on evaluation Z")
                fr = int(r["frame"])
                if origin <= fr <= end:
                    groups[r["path"]].append((fr, int(r["Y_model"]), r["status"]))
        result["trace"] = {}
        for p, g in groups.items():
            if [fr for fr, _, _ in g] != list(range(origin, end+1)):
                raise ValueError("incomplete diagnostic trace")
            bad = [fr for fr, y, _ in g if y != actual[fr-1]-z]
            unsupported = [fr for fr, _, s in g if s == "unsupported"]
            result["trace"][p] = dict(mismatch_count=len(bad),
                first_mismatch=bad[0] if bad else None,
                first_unsupported=unsupported[0] if unsupported else None,
                final_Y=g[-1][1])
    return result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("candidates")
    p.add_argument("truth")
    p.add_argument("--origin", type=int, required=True)
    p.add_argument("--end", type=int, required=True)
    p.add_argument("--trace")
    a = p.parse_args()
    print(json.dumps(audit(a.candidates, a.truth, a.origin, a.end, a.trace),
                     ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
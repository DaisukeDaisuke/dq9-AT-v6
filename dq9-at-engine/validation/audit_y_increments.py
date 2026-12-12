"""Post-hoc validation: compare Y increments, not cumulative-Y equality.

Guest traces are diagnostic only. The image/ROM model must finish before
this program is invoked. No audit output is a production model input.
"""
import argparse
import csv
import json
from pathlib import Path


def cohort(traces):
    keys = ("frame", "player", "zone", "party", "times", "loop")
    if len(traces) < 2 or len(traces[0]) < 2:
        raise ValueError("need at least two nonempty trajectories")
    for t in traces:
        if len(t) != len(traces[0]) or t[0]["Y"] != 0:
            raise ValueError("inconsistent trace length or origin")
        for i, (a, b) in enumerate(zip(traces[0], t)):
            if any(a[k] != b[k] for k in keys):
                raise ValueError(f"exogenous trajectory differs at {a['frame']}")
            if i and (b["frame"] != t[i-1]["frame"] + 1 or b["Y"] < t[i-1]["Y"]):
                raise ValueError("need contiguous nondecreasing one-frame Y trace")
    common, event, same_event, draws = 0, 0, 0, 0
    splits = []
    for i in range(1, len(traces[0])):
        d = [t[i]["Y"] - t[i-1]["Y"] for t in traces]
        event += any(d)
        if len(set(d)) == 1:
            common += 1
            same_event += d[0] > 0
            draws += d[0]
        else:
            splits.append(dict(frame=traces[0][i]["frame"], delta=d))
    return dict(updates=len(traces[0])-1, common_updates=common,
                event_updates=event, common_positive_updates=same_event,
                common_draws=draws, totals=[t[-1]["Y"] for t in traces],
                split_updates=splits)


def external(rows, actual, origin, end):
    if not 1 <= origin < end <= len(actual):
        raise ValueError("bad evaluation range")
    rows = [r for r in rows if origin <= int(r["frame"]) <= end]
    if [int(r["frame"]) for r in rows] != list(range(origin, end+1)):
        raise ValueError("missing prediction frame")
    result = dict(origin=origin, end=end, actual_draws=0, actual_positive_updates=0,
                  fixed_predicted_draws=0, fixed_correct_draws=0,
                  fixed_correct_positive_updates=0, fixed_wrong_updates=0,
                  first_fixed_mismatch=None, first_unsupported=None,
                  split_updates=0, certified=False)
    for r in rows:
        f = int(r["frame"])
        if int(r["unsupported"]) and result["first_unsupported"] is None:
            result["first_unsupported"] = f
        if f == origin:
            continue
        d = actual[f-1] - actual[f-2]
        if d < 0:
            raise ValueError("seed epoch reset in evaluation range")
        result["actual_draws"] += d
        result["actual_positive_updates"] += d > 0
        if r["common_delta"] == "split":
            result["split_updates"] += 1
            continue
        v = int(r["common_delta"])
        result["fixed_predicted_draws"] += v
        if v == d:
            result["fixed_correct_draws"] += d
            result["fixed_correct_positive_updates"] += d > 0
        else:
            result["fixed_wrong_updates"] += 1
            if result["first_fixed_mismatch"] is None:
                result["first_fixed_mismatch"] = dict(frame=f, model=v, actual=d)
    return result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest="kind", required=True)
    c = sub.add_parser("cohort")
    c.add_argument("traces", type=Path, nargs="+")
    e = sub.add_parser("external")
    e.add_argument("geometry", type=Path)
    e.add_argument("truth", type=Path)
    e.add_argument("--origin", type=int, required=True)
    e.add_argument("--end", type=int, required=True)
    a = p.parse_args()
    if a.kind == "cohort":
        result = cohort([json.loads(f.read_text(encoding="utf-8")) for f in a.traces])
    else:
        with a.geometry.open(encoding="utf-8") as f:
            rows = list(csv.DictReader(f, delimiter="\t"))
        with a.truth.open(encoding="utf-8") as f:
            actual = [json.loads(line)["atDraws"] for line in f]
        result = external(rows, actual, a.origin, a.end)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()

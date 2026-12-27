import json, statistics, sys, collections
from pathlib import Path

keys = ["Qi6", "SaCQ", "xFM"]


def read(k, s):
    p = Path(f"{k}-{s}.json")
    return json.loads(p.read_text())["passages"]


def allrows(s):
    return [p for k in keys for p in read(k, s)]


base = allrows("base")
for t in sys.argv[1:]:
    d = allrows(t)
    s = [p["seconds"] for p in d]
    c = collections.Counter()
    l = 0
    miss = 0
    extra = 0
    witness = 0
    st = 0
    ns = 0
    missing = 0
    v = allrows({"final": "edge", "trail": "history"}.get(t, "base"))
    for b, p, e in zip(base, d, v, strict=True):
        assert p["window"] == b["window"] == e["window"]
        assert b["origin"] == p["origin"] and b["recognized"] == p["recognized"]
        assert (p["status"], p.get("current")) == (e["status"], e.get("current"))
        sec = p["seconds"]
        a = p.get("current", [])
        old = b.get("current", [])
        lost = set(old) - set(a)
        added = set(a) - set(old)
        miss += len(lost)
        if old:
            extra += len(added)
            st += len(old)
            ns += len(a)
        z = []
        for n in ("F05", "F06"):
            if n not in p:
                continue
            assert p[n]["cuts"] == e[n]["cuts"]
            for q in p[n].get("queries", []):
                for h in q["questions"]:
                    c[h["mode"]] += 1
                    if "visible_by" in h:
                        z.append((q["f"], h["visible_by"], q["after"]))
                        witness += 1
                    if h["joint_upper"] is not None:
                        assert q["after"] <= h["joint_upper"] <= h["location"] <= q["forecast"], (h, q)
        print(p["window"][0], len(old), len(a), sec, z, len(lost), p["status"])
    print(
        t,
        collections.Counter(p["status"] for p in d),
        "med",
        statistics.median(s),
        "max",
        max(s),
        "sum",
        sum(s),
        "overmin",
        sum(i > 60 for i in s),
        "miss",
        miss,
        "extra",
        extra,
        "old",
        st,
        "new",
        ns,
        "deadlines",
        witness,
        c,
    )

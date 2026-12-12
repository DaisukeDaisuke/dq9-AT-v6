"""Compile observations back to entry once, then slide on arbitrary LCG windows."""
import argparse
from collections import defaultdict
import hashlib
import json
from pathlib import Path

from reverse_pose import reverse


def advance(seed, n):
    if not 0 <= seed < 1<<32 or n < 0:
        raise ValueError("expected uint32 seed and nonnegative offset")
    m,b = 0x41c64e6d,0x3039
    while n:
        if n&1:
            seed = (m*seed+b)&0xffffffff
        m,b = m*m&0xffffffff, (m+1)*b&0xffffffff
        n >>= 1
    return seed


def graph_id(prefix):
    digest = hashlib.sha256()
    for part in ("meta","vertices","edges","groups","classes","nodes","poses"):
        with Path(str(prefix)+"."+part+".tsv").open("rb") as f:
            digest.update(part.encode())
            digest.update(hashlib.file_digest(f,"sha256").digest())
    return digest.hexdigest()


def compile_query(prefix, tracks, *, optional=False, budget=200000, explain=False):
    if Path(str(prefix)+".diagnostic.txt").exists():
        raise ValueError("diagnostic graph")
    plan = reverse(prefix,tracks,budget=budget,explain=explain,optional=optional,retain=True)
    plan["graph_id"] = graph_id(prefix)
    for k in ("lo","hi","unresolved_initial_AT"):
        plan.pop(k,None)
    return plan


def set_bits(bits):
    while bits:
        low = bits & -bits
        yield low.bit_length()-1
        bits ^= low


def slide(plan, seed, lo=0, hi=5000, *, require=(), separate=(), ignore=()):
    if plan.get("format")!="pose-guards-v1" or plan["status"]!="FINITE_DOMAIN":
        raise ValueError("complete compiled relation required")
    if not 0<=lo<=hi:
        raise ValueError("invalid Z window")
    require=sorted(set(require))
    ignore=sorted(set(ignore))
    if ignore and (not plan["optional"] or set(ignore)&set(require)):
        raise ValueError("only unrequired tracks of an optional plan may be ignored")
    separate=sorted(set(tuple(sorted(pair)) for pair in separate))
    if any(len(pair)!=2 or pair[0]==pair[1] for pair in separate):
        raise ValueError("expected pairs of distinct track indices")
    if any(type(i) is not int or not 0<=i<len(plan["tracks"])
           for i in require+ignore+[t for pair in separate for t in pair]):
        raise ValueError("unknown track index")
    n = hi-lo+1
    full = (1<<n)-1
    state = advance(seed,lo)
    raw = []
    for _ in range(n+max(y for y,_ in plan["terminals"].values())):
        raw.append((state>>16)&32767)
        state = (state*0x41c64e6d+0x3039)&0xffffffff
    # Each raw predicate is evaluated once on the global tape. Shift by
    # the relative request k; never advance a second time on a reread.
    masks = []
    for h in plan["domains"]:
        domain = int(h,16).to_bytes(4096,"little")
        packed = bytearray((len(raw)+7)//8)
        for i,r in enumerate(raw):
            packed[i//8] |= ((domain[r//8]>>(r%8))&1)<<(i%8)
        masks.append(int.from_bytes(packed,"little"))
    table = {-int(v):(full,int(v),y+1) for v,(y,_) in plan["terminals"].items()}
    for i,(k,d,tail) in enumerate(plan["suffixes"],1):
        zs,v,next_k = table[tail]
        if not 1<=k<next_k or not 0<=d<len(masks):
            raise ValueError("invalid guard ordering")
        table[i] = (zs & (masks[d]>>k),v,k)

    cases = []
    per_path = defaultdict(int)
    per_y = defaultdict(int)
    seen = defaultdict(int)
    scores = defaultdict(int)
    # For the best evidence tier, measure support without counting
    # alternate track assignments on one (path,Z) multiple times.
    strongest = -1
    joint = defaultdict(int)
    unsupported = 0
    for c in plan["cases"]:
        zs,v,_ = table[c["guard"]]
        y,bad = plan["terminals"][str(v)]
        if y!=c["Y"] or not 0<c["path_mask"]<1<<plan["path_count"]:
            raise ValueError("corrupt terminal or path")
        if not zs:
            continue
        births=c["births"]
        if any(births[i] for i in ignore):
            continue
        if any(not births[i] for i in require):
            continue
        if any(births[i] and births[j] and births[i][0]==births[j][0] for i,j in separate):
            continue
        matches = sum(map(bool,c["births"]))
        if matches>strongest:
            joint.clear()
            strongest=matches
        if matches==strongest:
            for z in set_bits(zs):
                joint[z+y,z] |= c["path_mask"]
        cases.append(dict(c,Z_mask_hex=hex(zs),terminal=v,unsupported=bad,matches=matches))
        per_y[y] |= zs
        scores[matches] |= zs<<y
        if bad:
            unsupported |= zs<<y
        for p in set_bits(c["path_mask"]):
            per_path[p,v] |= zs
    for (p,v),bits in per_path.items():
        if seen[p]&bits:
            raise ValueError("ambiguous terminal for one path and Z")
        seen[p] |= bits
    if plan["optional"] and not require and any(seen[p]!=full for p in range(plan["path_count"])):
        raise ValueError("missing skip branch or partial graph")
    all_a = all_z = 0
    tiers = []
    for score in reversed(range(len(plan["tracks"])-len(ignore)+1)):
        bits = scores[score] & ~all_a
        all_a |= bits
        tiers.append(dict(matches=score,count=bits.bit_count(),
                          current_AT=[lo+i for i in set_bits(bits)]))
    for zs in per_y.values():
        all_z |= zs
    count = all_a.bit_count()
    support = {}
    for (a,z),ps in joint.items():
        entry = support.setdefault(a,dict(AT=a+lo,histories=0,paths=0,origins=[]))
        entry["histories"] += ps.bit_count()
        entry["paths"] |= ps
        entry["origins"].append(dict(Z=z+lo,Y=a-z,path_mask=ps))
    best = sorted(support.values(),key=lambda a:(-a["histories"],a["AT"]))
    leaders = [a["AT"] for a in best if a["histories"]==best[0]["histories"]]
    outcome = "NO_MODEL_SUPPORT" if not count else "MODEL_SINGLETON" if count==1 else "AMBIGUOUS"
    return dict(status="FINITE_DOMAIN",outcome=outcome,certified=False,
                unresolved_continuous_remainder=True,graph_id=plan["graph_id"],
                end=plan["end"],seeded=True,seed=seed,lo=lo,hi=hi,optional=plan["optional"],
                observations=plan["tracks"],cases=cases,tiers=tiers,distinct_A=count,
                best_matches=strongest,top_support=best,support_leaders=leaders,
                required_tracks=require,separate=separate,ignored_tracks=ignore,
                support_is_probability=False,
                current_AT=[lo+i for i in set_bits(all_a)],distinct_Z=all_z.bit_count(),
                histories=sum(b.bit_count() for b in seen.values()),final_Y=sorted(per_y),
                distinct_ZY=sum(b.bit_count() for b in per_y.values()),
                unsupported_A=[lo+i for i in set_bits(unsupported)])


def main(argv=None):
    p=argparse.ArgumentParser(description=__doc__)
    sub=p.add_subparsers(dest="mode",required=True)
    c=sub.add_parser("compile")
    c.add_argument("graph",type=Path)
    c.add_argument("tracks",type=Path)
    c.add_argument("--optional",action="store_true")
    c.add_argument("--budget",type=int,default=200000)
    c.add_argument("--explain",action="store_true")
    s=sub.add_parser("slide")
    s.add_argument("plan",type=Path)
    s.add_argument("--seed",type=int,required=True)
    s.add_argument("--lo",type=int,default=0)
    s.add_argument("--hi",type=int,default=5000)
    s.add_argument("--require",type=int,action="append",default=[],metavar="INDEX")
    s.add_argument("--ignore",type=int,action="append",default=[],metavar="INDEX")
    s.add_argument("--separate",type=int,nargs=2,action="append",default=[],metavar=("I","J"))
    for command in (s,c):
        command.add_argument("out",type=Path)
    a=p.parse_args(argv)
    if a.mode=="compile":
        result=compile_query(a.graph,json.loads(a.tracks.read_text(encoding="utf-8")),
                             optional=a.optional,budget=a.budget,explain=a.explain)
    else:
        result=slide(json.loads(a.plan.read_text(encoding="utf-8")),a.seed,a.lo,a.hi,
                     require=a.require,separate=a.separate,ignore=a.ignore)
    with a.out.open("x",encoding="utf-8") as f:
        json.dump(result,f,separators=(",",":"))
    print(json.dumps({k:result[k] for k in ("status","outcome","peak","histories","distinct_A","certified") if k in result}))
    if result["status"]!="FINITE_DOMAIN":
        raise SystemExit(3)


if __name__=="__main__":
    main()

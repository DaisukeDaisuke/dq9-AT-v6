"""Optional flat, fixed-camera constraint. Keep *all* admissible scales.

For relative XZ = (x,z), let the projected centre be 128 + s(z)*x,
where s is positive and nondecreasing towards the camera. A detection
provides only an interval [left,right] containing that centre. It does not
supply a node, exact depth or even a single focal length. Units: px/raw Q12.
"""
from functools import lru_cache


def greater(a,b):
    return a[1]*b[2] > b[1]*a[2]


def insert(front, point, lower):
    # Lower at a smaller depth constrains every larger depth. Upper at a
    # larger depth constrains every smaller one. Keep only nondominated cuts.
    def dominates(a,b):
        if lower:
            return a[0]<=b[0] and not greater(b,a)
        return a[0]>=b[0] and not greater(a,b)
    if any(dominates(q,point) for q in front):
        return front
    return tuple(q for q in front if not dominates(point,q))+(point,)


@lru_cache(maxsize=8192)
def intersect(domain, x, z, span):
    """One extra sample. None is a contradiction; () means unconstrained."""
    if not span:
        return domain
    left,right = span
    if not x:
        return domain if left<=128<=right else None
    lo,hi = (left-128,right-128) if x>0 else (128-right,128-left)
    if hi<=0:
        return None
    lower,upper = domain or ((),())
    low,high = (z,lo,abs(x)),(z,hi,abs(x))
    if any(q[0]<=z and greater(q,high) for q in lower):
        return None
    if any(q[0]>=z and greater(low,q) for q in upper):
        return None
    return (insert(lower,low,True) if lo>0 else lower,insert(upper,high,False))

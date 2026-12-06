"""Room assumptions used by both the simulator and the calculator."""
import numpy as np

ROOMS={50000:('新贵场',(2,10),(0,1)),100000:('富豪场',(5,15),(0,3))}
USUAL_TOP={50000:8_000_000,100000:12_000_000}


def red_count_weight(count):
    # A mild uplift for the first two reds, with no quota or additional boost beyond two.
    return 1.10 ** np.minimum(count, 2)


def tail_weight(values,entry):
    values=np.asarray(values,dtype=float)
    if entry not in USUAL_TOP:return np.ones_like(values)
    top=USUAL_TOP[entry]
    return 1/(1+np.maximum(values-top,0)/(.10*top))**2

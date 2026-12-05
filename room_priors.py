"""Empirical room ranges supplied by the player, expressed in game coins."""
from functools import lru_cache
from pathlib import Path
import json
import numpy as np

VALUE_BANDS={50000:(1_000_000,7_000_000),100000:(3_000_000,10_000_000)}
GOLD_RANGE=(10,15)
RED_LIMIT={50000:1,100000:3}

def value_weight(values,entry):
    lo,hi=VALUE_BANDS[entry]
    values=np.asarray(values)
    distance=np.maximum(np.maximum(0,lo-values)/(.30*lo),np.maximum(0,values-hi)/(.20*hi))
    return .06+.94*np.exp(-.5*distance**2)

@lru_cache(maxsize=1)
def prior_samples():
    path=Path(__file__).with_name('room-priors.json')
    return {int(k):np.asarray(v) for k,v in json.loads(path.read_bytes())['samples'].items()}

@lru_cache(maxsize=80)
def forecast_caps(entry,rows):
    # 20 is the player's typical ceiling per group, independently of the lot size.
    bank=prior_samples().get(entry)
    caps={'*':20,'全部':4*rows,'Z':RED_LIMIT.get(entry,3)}
    if bank is not None:
        same=bank[bank[:,0]==rows]
        by_grade=(same if len(same) else bank)[:,1:6]
        caps['全部']=int(np.quantile(by_grade.sum(axis=1),.99,method='higher'))
    return caps

def reweight_prices(values,entry):
    """Deterministic weighted quantiles of feasible prices, keeping point evidence intact."""
    if entry not in VALUE_BANDS or len(values)<2:return sorted(values)
    prices=np.sort(values)
    weights=value_weight(prices,entry)
    probs=weights.cumsum()/weights.sum()
    draws=(np.arange(len(prices))+.5)/len(prices)
    return prices[np.searchsorted(probs,draws)].tolist()

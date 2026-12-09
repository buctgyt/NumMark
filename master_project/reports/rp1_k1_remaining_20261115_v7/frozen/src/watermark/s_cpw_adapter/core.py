from __future__ import annotations
from dataclasses import dataclass
import hashlib
import numpy as np

@dataclass(frozen=True)
class AdapterConfig:
    key: bytes = b"scpw-oisst-adapted-v1.15"
    n_groups: int = 32
    bit_position: int = 0
    scale: int = 100
    solver: str = "A"
    salt: int = 0


def _digest(key: bytes, payload: bytes, value: int) -> bytes:
    return hashlib.sha256(key + b"|" + payload + b"|" + str(value).encode()).digest()


def group_ids(pk: np.ndarray, key: bytes, n_groups: int, salt: int = 0) -> np.ndarray:
    """ADAPTATION_DEFINED: keyed PK grouping; paper's exact hash contract is unavailable."""
    out = np.empty(len(pk), dtype=np.int64)
    for i, p in enumerate(pk):
        out[i] = int.from_bytes(hashlib.sha256(key + b"|" + str(int(p)).encode() + b"|" + str(salt).encode()).digest()[:8], "big") % n_groups
    return out


def _target_bits(groups: np.ndarray, payload: bytes, n_groups: int) -> np.ndarray:
    bits = np.unpackbits(np.frombuffer(payload, dtype=np.uint8))
    if len(bits) == 0: raise ValueError("payload must not be empty")
    return bits[groups % len(bits)].astype(np.uint8)


def _candidate_score(values: np.ndarray, groups: np.ndarray, payload: bytes, pos: int, solver: str) -> tuple[float, int, float]:
    target = _target_bits(groups, payload, len(payload) * 8)
    bits = ((values.astype(np.int64) >> pos) & 1).astype(np.uint8)
    good = bits == target
    # Exact histogram-preserving assignment has at least all already-good rows unchanged.
    unchanged = int(good.sum())
    # The remaining values are assigned by the selected deterministic permutation policy.
    if solver == "A":
        mod_cost = float(np.abs(_optimal_permutation(values, target, pos) - values).sum())
    else:
        mod_cost = float(np.abs(_greedy_permutation(values, target, pos) - values).sum())
    return float(unchanged / len(values)), int((~good).sum()), mod_cost


def _optimal_permutation(values: np.ndarray, target: np.ndarray, pos: int) -> np.ndarray:
    """ADAPTATION_DEFINED: maximize unchanged rows, then deterministic absolute delta."""
    n = len(values); result = np.empty(n, dtype=values.dtype)
    remaining = list(range(n)); value_bits = ((values.astype(np.int64) >> pos) & 1).astype(np.uint8)
    for bit in (0, 1):
        rows = np.flatnonzero(target == bit)
        same = [j for j in remaining if value_bits[j] == bit]
        same_set = set(same)
        for i in rows:
            if i in same_set:
                result[i] = values[i]; remaining.remove(i); same_set.remove(i)
    # Fill unmatched rows with nearest remaining value, deterministic by (distance, value, index).
    assigned = np.zeros(n, dtype=bool)
    for i in range(n):
        if i not in remaining and value_bits[i] == target[i]: assigned[i] = True
    rem = remaining[:]
    for i in range(n):
        if assigned[i]: continue
        candidates = [q for q in rem if value_bits[q] == target[i]]
        pool = candidates or rem
        j = min(pool, key=lambda q: (abs(int(values[q])-int(values[i])), int(values[q]), q))
        result[i] = values[j]; rem.remove(j)
    return result


def _greedy_permutation(values: np.ndarray, target: np.ndarray, pos: int) -> np.ndarray:
    """ADAPTATION_DEFINED: row-order greedy donor assignment."""
    n=len(values); result=np.empty(n,dtype=values.dtype); rem=list(range(n)); bits=((values.astype(np.int64)>>pos)&1).astype(np.uint8)
    for i in range(n):
        candidates=[j for j in rem if bits[j]==target[i]]
        pool=candidates or rem
        j=min(pool,key=lambda q:(abs(int(values[q])-int(values[i])),int(values[q]),q))
        result[i]=values[j]; rem.remove(j)
    return result


def _assign(values: np.ndarray, target: np.ndarray, pos: int, solver: str) -> np.ndarray:
    return _optimal_permutation(values,target,pos) if solver == "A" else _greedy_permutation(values,target,pos)


def embed(values: np.ndarray, pk: np.ndarray, payload: bytes, config: AdapterConfig) -> tuple[np.ndarray, dict]:
    values=np.asarray(values,dtype=np.int64); pk=np.asarray(pk,dtype=np.int64)
    if values.ndim != 1 or len(values)!=len(pk): raise ValueError("values and pk must be 1-D and aligned")
    candidates=[]
    salts=range(16) if config.solver=="A" else range(4)
    for salt in salts:
        g=group_ids(pk,config.key,config.n_groups,salt)
        for pos in range(4):
            ratio, changed, cost=_candidate_score(values,g,payload,pos,config.solver)
            candidates.append((ratio,-cost,-changed,-salt,-pos,salt,pos,g))
    best=max(candidates,key=lambda x:x[:5]); _,_,_,_,_,salt,pos,g=best
    target=_target_bits(g,payload,len(payload)*8); out=_assign(values,target,pos,config.solver)
    return out,{"solver":config.solver,"salt":int(salt),"bit_position":int(pos),"n_groups":config.n_groups,"good_ratio_before":float(np.mean(((values>>pos)&1)==target)),"modified_fraction":float(np.mean(out!=values),),"payload_bits":len(payload)*8}


def extract(values: np.ndarray, pk: np.ndarray, payload: bytes, config: AdapterConfig, salt: int, bit_position: int) -> dict:
    values=np.asarray(values,dtype=np.int64); groups=group_ids(np.asarray(pk,dtype=np.int64),config.key,config.n_groups,salt)
    bits=((values>>bit_position)&1).astype(np.uint8); expected=np.unpackbits(np.frombuffer(payload,dtype=np.uint8))
    recovered=np.zeros_like(expected); counts=[]
    for g in range(len(expected)):
        b=bits[groups==g]
        counts.append(int(len(b))); recovered[g]=int(np.sum(b)>=((len(b)+1)//2)) if len(b) else 0
    score=float(np.mean(recovered==expected))
    return {"score":score,"recovered_bits":"".join(map(str,recovered.tolist())),"expected_bits":"".join(map(str,expected.tolist())),"group_counts":counts}


def calibrate_threshold(original: np.ndarray, pk: np.ndarray, payload: bytes, config: AdapterConfig, salt: int, bit_position: int, trials: int=64) -> dict:
    vals=[]
    for t in range(trials):
        k=hashlib.sha256(config.key+b"|null|"+str(t).encode()).digest()
        c=AdapterConfig(key=k,n_groups=config.n_groups)
        vals.append(extract(original,pk,payload,c,salt,bit_position)["score"])
    threshold=float(min(0.95,max(0.60,np.quantile(vals,0.99)+0.02)))
    return {"threshold":threshold,"null_scores":vals,"calibration_trials":trials}


def metrics(original: np.ndarray, marked: np.ndarray) -> dict:
    d=marked.astype(np.float64)-original.astype(np.float64)
    hist_equal=bool(np.array_equal(np.sort(original),np.sort(marked)))
    if len(original):
        _, a = np.unique(original, return_counts=True); _, b = np.unique(marked, return_counts=True)
        hist_distance = 0.0 if hist_equal else 1.0
        corr = float(np.corrcoef(original.astype(float), marked.astype(float))[0,1]) if np.std(original) and np.std(marked) else 1.0
    else:
        hist_distance, corr = 0.0, 1.0
    return {"modified_fraction":float(np.mean(d!=0)),"rmse":float(np.sqrt(np.mean(d*d))),"max_delta_packed":int(np.max(np.abs(d))) if len(d) else 0,"mean_change":float(np.mean(d)),"variance_change":float(np.var(marked)-np.var(original)),"histogram_exact":hist_equal,"histogram_l1_distance":hist_distance,"correlation_original_marked":corr,"correlation_change":float(1.0-corr)}

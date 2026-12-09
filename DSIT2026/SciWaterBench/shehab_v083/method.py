import hashlib
import numpy as np
from scipy.special import expit, ndtr


def partitions(pk, key, m):
    pk = np.asarray(pk)
    if pk.ndim != 2 or pk.shape[1] != 3 or np.any(pk < 0) or np.any(pk >= 2**32):
        raise ValueError('PK must be three uint32 indices')
    if not np.array_equal(pk, pk.astype(np.uint32)) or len(np.unique(pk, axis=0)) != len(pk):
        raise ValueError('PK must be integral and unique')
    def group(row):
        b = row.astype('>u4').tobytes()
        return int.from_bytes(hashlib.sha256(key + hashlib.sha256(b + key).digest()).digest(), 'big') % m
    return np.array([group(row) for row in pk], dtype=np.int64)


def tail(x, c):
    x = np.asarray(x, dtype=np.float64)
    return float(np.mean(x >= x.mean() + c*x.std(ddof=0)))


def smooth(x, c, alpha):
    return float(np.mean(expit(alpha*(x - x.mean() - c*x.std(ddof=0)))))


def optimize(x, lower, upper, bit, profile, c):
    """Feasible cyclic coordinate pattern search on normalized box coordinates.

    Poll +/- mesh in PK order; choose strict best feasible candidate, ties +.
    Each successful sweep expands the mesh, unsuccessful sweep contracts it.
    No gradient, result-dependent restart, detector, or payload-score objective.
    """
    x = np.array(x, dtype=np.float64, copy=True)
    lower, upper = np.asarray(lower), np.asarray(upper)
    radius = np.maximum(-lower, upper)
    u = np.zeros_like(x)
    sign = 1 if bit else -1
    mesh = profile['mesh_initial']
    current = x.copy()
    best = sign*smooth(current, c, profile['alpha_f'])
    start = best
    evaluations = 1
    for sweep in range(1, profile['max_sweeps']+1):
        improved = False
        for j in range(len(x)):
            choice = None
            candidate_best = best
            for direction in (1, -1):
                new_u = u[j] + direction*mesh
                delta = new_u*radius[j]
                if radius[j] == 0 or delta < lower[j] or delta > upper[j]:
                    continue
                trial = current.copy()
                trial[j] = x[j]+delta
                score = sign*smooth(trial, c, profile['alpha_f'])
                evaluations += 1
                if score > candidate_best + profile['improvement_tolerance']:
                    candidate_best, choice = score, (new_u, trial[j])
            if choice is not None:
                u[j], current[j] = choice
                best = candidate_best
                improved = True
        mesh = min(profile['mesh_cap'], mesh*profile['mesh_expand']) if improved else mesh*profile['mesh_contract']
        if mesh < profile['mesh_tolerance']:
            break
    delta = current-x
    if np.any(delta < lower-1e-12) or np.any(delta > upper+1e-12):
        raise AssertionError('infeasible solver result')
    return current, {'sweeps': sweep, 'evaluations': evaluations, 'mesh': mesh,
                     'termination': 'mesh_tolerance' if mesh < profile['mesh_tolerance'] else 'max_sweeps',
                     'converged': mesh < profile['mesh_tolerance'],
                     'objective_initial_signed': start, 'objective_final_signed': best,
                     'hard_tail': tail(current, c)}


def threshold(x0, x1, floor=1e-12):
    """Gaussian Bayes bit threshold, exactly minimizing over all crossings/endpoints."""
    if not len(x0) or not len(x1):
        raise ValueError('both encoded bit classes required')
    mu0, mu1 = float(np.mean(x0)), float(np.mean(x1))
    s0, s1 = max(float(np.std(x0)), floor), max(float(np.std(x1)), floor)
    p0 = len(x0)/(len(x0)+len(x1)); p1 = 1-p0
    # log(p1*f1) - log(p0*f0) = a*T^2 + b*T + c
    coeff = [.5/s0**2-.5/s1**2, mu1/s1**2-mu0/s0**2,
             np.log(p1/s1)-np.log(p0/s0)-.5*mu1**2/s1**2+.5*mu0**2/s0**2]
    candidates = [0., 1.]
    roots = np.roots(np.trim_zeros(np.asarray(coeff), 'f')) if np.any(coeff) else []
    candidates += [float(r.real) for r in roots if abs(r.imag) < 1e-10 and 0 <= r.real <= 1]
    def risk(t):
        return float(p1*ndtr((t-mu1)/s1)+p0*ndtr((mu0-t)/s0))
    t = min(candidates, key=lambda v: (risk(v), v))
    return t, {'mu0':mu0,'mu1':mu1,'sigma0':s0,'sigma1':s1,'prior0':p0,
               'risk':risk(t),'candidates':candidates,'sigma_floor':floor,
               'Xmin':list(x0),'Xmax':list(x1)}


def embed(pk, values, payload, key, lower, upper, profile, m=128, c=.75, minimum=10):
    pk, values = np.asarray(pk), np.asarray(values, dtype=np.float64)
    payload = np.asarray(payload, dtype=int)
    if values.ndim != 1 or len(pk) != len(values) or not np.isfinite(values).all():
        raise ValueError('finite one-dimensional single-attribute host required')
    if not np.isin(payload,[0,1]).all() or set(payload.tolist()) != {0,1}:
        raise ValueError('both payload bit values required for fitted threshold')
    lower, upper = np.broadcast_to(lower, values.shape), np.broadcast_to(upper, values.shape)
    if np.any(lower > 0) or np.any(upper < 0):raise ValueError('zero initialization must be feasible')
    groups = partitions(pk,key,m)
    out = values.copy(); logs=[]; classes=[[],[]]
    for k in range(m):
        ids = np.flatnonzero(groups == k)
        ids = ids[np.lexsort((pk[ids,2],pk[ids,1],pk[ids,0]))]
        if len(ids) < minimum:
            logs.append({'partition':k,'n':len(ids),'termination':'skipped_small','converged':False});continue
        b = int(payload[k%len(payload)])
        out[ids], log = optimize(values[ids],lower[ids],upper[ids],b,profile,c)
        log.update(partition=k,n=len(ids),bit=b);logs.append(log)
        classes[b].append(tail(out[ids],c))
    t, fit = threshold(*classes)
    sidecar = {'T_star':t,'m':m,'c':c,'minimum':minimum,'payload_length':len(payload),
               'hash':'SHA256 nested P||Ks inner','std_ddof':0,'majority_tie':'erasure',
               'detection_class':'semi-blind','schema':'3uint32be; physical float64'}
    return out, sidecar, {'partitions':logs,'threshold_fit':fit}


def detect(pk, candidate, key, sidecar):
    """Recovery only: no original, payload truth, optimizer, or threshold fitting."""
    x = np.asarray(candidate, dtype=np.float64)
    if x.ndim != 1 or len(pk) != len(x) or not np.isfinite(x).all():raise ValueError('invalid candidate')
    g = partitions(pk,key,sidecar['m']); votes = np.zeros((sidecar['payload_length'],2),dtype=int)
    stats=[]
    for k in range(sidecar['m']):
        ids = np.flatnonzero(g==k)
        if len(ids)<sidecar['minimum']:continue
        # Match the embed-time summation order, independent of row serialization order.
        ids = ids[np.lexsort((pk[ids,2],pk[ids,1],pk[ids,0]))]
        statistic=tail(x[ids],sidecar['c']);b=int(statistic>=sidecar['T_star'])
        votes[k%len(votes),b]+=1;stats.append({'partition':k,'tail':statistic,'bit':b,'n':len(ids)})
    recovered=[int(b>a) if a!=b else None for a,b in votes]
    return {'bits':recovered,'votes':votes.tolist(),'partition_statistics':stats,'T_star':sidecar['T_star']}


def verify(recovery, claim):
    bits=recovery['bits']; errors=sum(b != int(t) for b,t in zip(bits,claim))
    return {'accept':len(bits)==len(claim) and errors==0,'BER_with_erasure_as_error':errors/len(claim),
            'exact_match':len(bits)==len(claim) and errors==0,'erasures':sum(b is None for b in bits)}

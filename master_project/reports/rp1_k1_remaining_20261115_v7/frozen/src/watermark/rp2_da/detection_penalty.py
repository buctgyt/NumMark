"""Numerics for the explicitly revised, full-payload penalty demonstration.

The dictionary and detector are unchanged.  All local teacher derivatives
are evaluated at the frozen Original Train sequence, in float64.  No teacher
is trained and no Test path is accepted by this module.
"""
from __future__ import annotations

import numpy as np
from scipy import sparse


def sensor_dictionary(operator, progress=None):
    """Exact S.T D, without constructing 480 full physical fields.

    For each unchanged carrier W, evaluate
    (W[S,:] - Qs[S,:] Qs.T W) (I-Qt Qt.T) J.T.
    """
    d = 480
    n, pairs = operator.Q_s.shape[0], operator.J.shape[1]
    sensor = operator.sensor_indices
    qs, qt = operator.Q_s, operator.Q_tau
    out = np.empty((100, 1670, d), dtype=np.float64)
    for j in range(240):
        start, stop = map(int, operator.carrier_offsets[j:j+2])
        ix = operator.carrier_indices[start:stop].astype(np.int64)
        rows, cols = ix // pairs, ix % pairs
        values = operator.carrier_signs[start:stop].astype(np.float64) * operator.coded_signs[j]
        on_sensor = np.isin(rows, sensor)
        for family in range(2):
            use = slice(None) if family == 0 else on_sensor
            raw = sparse.csc_matrix((values[use], (rows[use], cols[use])), shape=(n, pairs))
            moment = (raw.T @ qs).T
            observed = raw[sensor, :].toarray() - qs[sensor] @ moment
            observed -= (observed @ qt) @ qt.T
            out[:, :, j + family*240] = observed @ operator.J.T
        if progress and (j % 20 == 0 or j == 239):
            progress(j+1, 240)
    return out


def validate_sensor_map(operator, response):
    reports = []
    for name, z in (("periodic17", (np.arange(480) % 17 - 8).astype(np.float64)),
                    ("alternating", np.where(np.arange(480) % 2, 1., -1.))):
        z /= np.linalg.norm(z)
        field = operator.apply(z)
        expected = field[operator.sensor_indices]
        actual = response @ z
        rel = float(np.linalg.norm(expected-actual) / max(np.linalg.norm(expected), 1.))
        if rel > 1e-10:
            raise ValueError("Exact sensor restriction disagrees with the unchanged dictionary")
        reports.append({"probe": name, "relative_error": rel})
        del field
    return {"status": "PASS", "tolerance": 1e-10, "probes": reports}


def task_grams(prep, sensor_response, inverse_energy_factor, torch, device, progress=None):
    """Build LY/LQ/LJ quadratic forms by exact directional differentiation.

    480 dictionary directions are propagated together through each LSTM.
    This is a Jacobian times the dictionary, not a full sequence Jacobian.
    The physical U(B+Y + Z denorm(f(norm(Y)))) functional is included.
    """
    def tensor(value):
        return torch.as_tensor(np.asarray(value), dtype=torch.float64, device=device)
    def load(name):
        return np.load(prep / (name+'.npy'), allow_pickle=False)
    X = load('train_anomalies')
    xenergy = float(np.einsum('ij,ij->', X, X))
    del X
    H = tensor(sensor_response) @ tensor(inverse_energy_factor)
    # time, observation, coefficient
    H = H.permute(1, 0, 2).contiguous()
    std = tensor(load('input_std'))
    mean = tensor(load('input_mean'))
    target_std = tensor(load('target_std'))
    inp = (tensor(load('train_sensor_observations')).T - mean) / std
    normalized_H = H / std[None, :, None]
    Yflat = normalized_H.reshape(-1, 480)
    gy = Yflat.T @ Yflat / (100*1670)
    U = tensor(load('U300'))
    ug = U.T @ U
    bp, Z = tensor(load('B_pseudoinverse')), tensor(load('Z'))
    # Keep only observation-space quadratic factors for Q.
    metric = bp.T @ ug @ bp
    gq = torch.einsum('tri,rs,tsj->ij', H, metric, H) / xenergy
    gj = torch.zeros((480,480), dtype=torch.float64, device=device)
    reports = []
    probe = tensor((np.arange(480) % 13 - 6).astype(np.float64))
    probe /= torch.linalg.vector_norm(probe)
    perturb_input = normalized_H @ probe
    from downstream.sdeim_python.src.sdeim.lstm import KernelLSTM
    with torch.no_grad():
        for seed in range(90, 95):
            saved = torch.load(prep/f'teacher_{seed}.pt', map_location='cpu', weights_only=True)
            meta = saved['metadata']
            if not (meta['frozen'] and meta['scope'] == [0,1669] and meta['seed'] == seed
                    and not meta['watermarked_retraining'] and not meta['test_access']):
                raise ValueError('Teacher identity/scope mismatch')
            native = saved['native_state_dict']
            state = saved['frozen_float64_state_dict']
            if not all(torch.equal(state[k].float(), v) for k,v in native.items()):
                raise ValueError('Frozen analysis state differs from trained weights')
            state = {k:v.to(device=device, dtype=torch.float64) for k,v in state.items()}
            model = KernelLSTM(100,300,200).to(device=device, dtype=torch.float64)
            model.load_state_dict(state)
            model.eval().requires_grad_(False)
            # Native float64 forward supplies an independent recurrence check.
            with torch.backends.cudnn.flags(enabled=False):
                reference = model(inp[None])[0][0]
            wi, wh = state['lstm.weight_ih_l0'], state['lstm.weight_hh_l0']
            bias = state['lstm.bias_ih_l0'] + state['lstm.bias_hh_l0']
            fc, fcb = state['fc.weight'], state['fc.bias']
            hidden = torch.zeros(300, dtype=torch.float64, device=device)
            cell = torch.zeros_like(hidden)
            dh = torch.zeros((300,480), dtype=torch.float64, device=device)
            dc = torch.zeros_like(dh)
            accumulated = torch.zeros_like(gj)
            primal = torch.empty_like(reference)
            probe_jvp = torch.empty_like(reference)
            input_base = inp @ wi.T + bias
            for t in range(1670):
                pre = input_base[t] + wh @ hidden
                i, f, g, o = pre.chunk(4)
                i, f, g, o = i.sigmoid(), f.sigmoid(), g.tanh(), o.sigmoid()
                di, df, dg, do = (wi @ normalized_H[t] + wh @ dh).chunk(4, dim=0)
                di = (i*(1-i))[:,None]*di
                df = (f*(1-f))[:,None]*df
                dg = (1-g*g)[:,None]*dg
                do = (o*(1-o))[:,None]*do
                dc = f[:,None]*dc + cell[:,None]*df + g[:,None]*di + i[:,None]*dg
                cell = f*cell + i*g
                tc = cell.tanh()
                dh = tc[:,None]*do + (o*(1-tc*tc))[:,None]*dc
                hidden = o*tc
                dout = fc @ dh
                physical_coeff = bp @ H[t] + Z @ (target_std[:,None]*dout)
                accumulated += physical_coeff.T @ (ug @ physical_coeff)
                primal[t] = fc @ hidden + fcb
                probe_jvp[t] = dout @ probe
            forward_error = float(torch.max(torch.abs(primal-reference)).item())
            eps = 1e-4
            with torch.backends.cudnn.flags(enabled=False):
                plus = model((inp+eps*perturb_input)[None])[0][0]
                minus = model((inp-eps*perturb_input)[None])[0][0]
            finite_diff = (plus-minus)/(2*eps)
            jvp_error = float((torch.linalg.vector_norm(finite_diff-probe_jvp)
                               / torch.linalg.vector_norm(probe_jvp)).item())
            if forward_error > 1e-10 or jvp_error > 2e-4:
                raise ValueError(f'Teacher {seed}: recurrence/JVP validation failed')
            value = accumulated / xenergy
            gj += value / 5
            report = {'teacher_seed':seed, 'forward_max_absolute_error':forward_error,
                      'JVP_central_difference_relative_error':jvp_error,
                      'JVP_method':'analytic LSTM tangent recurrence, all 480 directions',
                      'finite_difference_role':'validation only', 'gram_trace':float(torch.trace(value).item()),
                      'dtype':'float64','input_normalization':True,'target_denormalization':True,
                      'Bplus_linear_term':True,'U_physical_metric':True,'trained':False,'frozen':True}
            reports.append(report)
            if progress:
                progress(report)
            del model, state, native, saved
    grams = {name:((value+value.T)/2).cpu().numpy() for name,value in
             (('Y',gy),('Q',gq),('J',gj))}
    for name, value in grams.items():
        smallest = np.linalg.eigvalsh(value)[0]
        if smallest < -1e-12*max(1., np.linalg.norm(value,2)):
            raise ValueError(f'Indefinite task Gram {name}')
    return grams, {'status':'PASS','teachers':reports,'full_Train_energy':xenergy,
                   'full_Train_M':1670,'all_task_weights':1.,'teacher_retraining':False}


class NormalizedPenaltyObjective:
    """Exact candidate-normalized V1 score; no denominator freezing."""
    def __init__(self, R, beta, counts, inverse_energy_factor, grams, torch, device,
                 lambda_D=1., eta=.05):
        self.torch = torch
        self.device = device
        make = lambda v: torch.as_tensor(v, dtype=torch.float64, device=device)
        # R_j[z;1] preserves ||h_j|| and beta_j.T R_j[z;1] is m_j c_j.T h_j.
        self.R = make(np.array(R, copy=True))
        self.beta = make(np.array(beta, copy=True))
        self.counts = make(np.array(counts, copy=True))
        self.inverse = make(inverse_energy_factor)
        self.grams = {k:make(v) for k,v in grams.items()}
        self.lambda_D, self.eta = float(lambda_D), float(eta)
        self.calls = 0
        self.last = None

    def __call__(self, x):
        t = self.torch
        w = t.tensor(x, dtype=t.float64, device=self.device, requires_grad=True)
        z = self.inverse @ w
        aug = t.cat((z, t.ones(1, dtype=t.float64, device=self.device)))
        mapped = t.matmul(self.R, aug)
        norm = t.linalg.vector_norm(mapped,dim=1)
        if bool(t.any(norm <= 1e-12*t.sqrt(self.counts)).item()):
            raise ValueError('Degenerate exact detection denominator; no epsilon substitution')
        signed_scores = (self.beta*mapped).sum(dim=1)/(t.sqrt(self.counts)*norm)
        LD = t.square(t.clamp(self.eta-signed_scores,min=0.)).sum()
        terms = {name:w @ value @ w for name,value in self.grams.items()}
        LE = .01*t.dot(w,w)
        value = sum(terms.values()) + LE + self.lambda_D*LD
        grad, = t.autograd.grad(value,w)
        self.calls += 1
        self.last = {k:float(v.detach().cpu()) for k,v in terms.items()}
        self.last.update(L_E=float(LE.detach().cpu()), L_D=float(LD.detach().cpu()),
                         total=float(value.detach().cpu()),
                         min_matched_score=float(signed_scores.min().detach().cpu()),
                         max_matched_score=float(signed_scores.max().detach().cpu()),
                         RMS_ratio=float(t.linalg.vector_norm(w).detach().cpu()))
        return float(value.detach().cpu()), grad.detach().cpu().numpy()


__all__ = ['sensor_dictionary','validate_sensor_map','task_grams','NormalizedPenaltyObjective']

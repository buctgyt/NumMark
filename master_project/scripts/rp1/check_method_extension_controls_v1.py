"""Post-run implementation controls, separate from benchmark/tuning data."""
import os
for k in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS'):os.environ[k]='1'
from pathlib import Path
import sys
import numpy as np
from scipy.signal import lombscargle
ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT/'src'))
from watermark.benchmark import method_extension as panel
from watermark.benchmark.coverage3_methods import Method
from watermark.benchmark.common import legacy,dump,sha256
from watermark.benchmark.datasets import Dataset

OUT=ROOT/'results/rp1_method_extension_v1'
CFG=ROOT/'configs/rp1/method_extension_v1/protocol.json'


def independent_psd(v,key,width):
    p=legacy('expanded_methods_v5').pkf_parameters(key,width)
    pairs=v.reshape(-1,2);bins,ix=np.unique(np.floor((pairs@p['px'])/width),return_inverse=True)
    means=np.bincount(ix,weights=pairs@p['py'])/np.bincount(ix)
    if len(bins)<3:return None
    return float(np.asarray(lombscargle((bins-bins.min())/p['resolution'],means,
        np.array([2*np.pi*p['theta']]),normalize=False,floating_mean=True)).item())


def main():
    cfg=panel.locked(CFG,OUT);synthetic=[];comparisons=[]
    for budget in [1,3]:
        key=bytes([budget])*32;pkf=legacy('expanded_methods_v5');g=pkf.pkf_parameters(key,32.)
        bins=np.arange(-2048,2048);rr=np.random.default_rng(7123)
        # Known projection coordinate with no periodic signal in orthogonal axis.
        base=(32*(bins+.37))[:,None]*g['px']+rr.normal(0,.03,(len(bins),1))*g['py']
        x=np.rint(base).reshape(1,-1);columns=np.arange(x.shape[1]).astype(str)
        data=Dataset(dict(id='PKF-implementation-control',domain='sst'),x,
            dict(row_ids=np.array(['control']),column_ids=columns),Path('synthetic'),'',{})
        p=dict(quantum=1.,budget_ticks=budget,bounds_ticks=[[-10**9,10**9]]*x.shape[1],
            amplitude_ticks=budget,width_ticks=32.)
        method=Method('PKF',p,data,8);proposal,side,_=method.embed(x,key,b'x'*8)
        entry=dict(coverage_quantum=1.,budget_ticks=budget,bounds_ticks=p['bounds_ticks'],
            columns=columns.tolist(),value_constraints={'*':{'integer':True}})
        saved,_=panel.project(x,proposal,entry)
        before=method.detect(x,key,side)['score'];after=method.detect(saved,key,side)['score']
        independent=independent_psd(saved,key,32.)
        assert after>before+100 and abs(saved-x).max()<=budget
        assert np.isclose(after,independent,rtol=1e-7,atol=1e-7)
        synthetic.append(dict(budget_ticks=budget,unmarked_native_psd=before,marked_native_psd=after,
            independent_scipy_psd=independent,max_abs_ticks=float(abs(saved-x).max()),periodic_signal_detected=True))
    for e in cfg['datasets']:
        point=next(p for p in e['methods'] if p['name']=='PKF')
        for rep in range(3):
            data,mask,sel,m,label,key,payload,root=panel.context(e,point,'validation',rep)
            folder=OUT/'validation'/e['id']/f'PKF_r{rep}';record=panel.read(folder/'record.json')
            saved=data.read_candidate(folder/('candidate'+data.suffix))[mask]
            q=m._packed(saved);scores=[]
            for _,indices in m.blocks:
                value=independent_psd(q.ravel()[indices].astype(float),key,m.p['width_ticks'])
                if value is not None:scores.append(value)
            independent=float(np.mean(scores)) if scores else 0.
            actual=record['positive']['score']
            assert np.isclose(actual,independent,rtol=1e-7,atol=1e-7),(e['id'],rep,actual,independent)
            comparisons.append(dict(dataset=e['id'],repeat=rep,native_score=actual,scipy_score=independent,
                absolute_difference=abs(actual-independent),blocks=len(scores),candidate_sha256=sha256(folder/('candidate'+data.suffix))))
    dump(OUT/'implementation_controls.json',dict(passed=True,
        scope='post-run implementation audit only; synthetic inputs are not scientific evidence or additional benchmark datasets',
        no_parameters_or_thresholds_changed=True,synthetic_known_signal=synthetic,
        independent_scipy_floating_mean_psd_all18_pkf_validation_artifacts=comparisons,
        no_general_pkf_failure_claim=True))
    print('PKF synthetic controls and independent SciPy PSD checks passed',flush=True)


if __name__=='__main__':main()

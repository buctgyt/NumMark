"""Reproducible diagnostics of third-party code and fractional boundary examples.
These are implementation evidence, not scientific failures of the published methods.
"""
import ast,importlib.util,tempfile,types
from pathlib import Path
import numpy as np
import pandas as pd
from prepare_daily_mhw_dhw_v1 import ROOT,sha,dump
OUT=ROOT/'results/rp1_remaining_source_diagnostics_v3'
SRC=ROOT/'results/rp1_research_expansion_v4/sources/b2mark/experiments/tracing_buyers/BER_and_false_positive/watermarking_schemes'
def load(name):
    source=(SRC/(name+'.py')).read_text();source=source.replace('from tqdm import tqdm\n','').replace('import matplotlib.pyplot as plt\n','')
    mod=types.ModuleType('thirdparty_'+name);exec(compile(source,str(SRC/(name+'.py')),'exec'),mod.__dict__);return mod

def run():
    OUT.mkdir(exist_ok=True);sc=load('SCPW');obj=sc.WatermarkEmbedding(sigma_r=1.,columns_of_interest=['X','Y']);encoding=[]
    for x in [-1.8,-.5,0.,.5,1.8]:
        z=obj.float_to_binary(x,precision=16);encoding.append(dict(value=x,encoded=z,is_binary=all(c in '01' for c in z)))
    assert not all(r['is_binary'] for r in encoding)
    # Exact distribution moments, not Monte Carlo noise: X sd2,Y sd3,corr .5.
    z=np.linspace(-1,1,1000);z=(z-z.mean())/z.std();q=z*z;q=(q-q.mean())/q.std();x=10+2*z;y=20+3*(.5*z+np.sqrt(.75)*q)
    obj.origin=pd.DataFrame(dict(X=x,Y=y));pars=obj.get_ri_params();cov=np.cov(x,y,bias=True)[0,1]
    actual_variance=pars['kx']**2*np.var(x)+pars['ky']**2*np.var(y)+2*pars['kx']*pars['ky']*cov+pars['k1']**2
    diagnostics=dict(negative_fraction_encoding=encoding,noise_variance=dict(requested=1.,actual_analytical=float(actual_variance),parameters=pars,covariance=float(cov)),
       scope='Third-party file only. Its get_ri_params overwrites covariance by correlation and uses correlation in cross term. This is not evidence that the original SCPW mathematics fails.')
    ga=load('GAHSW');methods={k:[n.name for n in cls.body if isinstance(n,(ast.FunctionDef,ast.AsyncFunctionDef))] for cls in ast.parse((SRC/'GAHSW.py').read_text()).body if isinstance(cls,ast.ClassDef) for k in [cls.name]}
    # Exercise actual third-party embedding/detection without altering its file.
    rng=np.random.default_rng(20261012);n=12000;df=pd.DataFrame(dict(Elevation=rng.uniform(1,1000,n),Aspect=rng.uniform(1,1000,n),Cover_Type=rng.integers(-180,3500,n)))
    with tempfile.TemporaryDirectory(prefix='rp1_gahsw_check_') as td:
        td=Path(td);df.to_csv(td/'original.csv',index=False);embed=ga.WatermarkEmbedding(watermark_information='10110010',original_file=str(td/'original.csv'));embed.load_dataset();embed.apply_watermark();embed.save_results(str(td/'marked.npy'));embed.origin.to_csv(td/'marked.csv',index=False)
        detect=ga.WatermarkDetection(watermark_information='10110010');bits=detect.run_detection(str(td/'marked.npy'),str(td/'marked.csv'))
        diagnostics['GAHSW_third_party_fixture']=dict(message='10110010',decoded=bits,exact=bits=='10110010',rms_native_units=float(np.sqrt(np.mean((embed.origin['Cover_Type']-df['Cover_Type'])**2))),methods=methods,
          omissions='No genetic search implementation or inverse restoration function in this third-party file. Successful fixture bits do not establish full GAHSW reproduction.',scope='Synthetic integer fixture, not OISST scientific evaluation.')
    cases=[]
    for r,pred,bit in [(75,0,1),(10,50,0),(25,50,0)]:
        rp=2*r-pred+bit;cases.append(dict(fraction=r,predictor=pred,bit=bit,expanded_fraction=rp,same_two_digit_range=0<=rp<100,zero_after_expansion=rp==0))
    diagnostics['Farfoura_fraction_examples']=dict(cases=cases,scope='Algebraic boundary examples, not an execution of the published algorithm. A bounded predictor, location map, or overflow representation must be explicitly specified as an adaptation; no original-paper failure claimed.')
    diagnostics['sources']={str(SRC/(n+'.py')):sha(SRC/(n+'.py')) for n in ['SCPW','GAHSW']};diagnostics['script_sha256']=sha(__file__);diagnostics['compatibility']='Unused tqdm/matplotlib imports removed in memory because optional packages absent; original source unmodified; no algorithm edits.'
    dump(OUT/'diagnostics.json',diagnostics);print('COMPLETE',diagnostics,flush=True)
if __name__=='__main__':run()

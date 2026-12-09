"""PKF identity check: author row projection vs local same-field row pairs.

This is a mechanism diagnostic, not a new baseline, calibration or robustness run.
Downloaded code is parsed; only reviewed numeric functions are executed with
plotting disabled. No attack curve, AUC or author reproduction claim is produced.
"""
from pathlib import Path
import ast,hashlib,json,sys
from collections import Counter
import numpy as np
import pandas as pd
ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT))
from scripts.rp1.expanded_methods_v5 import pkf_embed,pkf_score
from scripts.rp1.utility_framework_v1 import read,sha
OUT=ROOT/'reports/rp1_utility_framework_v1'
SRC=OUT/'pkf_source'

def load_functions(path,names,env):
 tree=ast.parse(path.read_text());nodes=[n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name in names]
 assert {n.name for n in nodes}==set(names)
 exec(compile(ast.Module(body=nodes,type_ignores=[]),str(path),'exec'),env)

def score(data,p):
 bins,inv=np.unique(np.floor((data@p['p_vec_x'])/p['bin_width']),return_inverse=True)
 y=np.bincount(inv,weights=data@p['p_vec_y'])/np.bincount(inv)
 t=bins/p['resolution'];t-=t.min()
 design=np.c_[np.ones(len(t)),np.sin(2*np.pi*p['theta']*t),np.cos(2*np.pi*p['theta']*t)]
 residual=y-design@np.linalg.lstsq(design,y,rcond=None)[0]
 return float(max(0,(np.sum((y-y.mean())**2)-np.sum(residual**2))/2))

def main():
 out=OUT/'pkf_probe';out.mkdir(exist_ok=True)
 source=read(SRC/'source.json')
 for path,h in source['files'].items():assert sha(SRC/path)==h
 r=read(ROOT/'results/rp1_recovery_evaluation_v1/uses/D24/QIM/record.json');ids=np.asarray(r['input_indices'])
 with np.load(ROOT/'data/derived/covertype_v1/D24/prepared.npz',allow_pickle=False) as z:x=z['values'][ids,:4].astype(float)
 env={'np':np,'pd':pd,'Counter':Counter,'plot_pie_chart':lambda *a:None,'ans_sine_signal':lambda *a:0.}
 load_functions(SRC/'core/embed_watermark.py',['calculate_average','embed_watermark'],env)
 load_functions(SRC/'utils/load_wm_params.py',['generate_e2','generate_basis'],env)
 _,basis=env['generate_basis'](x,env['generate_e2'](4))
 # Preserve author's parameter dictionary order (scalar key first); pandas treats
 # an array-first mixed dictionary as a nested table rather than object values.
 p=dict(key_id='mechanism-probe',ampt=.1,theta=23.,bin_width=1.,resolution=1000.,p_vec_x=basis[-1],p_vec_y=basis[-2])
 assert abs(p['p_vec_x']@p['p_vec_y'])<1e-12
 permutation=np.random.default_rng(20261103).permutation(len(x));inv=np.argsort(permutation)
 marked=env['embed_watermark'](x,p.copy(),str(out/'author_original_keys.csv'))
 permuted=env['embed_watermark'](x[permutation],p.copy(),str(out/'author_permuted_keys.csv'))[inv]
 # Exact same arithmetic without plotting/storage: independently check numeric identity.
 bins=np.floor((x@p['p_vec_x'])/p['bin_width'])
 expected=x+(.1*np.sin(2*np.pi*23*bins/1000))[:,None]*p['p_vec_y']
 assert np.allclose(marked,expected,atol=1e-12,rtol=0)
 # Local tabular PKF uses consecutive row pairs separately in each field.
 key=hashlib.sha256(b'utility-pkf-identity-20261103').digest();wm=x.copy();wm_perm=x.copy()
 for j in range(4):
  wm[:,j]=pkf_embed(x[:,j][None,:],key,.1,1.)[0].ravel()
  wm_perm[:,j]=pkf_embed(x[permutation,j][None,:],key,.1,1.)[0].ravel()[inv]
 local_score=lambda a:float(np.mean([pkf_score(a[:,j][None,:],key,1.)['score'] for j in range(4)]))
 result=dict(author_commit=source['commit'],data='Forest CoverType selected 512 rows; first four numeric fields',
  source_record='results/rp1_recovery_evaluation_v1/uses/D24/QIM/record.json',
  author_embedding_numeric_match=bool(np.allclose(marked,expected,atol=1e-12,rtol=0)),
  orthogonal_dot=float(p['p_vec_x']@p['p_vec_y']),
  author_reordered_embedding_max_difference=float(abs(marked-permuted).max()),
  author_projection_score_before_shuffle=score(marked,p),author_projection_score_after_shuffle=score(marked[permutation],p),
  local_reordered_embedding_max_difference=float(abs(wm-wm_perm).max()),
  local_pair_score_before_shuffle=local_score(wm),local_pair_score_after_shuffle=local_score(wm[permutation]),
  score_definition='floating-mean least-squares PSD; author final 1-FAP detector NOT run',
  baseline_identity='PKF-pair-adapted is different from author row-multifield PKF; do not inherit row-permutation robustness',
  limitations=['numeric mechanism probe, not calibrated author implementation',
   'first four fields, not paper information-gain selection; amplitude fixed for probe, not tuned',
   'author float outputs not rounded/clipped to integer fields; not a formal compatible CoverType result',
   'no AUC/BER/success claim; PSD from two different geometries must not be compared as method quality'],
  production_products_changed=0,new_baselines=0)
 assert result['author_reordered_embedding_max_difference']<1e-10
 (OUT/'pkf_identity_probe.json').write_text(json.dumps(result,ensure_ascii=False,indent=2)+'\n')
 print(json.dumps(result,ensure_ascii=False,indent=2))
if __name__=='__main__':main()

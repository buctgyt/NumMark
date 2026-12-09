"""Equation-level negative control, not a complete Kamran2013 reproduction."""
from pathlib import Path
import sys
import numpy as np
ROOT=Path(__file__).resolve().parents[2];sys.path[:0]=[str(ROOT),str(ROOT/'src')]
from scripts.rp1 import covertype_expansion_v1 as run

if __name__=='__main__':
    c=run.context('D24','validation');x=c['raw'][:,0];other=c['a']['values'][c['neg'],0]
    bits=np.resize(np.unpackbits(np.frombuffer(run.seed('kamran-equation-audit')[:8],np.uint8)),len(x))
    rho=np.where(bits==1,.003,-.003);delta=rho*x;marked=x+delta
    assert np.all(x>0) and np.all(other>0)
    outcomes=[]
    # Both corrections satisfy the paper's tau < minimum absolute delta.
    for tau in [0.,float(abs(delta).min()/2)]:
        for label,values in [('marked',marked),('unmarked',x),('different_data',other)]:
            recovered=(rho*values-tau>=0).astype(int)
            outcomes.append(dict(correction=tau,input=label,bit_match_fraction=float(np.mean(recovered==bits))))
    out=run.OUT/'mechanism_audit';out.mkdir(parents=True,exist_ok=True)
    np.savez_compressed(out/'kamran2013_equations.npz',indices=c['idx'],negative_indices=c['neg'],original=x,other=other,marked=marked,rho=rho,expected_bits=bits)
    run.write(out/'kamran2013.json',dict(status='equation_profile_fails_content_separation',dataset='D24',field='Elevation',rows=len(x),
        source='https://www.researchgate.net/publication/255723603_A_Robust_Distortion_Minimizing_Technique_for_Watermarking_Relational_Databases_Using_Once-for-All_Usability_Constraints',
        doi='10.1109/TKDE.2012.227',anchors='accepted-manuscript section4.4 equations15-18 and signed-rho paragraph; section4.4.1 theorem1',
        interpretation='The declared signed-rho equation profile reproduces the bit sign on different positive data. This is a negative-control finding, not a complete-system replication or a new formal baseline.',
        pending=['Resolve how signed per-bit rho is supplied without encoding the answer in credentials','Confirm exact multi-bit row/attribute mapping and constraint optimization in the final version'],
        outcomes=outcomes,code_sha256=run.sha(Path(__file__)),data_sha256=run.sha(run.cover.DATA/'prepared.npz'),artifact_sha256=run.sha(out/'kamran2013_equations.npz')))
    print(outcomes)

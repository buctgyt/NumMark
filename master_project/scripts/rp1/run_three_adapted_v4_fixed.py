"""Additive memory-layout correction for fractional restoration; v4 files preserved.
Run the original v4 runner with this documented numerical-equivalence patch.
"""
import argparse
import numpy as np
import run_three_adapted_v4 as r
_original_restore=r.impl.farfoura_restore

def restore_fraction(candidate,key,side,aux):
    # np.rint preserves Fortran layout; ravel() then copies instead of aliasing q.
    # Original v4 integer inverse is correct on C-contiguous arrays.
    return _original_restore(np.ascontiguousarray(candidate),key,side,aux)

r.impl.farfoura_restore=restore_fraction

def check():
    key=bytes(range(32));x=(np.arange(-500,515).reshape(29,35))*.009999999776482582
    p=dict(method='Farfoura-PEE-OISST-adapted',payload_bits=48,gamma=5);y,side,aux,diag=r.impl.embed(x,key,p,.009999999776482582,'layout_fixture')
    c=np.ascontiguousarray(y);f=np.asfortranarray(y);old_failed=not np.array_equal(_original_restore(f,key,side,aux),x)
    assert old_failed
    np.testing.assert_array_equal(restore_fraction(c,key,side,aux),x);np.testing.assert_array_equal(restore_fraction(f,key,side,aux),x)
    return dict(status='PASS',unpatched_fortran_layout_failure_reproduced=old_failed,both_layouts_exact_after_fix=True,changed_algorithm=False)

if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('cadence',choices=['daily','weekly']);ap.add_argument('stage',choices=['generate','detect','science','verify']);a=ap.parse_args();r.configure(a.cadence)
    record=r.OUT/'runtime_fix.json';evidence=dict(patch='Farfoura restore receives C-contiguous input; no equation/parameter/data-rule changes',patch_sha256=r.d.sha(__file__),base_implementation_sha256=r.d.sha(r.impl.__file__),verification=check())
    if record.exists():assert r.d.read(record)==evidence
    else:r.d.dump(record,evidence)
    getattr(r,a.stage)()

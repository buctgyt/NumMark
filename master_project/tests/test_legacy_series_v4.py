"""Integration checks for frozen historical raw-record task mappings."""
from pathlib import Path
import sys
import numpy as np
import pytest
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from scripts.rp1.prepare_legacy_series_v4 import load,evaluate

@pytest.mark.parametrize('did',['D09','D10'])
def test_physical_time_and_phase_isolation(did):
    folder=ROOT/'data/derived/legacy_uniform_v4'/did
    if not (folder/'prepared.npz').exists():pytest.skip('real dataset not prepared')
    a,_=load(str(folder));t=a['task_target_indices'];i=a['task_input_indices']
    assert len(set(zip(a['entity'],a['sample_index'])))==len(a['values'])
    assert np.array_equal(a['sample_index'][t,None]-a['sample_index'][i],np.broadcast_to(a['task_lags_hours'],i.shape))
    assert np.all(a['entity'][t,None]==a['entity'][i])
    assert np.all(a['split'][t,None]==a['split'][i])
    # Data really has gaps: positional adjacency would create invalid time links.
    assert any(np.any(np.diff(a['sample_index'][a['entity']==e])!=1) for e in np.unique(a['entity']))

@pytest.mark.parametrize('did',['D09','D10'])
def test_prediction_uses_mapped_observations_without_cross_phase_leakage(did):
    folder=ROOT/'data/derived/legacy_uniform_v4'/did
    if not (folder/'prepared.npz').exists():pytest.skip('real dataset not prepared')
    a,_=load(str(folder));baseline=evaluate(folder,phase='validation')['prediction']
    x=a['values'].copy();x[a['split']==2,0]+=1
    assert np.array_equal(evaluate(folder,x,phase='validation')['prediction'],baseline)
    t=a['task_target_indices'];m=a['split'][t]==3;first_input=a['task_input_indices'][m][0,0]
    x=a['values'].copy();x[first_input,0]+=1
    changed=evaluate(folder,x,phase='validation')['prediction']
    assert changed[0]!=baseline[0]
    # Candidate task inputs never overwrite the immutable reference labels.
    assert np.array_equal(a['target'],a['values'][:,0])

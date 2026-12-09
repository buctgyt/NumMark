"""Verify attack recipes, all saved bit decisions, and prespecified native replays."""
from pathlib import Path
import hashlib
import sys
import numpy as np
ROOT=Path(__file__).resolve().parents[2];sys.path[:0]=[str(ROOT),str(ROOT/'src')]
from scripts.rp1 import covertype_robustness_repeated_v2 as run
from scripts.rp1 import evaluation_revision_v1 as u

def main():
    protocol=run.lock();c=run.old.context(512);a=c['a'];recipe_checks=0;replays=0;task_checks=0;count=0
    for attack in run.old.ATTACKS:
        for level in run.old.LEVELS:
            masks=set()
            for t in range(run.REPEATS):
                z=run.mapping(attack,level,t)
                if attack=='multifaceted':
                    d,up,ins=run.old.MIX[level]
                    assert [len(z[k]) for k in ('deleted','updated','replaced')]==[int(512*p/100) for p in (d,up,ins)]
                else:
                    field={'delete':'deleted','update':'updated','replace':'replaced','zero':'zeroed'}[attack]
                    assert len(z[field])==int(512*level/100)
                assert len(z['keep'])==512-len(z['deleted'])
                assert len(np.unique(a['row_ids'][z['indices']]))==len(z['indices'])
                assert np.all(a['split'][z['donors']]==1)
                assert not set(a['group_ids'][c['idx']])&set(a['group_ids'][z['donors']])
                masks.add(hashlib.sha256(b''.join(z[k].tobytes() for k in ('deleted','updated','replaced','zeroed'))).hexdigest())
                recipe_checks+=1
            assert len(masks)==run.REPEATS,(attack,level)
    for name,jj in run.eligible().items():
        for j in jj:
            p=run.OUT/'execution'/name/f'r{j}.json';r=u.read(p);assert r['protocol_sha256']==u.sha(run.CFG)
            sp=ROOT/r['source_record'];sr=u.read(sp);assert u.sha(sp)==r['source_sha256']
            values=np.load(sp.parent/'candidate.npz',allow_pickle=False)['values'];side=u.read(sp.parent/'side.json')
            key=bytes.fromhex(sr['key_hex']);payload=bytes.fromhex(sr['payload_hex']);expected=np.unpackbits(np.frombuffer(payload,np.uint8))
            seen=set()
            for ob in r['observations']:
                token=(ob['attack'],ob['level'],ob['attack_seed']);assert token not in seen;seen.add(token)
                z=run.mapping(*token);marked=run.transform(values,z)
                assert hashlib.sha256(marked.tobytes()).hexdigest()==ob['candidate_sha256']
                assert ob['detected']==(ob['score']>=r['threshold'])
                if ob['bits'] is not None:
                    assert np.isclose(np.mean(np.asarray(ob['bits'])!=expected),ob['ber'])
                    assert np.array_equal(ob['bits'],expected)==ob['full_message']
                assert ob['clean_accepted']==(ob['clean_score']>=r['threshold'])
                assert ob['other_accepted']==(ob['other_score']>=r['threshold'])
                false=max([ob['wrong_key_marked'],ob['wrong_key_clean']]+([] if ob['wrong_message'] is None else [ob['wrong_message']]))
                assert ob['wrong_family_accepted']==(false>=r['threshold'])
                # Replay seed0 and seed29 for every supported method/credential/condition.
                if ob['attack_seed'] in (0,29):
                    m=run.old.instance(name,c,ids=a['row_ids'][z['indices']])
                    d=run.old.decode(m,c['x'],np.rint(marked/c['rep'].quantum),side,key,payload)
                    assert np.isclose(d['score'],ob['score'],rtol=0,atol=1e-12)
                    if ob['bits'] is not None:np.testing.assert_array_equal(d['bits'],ob['bits'])
                    clean=run.transform(c['represented'],z);badkey=run.seed(name,j,ob['attack_seed'],'wrong-key')
                    for field,v in [('wrong_key_marked',marked),('wrong_key_clean',clean)]:
                        d=run.old.decode(m,c['x'],np.rint(v/c['rep'].quantum),side,badkey,payload)
                        assert np.isclose(d['score'],ob[field],rtol=0,atol=1e-12)
                    replays+=3
                count+=1
            assert len(r['observations'])+sum(x['planned_repeats'] for x in r['unsupported'])==750
            for task in r['task_seed0']:
                z=run.mapping(task['attack'],task['level'],0);mark=run.transform(values,z);clean=run.transform(c['represented'],z)
                pp=[run.old.cover.predict(v,a['protected'][z['indices']],run.old.base.model()) for v in (mark,clean)]
                for field,pred in zip(('marked','clean'),pp):
                    accuracy=float(np.mean(pred.argmax(1)==a['target'][z['indices']]))
                    assert np.isclose(accuracy,task[field]['accuracy'],rtol=0,atol=1e-14)
                    task_checks+=1
        print('VERIFIED',name,flush=True)
    summary=u.read(run.OUT/'summary.json');assert count==summary['evaluated_observations']
    receipt=dict(passed=True,frozen_files=len(protocol['frozen_files']),unique_attack_recipes_checked=recipe_checks,
        observation_hashes_and_bit_decisions_checked=count,native_detection_replays=replays,
        task_accuracy_recomputations=task_checks,new_embeddings=0,
        verification_scope='all attack recipes/hash/bit decisions; seed0 and29 positive+wrong-key native decoders; all prespecified seed0 task accuracies',
        source_sha256=u.sha(__file__))
    u.write(run.OUT/'verification.json',receipt);print(receipt)

if __name__=='__main__':main()

#!/usr/bin/env python3
"""Calendar-complete generation controls; distinct from observational main23."""
import argparse
from pathlib import Path
import numpy as np
import generation_adapters_v14 as a
g=a.g;OUT=a.OUT


def initialize():
    path=OUT/'protocol.json'
    if path.exists():raise FileExistsError(path)
    files=[Path(__file__),Path(a.__file__),Path(__file__).with_name('latent_diffusion_v14.py'),g.core.REF/'original_packed.npy',g.core.REF/'dates.npy',g.core.REF/'mhw_climatology.npz',g.core.REF/'dhw_climatology.npz']
    g.dump(path,dict(created_utc=g.base.now(),scope='Independent complete-sequence generated data;not observational main23',
        data=dict(sites=a.site_ids(),site_selection='nearest median-coordinate point in each of four existing regions',dates=[str(a.DATES[0]),str(a.DATES[-1])],score_year=2025,score_days=365,preceding_days=84,following_days=31,rows=512),
        fitting='1982-2006 only;480day continuous residual windows every14days. Training-only seasonal mean;PCA16 and48conditional Gaussian clusters;2007-2010 diagnostic validation;no evaluation-based fitting.',
        methods=dict(MUSE='Fixed-column[84,266,448]Bernoulli hash,highest of2/4candidates,random ties;no repeated-column mask,duplicate tuples explicitly counted.',
            TableMark='16disjoint cluster pairs from minimal variance32of48clusters,keyed permutation;16buyer codebook with minimum Hamming distance3;integer squared-distance projection at fixed pair totals;gap1/2;initial histogram rounding retains at least1row per cluster. Conditional mixture+post-save reassignment replaces neural conditional diffusion;formal attack optimizer omitted.',
            TabWak='Self-cloning+keyed shuffling of Gaussian quantile labels;CUDA latent diffusion100steps,3000fixed training steps,one seed;linear PCA decoder/inverse replaces nonlinear AE/inversion optimization;no valid-bit enhancement in this variant.'),
        repeats=3,calibration_tables=20,threshold='MUSE/TabWak per-site max of20unmarked scores,nextafter;TableMark exact codeword plus all16registryclaims;no threshold optimized on test draws',
        controls='Unmarked same generator;wrong key/template;all registered buyers forTableMark. MUSE shares candidate pool;TableMark preserves cluster-specific RNG across histograms. Real2025and2007-2010references separate.',
        outcomes='Native readback/detection;continuous and event distribution differences;generator quality vs real references separately. No paired observation distortion budget and no global reconstruction claim.',
        quality_requirements='Finite int16 andphysical range recorded;seasonality,daily transitions,event distributions described. No invented universal generator usability standard.',
        sources=dict(MUSE='https://arxiv.org/html/2505.24267v1',TableMark='https://arxiv.org/html/2603.13722v1',TabWak='https://proceedings.iclr.cc/paper_files/paper/2025/file/67ea314d1df751bbf99ab664ae3049a5-Paper-Conference.pdf'),
        source_sha256={str(p.relative_to(g.ROOT)):g.sha(p) for p in files}))
    print('generation protocol frozen',flush=True)


def evaluate(method,site,setting,repeat,unmarked,marked,det,extra,save):
    folder=OUT/'runs'/method/f'site{site}'/setting/f'r{repeat:03d}';folder.mkdir(parents=True,exist_ok=True);m=a.model(site)
    np.savez_compressed(folder/'data.npz',unmarked=unmarked,marked=marked,**save)
    saved=np.load(folder/'data.npz');np.testing.assert_array_equal(saved['marked'],marked);np.testing.assert_array_equal(saved['unmarked'],unmarked)
    rows=[];raw=[]
    for name,q in [('generated_unmarked',unmarked),('generated_marked',marked)]:
        sci,member,dhw=a.science(q,m);quality=a.quality(q,m);rows.append(dict(method=method,site=site,cell=int(m['cell']),setting=setting,repeat=repeat,kind=name,**sci,**quality));raw.append((member,dhw))
    changes={k:None if rows[0][k] is None or rows[1][k] is None else rows[1][k]-rows[0][k] for k in rows[0] if k.startswith(('MHW_','DHW_'))}
    changes.update(paired_generated_difference_RMS_C=float(np.sqrt(np.mean(((marked.astype(float)-unmarked)*float(m['scale']))**2))),paired_row_identity='MUSE aligned candidate rows;TableMark shuffled independent synthetic rows;do not interpret as observed SST distortion')
    g.dump(folder/'science.json',dict(rows=rows,changes=changes));g.dump(folder/'detection.json',det)
    g.dump(folder/'metadata.json',dict(**extra,model_sha256=g.sha(OUT/'models'/f'site{site}'/'model.npz'),data_sha256=g.sha(folder/'data.npz'),method_scope='source-derived adaptation;not author-model reproduction',main23_member=False))
    print(method,site,setting,repeat,det,flush=True)


def run_muse():
    for site in range(4):
        m=a.model(site);cal=[]
        for i in range(20):
            key=a.secret(f'MUSE/cal/site{site}',i);q=a.draw(m,512,np.random.default_rng(140000+site*100+i));cal.append(float(a.muse_scores(q,key).mean()))
        threshold=float(np.nextafter(max(cal),np.inf));g.dump(OUT/f'calibration/MUSE/site{site}.json',dict(scores=cal,threshold=threshold))
        for candidates in (2,4):
            for i in range(3):
                folder=OUT/'runs/MUSE'/f'site{site}'/f'm{candidates}'/f'r{i:03d}'
                if (folder/'metadata.json').exists():continue
                key=a.secret(f'MUSE/test/site{site}',i);rng=np.random.default_rng(150000+site*100+i);pool=a.draw(m,512*candidates,rng).reshape(512,candidates,480)
                marked,chosen=a.muse(pool,key,np.random.default_rng(160000+site*100+i));unmarked=pool[:,0];wrong=a.secret(f'MUSE/wrong/site{site}',i)
                scores={name:float(a.muse_scores(q,k).mean()) for name,q,k in [('marked',marked,key),('unmarked',unmarked,key),('wrong_key',marked,wrong)]}
                det=dict(scores=scores,threshold=threshold,accepted={k:v>=threshold for k,v in scores.items()})
                evaluate('MUSE',site,f'm{candidates}',i,unmarked,marked,det,dict(candidate_count=candidates,key_sha256=g.base.arrhash(np.frombuffer(key,np.uint8)),duplicate_hash_tuples=512-len(np.unique(marked[:,[84,266,448]],axis=0))),dict(candidate_pool=pool,selected_indices=chosen))


def run_tablemark():
    for site in range(4):
        m=a.model(site);key=a.secret(f'TableMark/template/site{site}');pairs,codebook=a.template(m,key);initial=a.histogram(m['counts'],512)
        g.dump(OUT/f'calibration/TableMark/site{site}.json',dict(threshold='exact16bit codeword',registry_size=16,independent_registered_choices=16,arbitrary16bit_payload=False,pairs=pairs.tolist(),codebook=codebook.tolist(),original_histogram=initial.tolist(),minimum_distance=int(min(np.count_nonzero(x!=y) for i,x in enumerate(codebook) for y in codebook[i+1:]))))
        for gap in (1,2):
            for i in range(3):
                folder=OUT/'runs/TableMark'/f'site{site}'/f'gap{gap}'/f'r{i:03d}'
                if (folder/'metadata.json').exists():continue
                buyer=i+1;bits=codebook[buyer];desired=a.marked_histogram(initial,pairs,bits,gap)
                unmarked,up=a.conditional_table(m,initial,np.random.default_rng(170000+site*100+i));marked,mp=a.conditional_table(m,desired,np.random.default_rng(170000+site*100+i))
                decoded,actual=a.table_decode(marked,m,pairs);original,_=a.table_decode(unmarked,m,pairs);wp,_=a.template(m,a.secret(f'TableMark/wrong/site{site}',i));wrong,_=a.table_decode(marked,m,wp)
                np.testing.assert_array_equal(actual,desired)
                matches=lambda word:np.flatnonzero(np.all(codebook==word,axis=1)).tolist()
                det=dict(buyer=buyer,decoded_bits=decoded.tolist(),expected_bits=bits.tolist(),BER=float(np.mean(decoded!=bits)),accepted=dict(marked=bool(np.array_equal(decoded,bits)),unmarked=bool(np.array_equal(original,bits)),wrong_key=bool(np.array_equal(wrong,bits))),
                    unmarked_registry_matches=matches(original),wrong_template_registry_matches=matches(wrong),marked_registry_matches=matches(decoded))
                evaluate('TableMark',site,f'gap{gap}',i,unmarked,marked,det,dict(gap=gap,unmarked_proposals=up,marked_proposals=mp,registry_size=16,information_bits=16,registered_identity_bits=4,shared_template_secret=True,optimization='fixed-gap integer L2 projection,not formal attack-probability optimization'),dict(expected_histogram=desired,actual_histogram=actual,pairs=pairs,codebook=codebook))


def run_tabwak(device):
    import latent_diffusion_v14 as d
    net,alphas,device=d.load(device)
    for site in range(4):
        cal=[]
        for i in range(20):
            q,_=d.generate(site,512,np.random.default_rng(180000+site*100+i),net,alphas,device)
            recovered=d.recover(q,site,net,alphas,device);cal.append(float(d.tabwak_scores(recovered,a.secret(f'TabWak/cal/site{site}',i)).mean()))
        threshold=float(np.nextafter(max(cal),np.inf));g.dump(OUT/f'calibration/TabWak/site{site}.json',dict(scores=cal,threshold=threshold))
        for i in range(3):
            folder=OUT/'runs/TabWak'/f'site{site}'/'clone2'/f'r{i:03d}'
            if (folder/'metadata.json').exists():continue
            key=a.secret(f'TabWak/test/site{site}',i);wrong=a.secret(f'TabWak/wrong/site{site}',i)
            unmarked,original_noise=d.generate(site,512,np.random.default_rng(190000+site*100+i),net,alphas,device)
            marked,marked_noise=d.generate(site,512,np.random.default_rng(190000+site*100+i),net,alphas,device,key=key)
            zr=d.recover(marked,site,net,alphas,device);zo=d.recover(unmarked,site,net,alphas,device)
            scores=dict(marked=float(d.tabwak_scores(zr,key).mean()),unmarked=float(d.tabwak_scores(zo,key).mean()),wrong_key=float(d.tabwak_scores(zr,wrong).mean()))
            det=dict(scores=scores,threshold=threshold,accepted={k:v>=threshold for k,v in scores.items()},original_noise_recovery_RMS=float(np.sqrt(np.mean((zo-original_noise)**2))),marked_noise_recovery_RMS=float(np.sqrt(np.mean((zr-marked_noise)**2))))
            evaluate('TabWak',site,'clone2',i,unmarked,marked,det,dict(CUDA=True,checkpoint_sha256=g.sha(OUT/'diffusion/checkpoint.pt'),detector_inputs='native data,trained PCA/diffusion,key;no saved noise',decoder='linear PCA inverse,explicit adaptation',independent_message_choices='presence via shuffling key,not user bit payload'),dict(original_noise_for_audit_only=original_noise,marked_noise_for_audit_only=marked_noise))


def references():
    for site in range(4):
        m=a.model(site);cell=int(m['cell']);raw=g.load_state('daily_2025');start=np.flatnonzero(raw['dates']==a.DATES[0])[0];x=raw['full'][start:start+480,cell]
        np.testing.assert_array_equal(raw['dates'][start:start+480],a.DATES)
        q=a.native(x[None],float(m['scale']));s,_,_=a.science(q,m);g.dump(OUT/f'references/site{site}_real2025.json',dict(site=site,cell=cell,role='single real2025 sequence as diagnostic reference,not paired synthetic truth',**s,**a.quality(q,m)))


if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('stage',choices=['initialize','fit','muse','tablemark','tabwak','references']);ap.add_argument('--device',default='cuda:1');args=ap.parse_args()
    if args.stage=='initialize':initialize()
    elif args.stage=='fit':a.fit()
    elif args.stage=='muse':run_muse()
    elif args.stage=='tablemark':run_tablemark()
    elif args.stage=='tabwak':run_tabwak(args.device)
    else:references()

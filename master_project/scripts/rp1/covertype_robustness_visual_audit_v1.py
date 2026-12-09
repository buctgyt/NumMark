"""Read-only metric audit and separated plots; no embedding/detection reruns."""
from pathlib import Path
from collections import defaultdict
import csv
import hashlib
import json
import math
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages

ROOT=Path(__file__).resolve().parents[2]
SOURCE=ROOT/'reports/rp1_covertype_robustness_v1'
OUT=ROOT/'reports/rp1_covertype_robustness_visual_audit_v1'
ATTACKS=['delete','update','replace','zero','multifaceted']
LEVELS=[0,10,30,50,70,90]
COLORS=['#0072B2','#E69F00','#009E73','#D55E00','#CC79A7']

def read(p): return json.loads(p.read_text())
def sha(p): return hashlib.sha256(p.read_bytes()).hexdigest()
def csvwrite(p,rows):
    with p.open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)

def prepare():
    with (SOURCE/'attack_details.csv').open(encoding='utf-8-sig') as f: details=list(csv.DictReader(f))
    groups=defaultdict(list);files={str((SOURCE/'attack_details.csv').relative_to(ROOT)):sha(SOURCE/'attack_details.csv')}
    for row in details:
        p=ROOT/row['record'];r=read(p);files[str(p.relative_to(ROOT))]=sha(p)
        assert r['method']==row['method'] and r['attack']==row['attack'] and r['level']==int(row['level'])
        assert r['status']==row['status']
        if r['status']=='evaluated':
            v=r['validation'];positive=r['positive']
            assert bool(positive['score']>=v['threshold'])==v['positive_accepted']
            assert str(v['positive_accepted'])==row['positive_accepted']
            assert str(v['detection_checks_pass'])==row['detection_checks_pass']
            if 'bits' in positive:
                sr=read(ROOT/r['source_record']);expected=np.unpackbits(np.frombuffer(bytes.fromhex(sr['payload_hex']),np.uint8))
                assert np.isclose(np.mean(np.asarray(positive['bits'])!=expected),positive['message_ber'])
                assert bool(np.array_equal(positive['bits'],expected))==positive['payload_match']
        groups[(r['method'],r['attack'],r['level'])].append(r)
    assert len(details)==2106 and len(groups)==702
    with (SOURCE/'robustness_main_table.csv').open(encoding='utf-8-sig') as f: old=list(csv.DictReader(f))
    rows=[]
    for row in old:
        name,a,l=row['method'],row['attack'],int(row['level']);rr=groups[(name,a,l)]
        assert len(rr)==3
        good=[r for r in rr if r['status']=='evaluated'];vv=[r['validation'] for r in good]
        pp=[r['positive'] for r in good];ber=[p['message_ber'] for p in pp if p.get('message_ber') is not None]
        checks=sum(v['detection_checks_pass'] for v in vv)
        assert checks==int(row['detection_checks_pass'])
        assert sum(v['positive_accepted'] for v in vv)==int(row['positive_accepted'])
        if ber:assert np.isclose(np.mean(ber),float(row['message_ber_mean']))
        rows.append(dict(method=name,attack=a,level=l,support_rows=rr[0]['support_rows'],
            evaluated=len(good),unsupported=3-len(good),positive_count=sum(v['positive_accepted'] for v in vv) if good else None,
            joint_count=checks if good else None,
            full_message_count=sum(bool(p.get('payload_match')) for p in pp) if ber else None,
            message_ber_mean=float(np.mean(ber)) if ber else None,
            message_ber_min=float(min(ber)) if ber else None,message_ber_max=float(max(ber)) if ber else None,
            score_mean=float(np.mean([p['score'] for p in pp])) if pp else None,
            score_min=min(p['score'] for p in pp) if pp else None,score_max=max(p['score'] for p in pp) if pp else None,
            threshold=vv[0]['threshold'] if vv else None,
            wrong_family_count=sum(v['wrong_family_false_count'] for v in vv) if vv else None,
            tested_families=sum(v['wrong_family_count'] for v in vv),
            clean_accept_count=sum(v['unmarked_accepted'] for v in vv) if vv else None,
            other_accept_count=sum(v['other_data_accepted'] for v in vv) if vv else None))
    OUT.mkdir(parents=True,exist_ok=True);csvwrite(OUT/'separated_metrics.csv',rows)
    files[str((SOURCE/'robustness_main_table.csv').relative_to(ROOT))]=sha(SOURCE/'robustness_main_table.csv')
    return rows,files

def panels(rows,metric,stem,ylabel):
    names=list(dict.fromkeys(r['method'] for r in rows))
    if metric=='message_ber_mean':names=[n for n in names if any(r['method']==n and r[metric] is not None for r in rows)]
    with PdfPages(OUT/(stem+'.pdf')) as pdf:
        for page,start in enumerate(range(0,len(names),6),1):
            fig,axes=plt.subplots(3,2,figsize=(13,12),sharex=False,sharey=True)
            for ax,name in zip(axes.ravel(),names[start:start+6]):
                rr=[r for r in rows if r['method']==name];b=next(r for r in rr if r['attack']=='none')
                absent=[]
                for attack,color in zip(ATTACKS,COLORS):
                    ar=[b]+sorted([r for r in rr if r['attack']==attack],key=lambda r:r['level'])
                    vals=[r[metric] if r['evaluated']==3 and r[metric] is not None else np.nan for r in ar]
                    if all(not np.isfinite(v) for v in vals[1:]):absent.append(attack)
                    ax.plot(LEVELS,vals,'-o',color=color,label=attack,markersize=4,linewidth=1.3)
                    if metric=='message_ber_mean':
                        low=[r['message_ber_min'] if r['evaluated']==3 else np.nan for r in ar]
                        high=[r['message_ber_max'] if r['evaluated']==3 else np.nan for r in ar]
                        ax.fill_between(LEVELS,low,high,color=color,alpha=.07)
                ax.set_title(f"{name} | n={b['support_rows']}\nBaseline: positive {b['positive_count']}/3; all checks {b['joint_count']}/3",fontsize=10)
                if absent:ax.text(.02,.05,'Unsupported: '+', '.join(absent),transform=ax.transAxes,fontsize=8,color='#666666',wrap=True)
                ax.set_xticks(LEVELS);ax.grid(alpha=.2);ax.set_xlabel('Attack intensity label (%)')
                if metric=='positive_count':ax.set_yticks([0,1,2,3]);ax.set_ylim(-.1,3.2)
                else:ax.set_ylim(-.03,1.03)
                ax.set_ylabel(ylabel)
            for ax in axes.ravel()[len(names[start:start+6]):]:ax.set_visible(False)
            handles,labels=axes.ravel()[0].get_legend_handles_labels()
            fig.legend(handles,labels,ncol=5,loc='upper center',bbox_to_anchor=(.5,.965))
            fig.suptitle('Forest CoverType — '+ylabel+f' | page {page}',fontsize=14,y=.995)
            note=('Correct-key acceptance only; false acceptance is separate. Counts are not population detection rates.'
                  if metric=='positive_count' else 'Mean across 3 saved credentials; shaded range is min–max, NOT a confidence interval. Erasures count as errors.')
            fig.text(.5,.012,note,ha='center',fontsize=9)
            fig.tight_layout(rect=(0,.03,1,.94));pdf.savefig(fig)
            fig.savefig(OUT/f'{stem}_page{page}.png',dpi=150);plt.close(fig)

def negative_panels(rows):
    names=list(dict.fromkeys(r['method'] for r in rows))
    cmap=plt.get_cmap('YlOrRd').copy();cmap.set_bad('#dddddd')
    with PdfPages(OUT/'negative_checks.pdf') as pdf:
        for attack in ATTACKS:
            fig,axes=plt.subplots(1,3,figsize=(17,13))
            for ax,field,title,den in zip(axes,['wrong_family_count','clean_accept_count','other_accept_count'],
                ['Wrong-credential families accepted / 177','Clean controls accepted / 3','Other-content controls accepted / 3'],[177,3,3]):
                data=np.full((len(names),6),np.nan)
                for i,n in enumerate(names):
                    for j,l in enumerate(LEVELS):
                        r=next(r for r in rows if r['method']==n and r['attack']==('none' if l==0 else attack) and r['level']==l)
                        if r['evaluated']==3:data[i,j]=r[field]
                im=ax.imshow(np.ma.masked_invalid(data),aspect='auto',cmap=cmap,vmin=0,vmax=den)
                for i in range(len(names)):
                    for j in range(6):ax.text(j,i,'N/A' if np.isnan(data[i,j]) else str(int(data[i,j])),ha='center',va='center',fontsize=7,color='black')
                ax.set_xticks(range(6),LEVELS);ax.set_xlabel('Attack intensity label (%)')
                ax.set_yticks(range(len(names)),names if ax is axes[0] else ['']*len(names),fontsize=8)
                ax.set_title(title,fontsize=10);fig.colorbar(im,ax=ax,fraction=.03,pad=.02)
            fig.suptitle('Forest CoverType — '+attack+' — negative checks (lower is better)',fontsize=14)
            fig.text(.5,.015,'177 = 59 predefined families × 3 credentials on the same data; not independent datasets or a population FPR. Gray = unsupported.',ha='center',fontsize=9)
            fig.tight_layout(rect=(0,.035,1,.97));pdf.savefig(fig)
            if attack=='delete':fig.savefig(OUT/'negative_checks_delete.png',dpi=150)
            plt.close(fig)

def example(rows):
    selected={n:[next(r for r in rows if r['method']==n and r['attack']==('none' if l==0 else 'delete') and r['level']==l) for l in LEVELS] for n in ['AK','Gort2017-adapted']}
    fig,axes=plt.subplots(2,2,figsize=(12,8))
    for i,(name,rr) in enumerate(selected.items()):
        ax=axes[i,0]
        field='score_mean' if name=='AK' else 'message_ber_mean'
        ax.plot(LEVELS,[r[field] for r in rr],'-o',color='#0072B2')
        lo,hi=('score_min','score_max') if name=='AK' else ('message_ber_min','message_ber_max')
        ax.fill_between(LEVELS,[r[lo] for r in rr],[r[hi] for r in rr],alpha=.15,color='#0072B2')
        if name=='AK':ax.axhline(rr[0]['threshold'],color='#D55E00',ls='--',label='Fixed detection threshold');ax.legend()
        ax.set_title(name+(' — detection score decreases' if name=='AK' else ' — bit errors increase'))
        ax.set_ylabel('Native detection score' if name=='AK' else 'Information-bit error rate')
        ax=axes[i,1]
        ax.plot(LEVELS,[r['positive_count'] for r in rr],'-o',label='Correct-key detections',color='#0072B2')
        ax.plot(LEVELS,[r['joint_count'] for r in rr],'--s',label='Old plot: all checks jointly pass',color='#D55E00')
        ax.set_title(name+' — detection and joint checks differ');ax.set_ylabel('Count out of 3 saved credentials')
        ax.set_ylim(-.1,3.3);ax.set_yticks([0,1,2,3]);ax.legend(loc='lower left',fontsize=9)
    for ax in axes.ravel():ax.set_xticks(LEVELS);ax.set_xlabel('Records deleted (%)');ax.grid(alpha=.2)
    fig.suptitle('Why the previous robustness curves jump — unchanged experiment records',fontsize=14)
    fig.text(.5,.012,'Shading: observed min–max across 3 credentials. No smoothing, no new embedding, no recalibration.',ha='center',fontsize=9)
    fig.tight_layout(rect=(0,.035,1,.96));fig.savefig(OUT/'diagnosis.png',dpi=160);fig.savefig(OUT/'diagnosis.pdf');plt.close(fig)
    csvwrite(OUT/'deletion_examples.csv',[r for rr in selected.values() for r in rr])

def main():
    rows,files=prepare()
    panels(rows,'positive_count','correct_key_detection','Correct-key detections (count / 3)')
    panels(rows,'message_ber_mean','message_error','Information-bit error rate')
    negative_panels(rows);example(rows)
    for f,h in files.items():assert sha(ROOT/f)==h,f
    receipt=dict(status='VERIFIED_AGGREGATION',records_checked=2106,groups_checked=702,
        scope='CSV fields and plotted aggregates checked against saved native scores/bits/decisions; detector not rerun',
        source_files=files,source_files_unchanged=True,new_embeddings=0,new_detector_runs=0,
        script_sha256=sha(Path(__file__)),outputs={str(p.relative_to(ROOT)):sha(p) for p in OUT.iterdir() if p.is_file()})
    (OUT/'verification.json').write_text(json.dumps(receipt,ensure_ascii=False,indent=2)+'\n')
    print('VERIFIED_VISUALS',len(rows),'groups; no experiment changes')

if __name__=='__main__':main()

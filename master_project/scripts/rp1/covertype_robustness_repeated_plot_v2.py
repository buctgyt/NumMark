"""Survey-style attack panels; measured points only, no fitted smoothing."""
from pathlib import Path
import csv
import json
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
ROOT=Path(__file__).resolve().parents[2]
OUT=ROOT/'reports/rp1_covertype_robustness_repeated_v2'
CFG=ROOT/'configs/rp1/covertype_robustness_repeated_v2/protocol.json'
ATTACKS=['delete','update','replace','zero','multifaceted']
TITLES=['Delete records','Update numeric fields of records','Replace records','Zero numeric fields of records','Combined record attacks (Table 11)']
COLORS=['#0072B2','#D55E00','#009E73','#CC79A7','#E69F00','#56B4E9','#222222']
MARKERS=['o','s','^','v','D','P','x']

def main():
    cfg=json.loads(CFG.read_text());names=list(cfg['eligible'])
    with (OUT/'main_table.csv').open(encoding='utf-8-sig') as f:rows=list(csv.DictReader(f))
    baseline={}
    for name in names:
        rr=[json.loads((ROOT/'results/rp1_covertype_robustness_v1/execution'/name/'none/0'/f'r{j}'/'record.json').read_text()) for j in cfg['eligible'][name]]
        bers=[r['positive'].get('message_ber') for r in rr];bers=[x for x in bers if x is not None]
        baseline[name]=1-np.mean(bers) if bers else None
    for field,stem,ylabel in [('detection_rate','detection_curves','Correct-key detection (%)'),
                              ('ber_mean','bit_recovery_curves','Information bits recovered correctly (%)')]:
        with PdfPages(OUT/(stem+'.pdf')) as pdf:
            for page,start in enumerate(range(0,len(names),7),1):
                subset=names[start:start+7];fig,axes=plt.subplots(3,2,figsize=(13,13));legend_handles=[]
                for ax,attack,title in zip(axes.ravel(),ATTACKS,TITLES):
                    absent=[]
                    for name,color,marker in zip(subset,COLORS,MARKERS):
                        rr=sorted([r for r in rows if r['method']==name and r['attack']==attack],key=lambda r:int(r['level']))
                        if field=='ber_mean' and baseline[name] is None:continue
                        yy=[(float(r[field]) if field=='detection_rate' else 1-float(r[field]))*100
                            if r['status']=='evaluated' and r.get(field) not in ('',None) else np.nan for r in rr]
                        if not np.any(np.isfinite(yy)):absent.append(name)
                        initial=100 if field=='detection_rate' else 100*baseline[name]
                        line=ax.plot([0]+[int(r['level']) for r in rr],[initial]+yy,
                            '-'+marker,color=color,linewidth=1.2,markersize=4,label=f'{name} (K={len(cfg["eligible"][name])})')[0]
                        if attack==ATTACKS[0]:legend_handles.append(line)
                    ax.set_title(title,fontsize=10);ax.set_ylim(-3,103);ax.set_yticks([0,20,40,60,80,100]);ax.set_xticks([0,10,30,50,70,90])
                    ax.set_xlabel('Original records selected (%)');ax.set_ylabel(ylabel);ax.grid(alpha=.25)
                    if absent:ax.text(.02,.03,'Not supported:\n'+'\n'.join(absent),transform=ax.transAxes,fontsize=7,color='#555555')
                axes.ravel()[-1].axis('off');axes.ravel()[-1].legend(handles=legend_handles,loc='upper left',fontsize=10)
                axes.ravel()[-1].text(0,.38,'K = saved credentials passing baseline checks\n30 attack seeds per credential; masks shared\n512 input records; fixed keys and thresholds\n\nNo smoothing or monotonic adjustment\nAll methods remain in method_coverage.csv\nUncertainty intervals are in main_table.csv',fontsize=10,va='top')
                fig.suptitle('Forest CoverType — '+ylabel+f' — group {page}',fontsize=14)
                fig.text(.5,.015,'Conditional on qualified baseline configurations. Negative acceptance is reported separately. Lines connect measured intensities.',ha='center',fontsize=9)
                fig.tight_layout(rect=(0,.035,1,.97));pdf.savefig(fig);fig.savefig(OUT/f'{stem}_group{page}.png',dpi=160);plt.close(fig)
    # Individual curves retain uncertainty without overlapping14 sets of bands.
    with PdfPages(OUT/'detection_uncertainty.pdf') as pdf:
        for start in range(0,len(names),6):
            fig,axes=plt.subplots(3,2,figsize=(13,12))
            for ax,name in zip(axes.ravel(),names[start:start+6]):
                for attack,color in zip(ATTACKS,COLORS):
                    rr=sorted([r for r in rows if r['method']==name and r['attack']==attack],key=lambda r:int(r['level']))
                    x=[int(r['level']) for r in rr]
                    def get(field):return [float(r[field])*100 if r['status']=='evaluated' else np.nan for r in rr]
                    ax.plot(x,get('detection_rate'),'-o',label=attack,color=color,markersize=3)
                    ax.fill_between(x,get('conditional_ci95_low'),get('conditional_ci95_high'),color=color,alpha=.10)
                ax.set_title(name+f' | K={len(cfg["eligible"][name])}');ax.set_ylim(-3,103);ax.set_xticks([10,30,50,70,90]);ax.grid(alpha=.2)
                ax.set_xlabel('Original records selected (%)');ax.set_ylabel('Conditional detection (%)')
            for ax in axes.ravel()[len(names[start:start+6]):]:ax.axis('off')
            handles,labels=axes.ravel()[0].get_legend_handles_labels();fig.legend(handles,labels,ncol=5,loc='upper center')
            fig.text(.5,.015,'Pointwise95% bounds for mean conditional probability: per-credential exact intervals + Bonferroni; not simultaneous over intensities.',ha='center',fontsize=8)
            fig.tight_layout(rect=(0,.04,1,.94));pdf.savefig(fig);plt.close(fig)
    print('PLOTS_COMPLETE')

if __name__=='__main__':main()

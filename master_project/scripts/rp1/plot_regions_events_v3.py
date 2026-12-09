#!/usr/bin/env python3
"""Export static scientific figures for the regional/event comparison."""
import argparse,os,json
from pathlib import Path
from types import SimpleNamespace
os.environ.setdefault('MPLCONFIGDIR','/tmp/rp1_regions_matplotlib')
root=Path(__file__).resolve().parents[2]
read=lambda p:json.loads(Path(p).read_text())
registry=read(root/'configs/rp1/rp1_regions_events_registry_v3.json')
m=SimpleNamespace(OUT=root/'results/rp1_regions_events_v3',START=1253,STOP=1617,REGIONS=registry['regions'],read=read,points=lambda:registry['points'])
from datetime import date
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.dates as md
from matplotlib.colors import ListedColormap
from matplotlib.patches import Patch

def reference():
    ref=m.read(m.OUT/'Original_reference.json');dates=[date.fromisoformat(d) for d in ref['dates'][m.START:m.STOP]]
    labels={'nino34':'Nino3.4','nino12':'Nino1+2','nino4':'Nino4','wtio':'Western Indian','setio':'Southeastern Indian','tna':'Tropical North Atlantic','tsa':'Tropical South Atlantic'}
    fig,axes=plt.subplots(7,1,figsize=(11,11),sharex=True,layout='constrained')
    for ax,r in zip(axes,m.REGIONS):
        v=ref['regions'][r['id']];t=v['Original_event_metrics'];margin=np.array(t['rolling_anomaly_original'])-np.array(t['frozen_threshold'])
        ax.plot(dates,margin,lw=1.1,color='#276683');ax.axhline(0,color='#666666',lw=.6)
        ax.fill_between(dates,0,margin,where=margin>0,color='#df8753',alpha=.55)
        ax.set_ylabel('Margin (°C)');ax.set_title(f'{labels[r["id"]]}: {len(v["events"])} complete intervals',loc='left',fontsize=10)
        ax.grid(axis='x',alpha=.15)
    axes[-1].xaxis.set_major_locator(md.YearLocator());axes[-1].xaxis.set_major_formatter(md.DateFormatter('%Y'))
    fig.suptitle('Original: four-week regional anomaly minus its frozen seasonal threshold\n48 regional intervals, including 24 lasting at least four weeks; not 48 independent climate events',fontsize=11)
    for suffix in ['png','pdf']:fig.savefig(m.OUT/f'Original_regional_events.{suffix}',dpi=180)
    plt.close(fig)

def results():
    rows=m.read(m.OUT/'scientific_summary.json')['rows'];ps=m.points();regions=[r['id'] for r in m.REGIONS];lookup={(r['point_id'],r['region']):r for r in rows}
    a=np.zeros((len(ps),len(regions)),int)
    for i,p in enumerate(ps):
        for j,rid in enumerate(regions):
            r=lookup[p['point_id'],rid];a[i,j]=2 if not r['detectable'] or '证据不足' in r['statuses'].values() else int('不满足' in r['statuses'].values())
    fig,ax=plt.subplots(figsize=(9,14),layout='constrained');ax.imshow(a,aspect='auto',cmap=ListedColormap(['#d9e8d7','#e5a374','#c7c7c7']),vmin=0,vmax=2,interpolation='nearest')
    ax.set_xticks(range(7),regions,rotation=20);ax.set_yticks(range(len(ps)),[p['point_id']+' '+p['method'].replace('-OISST-adapted','') for p in ps],fontsize=8)
    for i,p in enumerate(ps):
        if i and ps[i-1]['method']!=p['method']:ax.axhline(i-.5,color='white',lw=2)
        for j,rid in enumerate(regions):
            r=lookup[p['point_id'],rid];flips=r['event']['label_disagreement_count']
            if flips:ax.text(j,i,str(flips),ha='center',va='center',fontsize=8)
            elif a[i,j]==1:ax.text(j,i,'S',ha='center',va='center',fontsize=8)
    ax.set_title('RP1: seven-region requirements at each detectable parameter point\nNumbers: changed event-label weeks; S: other requirement failed',fontsize=11)
    ax.legend(handles=[Patch(facecolor=c,label=l) for c,l in zip(['#d9e8d7','#e5a374','#c7c7c7'],['Pass in this study','At least one failure','Insufficient evidence'])],loc='upper center',bbox_to_anchor=(.5,-.04),ncol=3,fontsize=8)
    for suffix in ['png','pdf']:fig.savefig(m.OUT/f'parameter_region_results.{suffix}',dpi=180)
    plt.close(fig)

if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('stage',choices=['reference','results']);args=ap.parse_args();{'reference':reference,'results':results}[args.stage]()

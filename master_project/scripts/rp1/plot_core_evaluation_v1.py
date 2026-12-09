#!/usr/bin/env python3
"""Standalone scientific case plots using the existing downstream environment."""
import argparse
import csv
import json
import os
from pathlib import Path
import shutil
import sys


def main():
    parser=argparse.ArgumentParser();parser.add_argument('output',type=Path)
    out=parser.parse_args().output.resolve()
    cache=out/'plot_cache'
    if cache.exists():raise FileExistsError(cache)
    os.environ['MPLCONFIGDIR']=str(cache)
    import numpy as np
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    cases=json.loads((out/'cases/index.json').read_text())
    for c in cases:
        path=out/'cases'/f"{c['case_id']}.png"
        if path.exists():raise FileExistsError(path)
        with (out/'cases'/f"{c['case_id']}.csv").open() as f:series=list(csv.DictReader(f))
        dates=np.array([r['date'] for r in series],dtype='datetime64[D]');target=np.datetime64(c['date'])
        width=100 if c['kind']=='DHW_level_change' else 70
        keep=abs((dates-target).astype(int))<=width;ids=np.flatnonzero(keep);ds=dates[keep]
        fig,axes=plt.subplots(3,1,figsize=(10,7),sharex=True,layout='constrained')
        values=lambda k:np.array([float(series[i][k]) for i in ids])
        axes[0].plot(ds,values('original_C'),label='Original');axes[0].plot(ds,values('marked_C'),label='Watermarked',linestyle='--')
        threshold='MMM_C' if c['kind']=='DHW_level_change' else 'MHW_threshold_C'
        axes[0].plot(ds,values(threshold),label=threshold,linewidth=1);axes[0].set_ylabel('SST (C)');axes[0].legend()
        axes[1].plot(ds,values('delta_C'));axes[1].set_ylabel('SST change (C)')
        key='level' if c['kind']=='DHW_level_change' else 'MHW'
        axes[2].step(ds,values('original_'+key),where='mid',label='Original');axes[2].step(ds,values('marked_'+key),where='mid',label='Watermarked',linestyle='--');axes[2].set_ylabel(key);axes[2].legend()
        for ax in axes:ax.axvline(target,color='black',linewidth=.7);ax.grid(alpha=.2)
        fig.suptitle(c['case_id']+'; censored='+str(c['target_touches_censored_event']))
        fig.savefig(path,dpi=160);plt.close(fig)
    (out/'plot_environment.json').write_text(json.dumps(dict(python=sys.version,executable=sys.executable,numpy=np.__version__,matplotlib=matplotlib.__version__),indent=2)+'\n')
    shutil.rmtree(cache)

if __name__=='__main__':main()

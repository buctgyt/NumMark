"""Display or verify a numbered item in the D0135 publication proof."""
import csv
import html
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tempfile

P = Path(__file__).resolve().parents[1]
R = P.parents[1]
REV = R / 'papers/DSIT 2026-Peer Review Result-D135_revision'
FINAL = R / 'papers/final-revise/work/source'
OUT = Path(os.environ['NUMMARK_DEMO_OUTPUT'])
read = lambda path: json.loads(path.read_text())

def table3():
    key = 'htru'
    tex = (FINAL/'D0135_Final.tex').read_text()
    part = tex.split(r'\label{tab:'+key+'}',1)[1].split(r'\end{tabular}',1)[0]
    rows = []
    for line in part.splitlines():
        if ' & ' not in line: continue
        line = line.split(r'\\')[0]
        line = re.sub(r'~\\cite\{[^}]+\}', '', line)
        for tag in [r'\leavevmode',r'\rev',r'\textbf',r'\rm ']:
            line=line.replace(tag,'')
        line=line.replace(r'\Delta','Δ').replace('_',' ').replace('$','').replace('{','').replace('}','')
        rows.append([s.strip() for s in line.split('&')])
    assert len(rows)==17
    name='Table_III'
    pairs=REV/'03_experiments'
    subprocess.run([sys.executable,'-B',str(pairs/'verify.py')],check=True)
    with (pairs/'paired_results.csv').open() as f:
        attacks={r['method']:r for r in csv.DictReader(f)}
    joint={r['name']:r for r in read(P/'evidence/htru2_joint.json')}
    for row in rows[1:]:
        j=joint[row[0]]; a=attacks[j['method']]; L=int(a['bits'])
        u={v['family']:v for v in j['utility']}
        expected=[j['information_bits'],round(1000*j['nrmse'],3),round(float(a['original_four_family_mBER']),3),
                  float(a['noise_BER'])*L,float(a['deletion_BER'])*L,int(a['errors']),
                  round(u['HGB']['macro_f1_drop_pp'],3),*[u[k]['prediction_changed_count'] for k in ('LR','HGB','SVM')]]
        assert L==expected[0] and expected==list(map(float,row[1:])),row
        row[1:]=[str(expected[0]),f'{expected[1]:.3f}',f'{expected[2]:.3f}',*[str(int(v)) for v in expected[3:6]],f'{expected[6]:.3f}',*[str(v) for v in expected[7:]]]
    with (OUT/(name+'.csv')).open('w',encoding='utf-8-sig',newline='') as f: csv.writer(f).writerows(rows)
    h=''.join('<tr>'+''.join('<td>'+html.escape(v)+'</td>' for v in row)+'</tr>' for row in rows)
    note='NRMSE × 10³. Noise, Delete and Both count bit errors out of L. ΔF1 HGB is in percentage points. ΔLR, ΔHGB and ΔSVM count changed decisions out of 3,580.'
    (OUT/(name+'.html')).write_text('<meta charset=utf-8><style>body{font:16px sans-serif;margin:3em}table{border-collapse:collapse}td{padding:.6em;border-bottom:1px solid #ccc}tr:first-child{font-weight:bold}</style><h2>'+name.replace('_',' ')+'</h2><table>'+h+'</table><p>'+note+'</p>')
    print(f'{name} 已导出 {len(rows)-1} 行。', '已逐行核对全部数值。')

def figure(n):
    with tempfile.TemporaryDirectory(prefix='nummark-item-') as t:
        tmp=Path(t); d=tmp/'papers/dsit2026'; (d/'figures').mkdir(parents=True)
        def copy(src,dst):
            dst.parent.mkdir(parents=True,exist_ok=True);shutil.copyfile(src,dst)
        if n==2:
            script='plot_protection_composite.py';stem='benchmark_protection'
            for f in [script,'evidence/htru2_joint.json','evidence/mber_20261118/conditions.json','evidence/mber_20261118/summary.json']:copy(P/f,d/f)
            (d/'evidence/deletion_curves_20261118').mkdir()
            f='reports/rp1_htru2_deletion_extension_20261117_v1/plot_series.json';copy(R/f,tmp/f)
        if n==3:
            src=REV/'07_final_minor_revision/source';script='figure3.py';stem='utility_clean'
            for f in [script,'data/figure3_cells.csv']:copy(src/f,d/f)
            assert (src/'figures/utility_clean.pdf').read_bytes()==(FINAL/'figures/utility_clean.pdf').read_bytes()
        # Also export a preview and SVG of the same Figure object when the source writes only PDF.
        if n==3:
            driver=d/'export_formats.py'
            driver.write_text("""from matplotlib.figure import Figure
import runpy,sys
from pathlib import Path
save = Figure.savefig
def export(self, file, *args, **kwargs):
    save(self,file,*args,**kwargs)
    if Path(file).name=='utility_clean.pdf':
        for ext in ['.png','.svg']:
            save(self,Path(file).with_suffix(ext),dpi=300)
Figure.savefig=export
runpy.run_path(sys.argv[1],run_name='__main__')
""")
        argv=([str(driver)] if n==3 else [])+[str(d/script)]
        subprocess.run([sys.executable,'-B',*argv],env=dict(os.environ,MPLCONFIGDIR=str(tmp/'fonts')),check=True)
        if n==2:
            audit='evidence/deletion_curves_20261118/plot_audit.json'
            assert read(d/audit)==read(P/audit)
        if n<3:
            assert (P/'figures'/(stem+'.pdf')).read_bytes()==(FINAL/'figures'/(stem+'.pdf')).read_bytes()
        for ext in ['pdf','png','svg']:
            copy(d/'figures'/f'{stem}.{ext}',OUT/f'Figure_{n}.{ext}')
        # Preserve the two existing convenience links used in the demo handout.
        if n in (2,3):
            legacy='benchmark_protection' if n==2 else 'benchmark_utility_scenarios'
            for ext in ['pdf','png','svg']:
                copy(OUT/f'Figure_{n}.{ext}',P/'advisor_demo/figures'/f'{legacy}.{ext}')
        print(f'Figure {n} 已由原绘图脚本生成。')
if __name__=='__main__':
    arg=sys.argv[1]
    if arg=='figures':
        figure(2);figure(3)
    elif arg in ('fig2','fig3'):figure(int(arg[3:]))
    elif arg=='table3':table3()
    else:sys.exit('可用入口：fig2、fig3、figures、table3')

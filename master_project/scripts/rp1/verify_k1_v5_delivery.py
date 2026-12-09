"""Verify report tables, local links, membership and unchanged historical inputs."""
from pathlib import Path
import csv,hashlib,json,re,sys
import openpyxl
ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT/'scripts/rp1'))
from benchmark_contract_v1 import require_admission,existing_condition
OUT=ROOT/'reports/rp1_k1_extensions_20261115_v5'
read=lambda p:json.loads(Path(p).read_text())
checks=[]
def check(ok,label):
    if not ok:raise AssertionError(label)
    checks.append(label)


def verify():
    title='DryBean_HTRU2_八种水印用途实验结果'
    workbook=openpyxl.load_workbook(OUT/(title+'.xlsx'),read_only=True,data_only=True)
    for sheet in workbook:
        file=OUT/(sheet.title+'.csv')
        if not file.exists():continue
        with file.open(encoding='utf-8-sig') as f:csvrows=list(csv.reader(f))
        xlsxrows=[[str(v) if v is not None else '' for v in row] for row in sheet.iter_rows(values_only=True)]
        # Workbook generator may prepend formatted title/metadata; locate the header.
        indices=[i for i,row in enumerate(xlsxrows) if row[:len(csvrows[0])]==csvrows[0]]
        check(len(indices)==1,'unique header '+sheet.title)
        start=indices[0]
        values=[row[:len(csvrows[0])] for row in xlsxrows[start:start+len(csvrows)]]
        check(values==csvrows,'CSV/XLSX exact '+sheet.title)
        check(all(all(str(v).strip() for v in row) for row in csvrows),'no empty cells '+sheet.title)
    page=OUT/(title+'.html');text=page.read_text()
    for link in re.findall(r'href="([^"]+)"',text):
        if not link.startswith(('http','#')):check((page.parent/link).resolve().is_file(),'local link '+link)
    protected=read(ROOT/'reports/rp1_benchmark_policy_20261114/protected_sha256.json')
    for p,h in protected.items():check(hashlib.sha256((ROOT/p).read_bytes()).hexdigest()==h,'prior protected '+p)
    for folder in ['rp1_k1_extensions_20261115','rp1_k1_extensions_20261115_v5']:
        manifest=read(ROOT/'reports'/folder/'run_manifest.json')
        for p,h in manifest['input_sha256'].items():check(hashlib.sha256((ROOT/p).read_bytes()).hexdigest()==h,'frozen '+folder+' '+p)
    c=read(ROOT/'configs/rp1/k1_extensions_v5.json')
    for method in c['methods']:
        for d in c['datasets']:
            for s in c['stages']:
                require_admission(method,d,s)
                for a in c['budget_sd_fractions']:check(existing_condition(d,method,a,s)==OUT/f'{d}/{method}/a{a:g}/{s}','condition reuse '+str((d,method,a,s)))
    check(read(ROOT/'configs/rp1/k1_current_execution.json')['report']==str(page.relative_to(ROOT)),'current report pointer')
    claims=list((ROOT/'reports/rp1_execution_claims_v1').glob('*.json'))
    new=[read(p) for p in claims if read(p)['method'] in c['methods']]
    check(len(new)==48,'48 unique new claims')
    result=dict(status='passed',checks=len(checks),prior_protected_files=len(protected),new_claims=len(new),assertions=checks)
    (OUT/'delivery_verification.json').write_text(json.dumps(result,ensure_ascii=False,indent=2)+'\n')
    print({k:v for k,v in result.items() if k!='assertions'})

if __name__=='__main__':verify()

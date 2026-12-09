"""Acquire public primary evidence and extract local PDFs for this audit only."""
from pathlib import Path
import concurrent.futures as cf
import hashlib, json, sys, urllib.request
ROOT=Path(__file__).resolve().parents[2]
OUT=ROOT/'reports/rp1_zero_scope_v1/sources'
SKILL=Path('/home/gaoyutao/.codex/skills/academic-research-suite/ars/scripts')
sys.path.insert(0,str(SKILL))
import pdf_read_preflight as pre
from pypdf import PdfReader

URLS={
 'Zhao2024':'https://mdpi-res.com/d_attachment/electronics/electronics-13-00655/article_deploy/electronics-13-00655.pdf',
 'He2020':'https://d-nb.info/1211248216/34',
 'Darwish2019':'https://ijair.id/index.php/ijair/article/download/65/pdf',
 'Salim2020':'https://www.ijrte.org/wp-content/uploads/papers/v8i6/F6996038620.pdf',
 'AK2002':'https://www.vldb.org/conf/2002/S05P03.pdf',
 'HGW2019':'https://www.aimspress.com/aimspress-data/mbe/2019/5/PDF/mbe-16-05-200.pdf',
 'TabularMark':'https://haochengxia.com/publication/ccs24-TabularMark.pdf',
 'QIM2001':'https://dsp-group.mit.edu/wp-content/uploads/2024/11/QuantizationIndexMod.pdf',
 'SDHSW':'https://link.springer.com/content/pdf/10.1007/s10791-026-09981-3.pdf',
 'NSHGW':'https://journals.sagepub.com/doi/pdf/10.1177/1550147720921769',
 'Camara2014':'https://downloads.hindawi.com/journals/mpe/2014/697165.pdf',
 'B2Mark_README':'https://raw.githubusercontent.com/yihzheng258/B2Mark/main/README.md',
}

def write(p,x):
 p.parent.mkdir(parents=True,exist_ok=True);p.write_text(json.dumps(x,ensure_ascii=False,indent=2)+'\n')

def acquire(item):
 name,url=item; record=dict(id=name,url=url)
 try:
  req=urllib.request.Request(url,headers={'User-Agent':'Mozilla/5.0'})
  with urllib.request.urlopen(req,timeout=45) as f: data=f.read();record['resolved_url']=f.url
  pdf=data.startswith(b'%PDF');suffix='.pdf' if pdf else '.txt'
  p=OUT/(name+suffix);p.write_bytes(data)
  record.update(path=str(p.relative_to(ROOT)),sha256=hashlib.sha256(data).hexdigest(),pdf=pdf,status='retrieved')
 except Exception as e:record.update(status='unavailable',error=str(e))
 return record

def extract(p):
 slug=p.stem;dest=OUT/(slug+'.pages.json')
 check=pre.run_preflight(p);write(OUT/(slug+'.preflight.json'),check)
 reader=PdfReader(p);pages=[x.extract_text() or '' for x in reader.pages]
 write(dest,dict(path=str(p.relative_to(ROOT)),sha256=hashlib.sha256(p.read_bytes()).hexdigest(),pages=pages,preflight=check))
 (OUT/(slug+'.extracted.txt')).write_text('\n\f\n'.join(f'PDF_PAGE {i+1}\n{x}' for i,x in enumerate(pages)))
 return dict(path=str(p.relative_to(ROOT)),pages=len(pages),text=str(dest.relative_to(ROOT)),preflight=check.get('verdict'))

def main():
 OUT.mkdir(parents=True,exist_ok=True)
 with cf.ThreadPoolExecutor(max_workers=6) as pool:
  downloads=list(pool.map(acquire,URLS.items()))
 write(OUT/'downloads.json',downloads)
 local=list((ROOT/'baselines_paper').glob('*.pdf'))+list(OUT.glob('*.pdf'))
 extracted=[]
 for p in local:
  try:extracted.append(extract(p))
  except Exception as e:extracted.append(dict(path=str(p.relative_to(ROOT)),error=str(e)))
 write(OUT/'extractions.json',extracted)
 print(json.dumps(dict(downloads=downloads,extracted=len(extracted)),ensure_ascii=False))

if __name__=='__main__':main()

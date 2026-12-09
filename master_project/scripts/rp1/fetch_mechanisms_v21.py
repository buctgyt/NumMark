from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import hashlib,json,requests
base=Path("results/rp1_full_task_extension_v21/sources");base.mkdir(parents=True,exist_ok=True)
sources={
"S05_ICPR2016":"https://projet.liris.cnrs.fr/imagine/pub/proceedings/ICPR-2016/media/files/1109.pdf",
"N06_FFADEW_primary":"https://onlinelibrary.wiley.com/doi/10.1155/2017/1387375",
"N06_original":"https://www.sciencedirect.com/science/article/abs/pii/S0164121213001428",
"N06_author_thesis_lead":"https://faculty.pieas.edu.pk/asifullah/documents/asifullah-khan-cv.pdf",
"S05_dblp_leads":"https://dblp.org/pid/120/9013.html",
"S08_primary_record":"https://iris.polito.it/handle/11583/1413857",
"S08_author_cv":"https://clem.dii.unisi.it/~vipp/website_resources/cv_bios/CV_Mauro_Barni_english%20complete.pdf",
"S08_siena_search":"https://usiena-air.unisi.it/simple-search?query=Minimum-impact-on-classifier"
}
def fetch(item):
 k,u=item
 try:
  r=requests.get(u,timeout=35);pdf=r.content.startswith(b"%PDF")
  p=base/(k+(".pdf" if pdf else ".html"));p.write_bytes(r.content)
  return dict(id=k,url=u,status=r.status_code,final_url=r.url,pdf=pdf,bytes=len(r.content),path=str(p),sha256=hashlib.sha256(r.content).hexdigest())
 except Exception as e:return dict(id=k,url=u,error=str(e))
rows=list(ThreadPoolExecutor(max_workers=5).map(fetch,sources.items()))
(base/"retrieval.json").write_text(json.dumps(rows,indent=2))
for row in rows:print({k:v for k,v in row.items() if k not in ("sha256",)},flush=True)

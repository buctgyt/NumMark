"""Package the built React UI and evidence into an offline, single-file preview."""
import base64
import hashlib
import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
APP = ROOT / 'apps/watermark-console'
OUT = ROOT / 'reports/system_maintenance/console_prototype_v1'

def main():
    template = (APP/'dist/index.html').read_text()
    scripts = re.findall(r'<script[^>]+src="([^"]+)"[^>]*></script>', template)
    styles = re.findall(r'<link[^>]+href="([^"]+\.css)"[^>]*>', template)
    if len(scripts)!=1 or len(styles)!=1:
        raise RuntimeError('Recheck asset bundling before packaging this build')
    js=(APP/'dist'/scripts[0].lstrip('/')).read_text().replace('</script','<\\/script')
    css=(APP/'dist'/styles[0].lstrip('/')).read_text()
    evidence=(APP/'public/data/evidence.json').read_text().replace('<','\\u003c')
    license_text=(APP/'vendor/fastapi-template-LICENSE').read_text()
    metadata=json.loads((APP/'vendor/template-source.json').read_text())
    svg=(APP/'public/favicon.svg').read_text()
    icon='data:image/svg+xml;base64,'+base64.b64encode(svg.encode()).decode()
    html='<!doctype html><html lang="zh-CN"><head><meta charset="UTF-8"><meta name="viewport" content="width=device-width,initial-scale=1.0"><title>DataMark · 三个核心页面原型</title>'
    html+=f'<link rel="icon" href="{icon}"><style>{css}</style></head><body><div id="root"></div>'
    html+=f'<script type="application/json" id="datamark-evidence">{evidence}</script><script type="module">{js}</script>'
    html+='<!-- Base UI components: '+metadata['repository']+' @ '+metadata['commit']+'\n'+license_text.replace('--','—')+' -->\n</body></html>'
    OUT.mkdir(parents=True,exist_ok=True)
    dest=OUT/'DataMark_三个核心页面原型.html'
    dest.write_text(html)
    manifest={'artifact':str(dest.relative_to(ROOT)),'sha256':hashlib.sha256(dest.read_bytes()).hexdigest(),'template':metadata,'experimentsRun':0,'evidenceFiles':json.loads(evidence)['sources']}
    (OUT/'delivery-manifest.json').write_text(json.dumps(manifest,ensure_ascii=False,indent=2)+'\n')
    print(dest)
if __name__=='__main__':
    main()

#!/usr/bin/env python3
"""Full user-size CSV batch acceptance. Run against isolated storage only."""
import argparse
import json
import time
from http.client import HTTPConnection
from pathlib import Path
from urllib.parse import urlsplit, urlencode
from urllib.request import urlopen, Request


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('csv',type=Path,help='Headered full forest CSV')
    parser.add_argument('--research',action='store_true',help='Two repeats, noise sigma 2 and rounding step 4')
    parser.add_argument('--base',default='http://127.0.0.1:8766')
    parser.add_argument('--output',type=Path,default=Path('reports/system_maintenance/web_batch_v08/full-forest.json'))
    args=parser.parse_args()
    def api(route,body=None):
        request=Request(args.base+route,data=json.dumps(body).encode() if body is not None else None,
                        headers={'Content-Type':'application/json'})
        with urlopen(request,timeout=120) as response:return json.load(response)
    parsed=urlsplit(args.base)
    client=HTTPConnection(parsed.hostname,parsed.port,timeout=180)
    client.putrequest('POST','/api/datasets?'+urlencode({'filename':'full_forest_batch_acceptance.csv','header':'yes'}))
    client.putheader('Content-Length',str(args.csv.stat().st_size));client.putheader('Content-Type','text/csv');client.endheaders()
    with args.csv.open('rb') as f:
        for block in iter(lambda:f.read(1024*1024),b''):client.send(block)
    response=client.getresponse();assert response.status==202,response.status
    info=json.load(response);client.close()
    deadline=time.monotonic()+600
    while info['status'] in ('queued','parsing'):
        assert time.monotonic()<deadline,'Import timeout'
        time.sleep(0.5);info=api('/api/datasets/'+info['id'])
    assert info['status']=='ready' and info['rows']==581012,info.get('error')
    print('Full CSV parsed: 581012 rows, 55 columns',flush=True)
    features=[f['name'] for f in info['fields'] if f['name']!='Cover_Type']
    c={'dataset_id':info['id'],'column':'Elevation','strength':1,'method':'QIM','message':'森林批量中文水印',
       'repetition':3,'preserve_integer':True,'label_column':'Cover_Type','id_column':None,
       'protected_columns':[f['name'] for f in info['fields'] if f['binary']], 'bounds':[None,None],
       'task':{'id':'numeric_ridge_holdout','label':'Cover_Type','features':features,'seed':42,'test_fraction':0.2}}
    request={'configuration':c,'qim_strengths':[1,4],'include_lsb':True}
    if args.research:request['research']={'repeats':2,'seed':2026,'noise':[2],'rounding':[4]}
    b=api('/api/batches',request)
    previous=None
    while b['status'] in ('queued','running'):
        assert time.monotonic()<deadline,'Batch timeout'
        time.sleep(0.5);b=api('/api/batches/'+b['id'])
        progress=[r['status'] for r in b['variants']]
        if progress!=previous:print(progress,flush=True);previous=progress
    assert b['status']=='completed',b['error']
    assert len({r['model_sha256'] for r in b['variants']})==1
    assert len({r['scoring_rows_targets_clean_predictions_sha256'] for r in b['variants']})==1
    assert all(r['paired_verified'] and r['detection']['payload_ber']==0 for r in b['variants'])
    assert all(r['distortion']['protected_columns_unchanged'] for r in b['variants'])
    if args.research:
        assert b['research']['evaluation_count']==18
        assert all(c['status']=='completed' for r in b['variants'] for c in r['conditions'])
        assert all(g['statistics']['payload_ber']['n']==2 for g in b['aggregate'])
        assert len({r['key_id'] for r in b['variants']})==6
    args.output.parent.mkdir(parents=True,exist_ok=True);args.output.write_text(json.dumps(b,ensure_ascii=False,indent=2)+'\n')
    print(json.dumps({'status':'passed','batch_id':b['id'],'rows':info['rows'],'test_rows':b['baseline']['binding']['evaluation_rows'],'variants':len(b['variants']),'wall_seconds':b['wall_seconds']}),flush=True)


if __name__=='__main__':main()

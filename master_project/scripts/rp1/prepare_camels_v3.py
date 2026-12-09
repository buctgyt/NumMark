"""Official CAMELS-US v1.2 daily numerical records and causal fixed-model task."""
from pathlib import Path
import argparse, hashlib, io, json, struct, time, urllib.request, zipfile, zlib
from concurrent.futures import ThreadPoolExecutor
import numpy as np
ROOT=Path(__file__).resolve().parents[2]
RAW=ROOT/'data/raw/scientific_expansion_v3/camels'
OUT=ROOT/'results/rp1_scientific_expansion_v3/camels'
DERIVED=ROOT/'data/derived/scientific_expansion_v3/D19'
URL='https://zenodo.org/records/15529996/files/basin_timeseries_v1p2_metForcing_obsFlow.zip?download=1'
SIZE=3406626583
PHASES=('train','development','calibration','validation')
FIELDS=['prcp_mm_day','srad_W_m2','tmax_degC','tmin_degC','vp_Pa','streamflow_mm_day']
def sha(p): return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def dump(p,o):
    Path(p).parent.mkdir(parents=True,exist_ok=True)
    Path(p).write_text(json.dumps(o,indent=2,ensure_ascii=False,allow_nan=False)+'\n')
def fetch_range(start,end):
    cache=RAW/'ranges'/f'{start}_{end}.bin';cache.parent.mkdir(parents=True,exist_ok=True)
    if cache.exists() and cache.stat().st_size==end-start+1:return cache.read_bytes()
    for attempt in range(6):
        try:
            req=urllib.request.Request(URL+f'&range={start}-{end}',headers={'Range':f'bytes={start}-{end}'})
            with urllib.request.urlopen(req,timeout=120) as r:
                if r.status!=206:raise ValueError(f'Expected HTTP206 got {r.status}')
                data=r.read()
                if len(data)!=end-start+1:raise ValueError('Range size mismatch')
            cache.write_bytes(data);return data
        except Exception:
            if attempt==5:raise
            time.sleep(min(30,3*(attempt+1)))
class RemoteZip(io.RawIOBase):
    def __init__(self):self.pos=0
    def seekable(self):return True
    def readable(self):return True
    def tell(self):return self.pos
    def seek(self,off,whence=0):
        self.pos=off if whence==0 else self.pos+off if whence==1 else SIZE+off
        return self.pos
    def read(self,n=-1):
        n=min(SIZE-self.pos,n if n>=0 else SIZE-self.pos)
        if n<=0:return b''
        d=fetch_range(self.pos,self.pos+n-1);self.pos+=len(d);return d
def acquire():
    RAW.mkdir(parents=True,exist_ok=True)
    with zipfile.ZipFile(RemoteZip()) as z:
        infos=z.infolist();dump(RAW/'zip_directory.json',[{'name':i.filename,'size':i.file_size,'compressed_size':i.compress_size,'crc32':i.CRC,'offset':i.header_offset} for i in infos])
        forcing={}
        for i in infos:
            p=Path(i.filename)
            if '/basin_mean_forcing/daymet/' in i.filename.lower() and 'forcing' in p.name and p.suffix=='.txt':
                forcing.setdefault(p.parent.name,[]).append((p.name.split('_')[0],i))
        if not forcing:raise RuntimeError('No daymet records found')
        selected=[]
        for huc,items in sorted(forcing.items()):
            station,fi=min(items)
            flows=[i for i in infos if Path(i.filename).name.startswith(station+'_') and 'streamflow' in i.filename.lower() and i.filename.endswith('.txt')]
            if len(flows)!=1:raise RuntimeError((station,flows))
            selected.append({'huc02':huc,'station_id':station,'forcing':fi.filename,'streamflow':flows[0].filename})
        extra=[i.filename for i in infos if not i.is_dir() and ('readme' in i.filename.lower() or 'basin_metadata' in i.filename.lower()) and i.file_size<1000000]
        names=[r[k] for r in selected for k in ('forcing','streamflow')]+extra;info_map={i.filename:i for i in infos}
    def download(name):
        i=info_map[name];dest=RAW/'members'/name;dest.parent.mkdir(parents=True,exist_ok=True)
        if not dest.exists():
            start=i.header_offset;raw=fetch_range(start,min(SIZE-1,start+30+len(name.encode())+len(i.extra)+i.compress_size+1024-1))
            header=struct.unpack('<4s5H3I2H',raw[:30]);namelen,extralen=header[-2:]
            body=raw[30+namelen+extralen:30+namelen+extralen+i.compress_size]
            data=zlib.decompress(body,-15) if i.compress_type==8 else body if i.compress_type==0 else None
            if data is None:raise ValueError(i.compress_type)
            assert len(data)==i.file_size and (zlib.crc32(data)&0xffffffff)==i.CRC
            dest.write_bytes(data)
        assert dest.stat().st_size==i.file_size and (zlib.crc32(dest.read_bytes())&0xffffffff)==i.CRC
        return {'member':name,'size':dest.stat().st_size,'sha256':sha(dest),'zip_crc32':i.CRC,'zip_header_offset':i.header_offset}
    with ThreadPoolExecutor(max_workers=4) as pool:records=list(pool.map(download,names))
    manifest={'dataset_id':'D19','name':'CAMELS-US','version':'1.2','source_page':'https://zenodo.org/records/15529996','doi':'10.5065/D6MW2F4D','download_url':URL,'archive_bytes':SIZE,'publisher_archive_md5':'8e9a466710e8270b58f01d332a87184f','integrity':'Partial official ZIP member extraction: local member SHA256 and ZIP CRC checked; full-archive MD5 published but not locally checked','selection':'lexicographically smallest station ID in each available Daymet HUC02 directory; fixed before quality/model inspection','selected_basins':selected,'members':records,'license':'Official record marks dataset Open; no explicit named license in rendered license field. Retain source attribution; no blanket redistribution license claim.'}
    dump(RAW/'source_manifest.json',manifest);print('ACQUIRED',len(selected),'basins',flush=True);return manifest
def metrics(y,p,basins):
    err=p-y;den=np.sum((y-y.mean())**2);per={}
    for b in np.unique(basins):
        m=basins==b;d=np.sum((y[m]-y[m].mean())**2)
        per[str(b)]={'n':int(m.sum()),'rmse_mm_day':float(np.sqrt(np.mean(err[m]**2))),'nse':float(1-np.sum(err[m]**2)/d) if d>0 else None}
    nses=[v['nse'] for v in per.values() if v['nse'] is not None]
    return {'n':len(y),'rmse':float(np.sqrt(np.mean(err**2))),'rmse_mm_day':float(np.sqrt(np.mean(err**2))),'mae_mm_day':float(np.mean(abs(err))),'nse_pooled':float(1-np.sum(err**2)/den),'median_basin_nse':float(np.median(nses)),'per_basin':per}
def features(x):
    return np.concatenate([x[:,-1,:],x[:,-7:,:].mean(1),x.mean(1),x.std(1),x[:,:,5],x[:,-7:,:].max(1)],axis=1)
def predict(x,model):
    f=features(x);z=np.c_[np.ones(len(f)),(f-model['mean'])/model['scale']]
    return np.maximum(z@model['weights'],0.)
def constraints(x):
    return {'nonnegative_violations':int((x[...,[0,1,4,5]]<0).sum()),'tmin_above_tmax':int((x[...,3]>x[...,2]).sum()),'finite':bool(np.isfinite(x).all())}
def evaluate(dataset_dir=DERIVED,candidate_values=None,phase='validation'):
    directory=Path(dataset_dir)
    with np.load(directory/'prepared.npz',allow_pickle=False) as f:a=dict(f)
    with np.load(directory/'model.npz',allow_pickle=False) as f:model=dict(f)
    x=a['values'] if candidate_values is None else np.asarray(candidate_values)
    if x.shape!=a['values'].shape or not np.isfinite(x).all():raise ValueError('Candidate shape or finite check failed')
    mask=(a['split']==PHASES.index(phase)) & a['eligible'];p=predict(x[mask],model)
    return {'prediction':p,'metrics':metrics(a['target'][mask],p,a['basin_id'][mask]),'task_constraints':constraints(x[mask]),'row_ids':a['row_ids'][mask]}
def prepare():
    manifest=json.loads((RAW/'source_manifest.json').read_text()) if (RAW/'source_manifest.json').exists() else acquire()
    values=[];targets=[];splits=[];basins=[];origins=[];ids=[];quality=[]
    for r in manifest['selected_basins']:
        station=r['station_id'];fp=RAW/'members'/r['forcing'];qp=RAW/'members'/r['streamflow'];lines=fp.read_text().splitlines();area=float(lines[2])
        forcing=np.loadtxt(fp,skiprows=4);flow=np.loadtxt(qp,dtype=str)
        def dates(v,offset=0):return np.array([f'{int(a):04d}-{int(b):02d}-{int(c):02d}' for a,b,c in v[:,offset:offset+3]],dtype='datetime64[D]')
        fd=dates(forcing);qd=dates(flow,1);lookup={d:q for d,q in zip(qd,flow[:,4].astype(float))}
        # The forcing header stores area in m2 (not km2); cfs -> mm/day.
        q=np.array([lookup.get(d,np.nan) for d in fd])*0.028316846592*86400*1000/area
        x=np.c_[forcing[:,[5,6,8,9,10]],q];valid=np.isfinite(x).all(1)&(x[:,[0,1,4,5]]>=0).all(1)&(x[:,3]<=x[:,2])
        phase=np.select([fd<np.datetime64('2000-01-01'),fd<np.datetime64('2005-01-01'),fd<np.datetime64('2010-01-01')],[0,1,2],default=3)
        kept=[0,0,0,0];rejected=[0,0,0,0]
        for k in range(4):
            ix=np.flatnonzero(phase==k)
            for start in range(int(ix[0]),int(ix[-1])-31,33):
                window=np.arange(start,start+33)
                if not np.all(phase[window]==k):continue
                if not valid[window].all() or not np.all(np.diff(fd[window]).astype(int)==1):rejected[k]+=1;continue
                values.append(x[start:start+32]);targets.append(q[start+32]);splits.append(k);basins.append(station);origins.append(str(fd[start+31]));ids.append(f'{station}/{fd[start]}/{fd[start+32]}');kept[k]+=1
        flags,flag_counts=np.unique(flow[:,5],return_counts=True)
        quality.append({'station_id':station,'huc02':r['huc02'],'area_m2':area,'area_km2':area/1e6,'forcing_header':lines[3],'streamflow_flags':dict(zip(flags,[int(v) for v in flag_counts])),'daily_rows':len(x),'invalid_daily_rows':int((~valid).sum()),'kept_windows':dict(zip(PHASES,kept)),'excluded_windows':dict(zip(PHASES,rejected))})
    a={'values':np.asarray(values,dtype=np.float64),'target':np.array(targets),'split':np.array(splits,dtype=np.int8),'basin_id':np.array(basins),'timestamp':np.array(origins,dtype='datetime64[D]'),'row_ids':np.array(ids),'field_names':np.array(FIELDS),'eligible':np.ones(len(values),bool)}
    train=a['split']==0;f=features(a['values'][train]);y=a['target'][train];mean=f.mean(0);scale=f.std(0);scale[scale<1e-12]=1;z=np.c_[np.ones(len(f)),(f-mean)/scale];pen=np.eye(z.shape[1])*10.;pen[0,0]=0
    model={'mean':mean,'scale':scale,'weights':np.linalg.solve(z.T@z+pen,z.T@y),'constant':np.array(y.mean())}
    DERIVED.mkdir(parents=True,exist_ok=True);OUT.mkdir(parents=True,exist_ok=True);np.savez_compressed(DERIVED/'prepared.npz',**a);np.savez_compressed(DERIVED/'model.npz',**model)
    results={}
    for k,p in enumerate(PHASES):
        mask=a['split']==k;xx=a['values'][mask];yy=a['target'][mask];bb=a['basin_id'][mask]
        results[p]={'fixed_model':metrics(yy,predict(xx,model),bb),'persistence':metrics(yy,xx[:,-1,5],bb),'train_constant':metrics(yy,np.full(len(yy),float(model['constant'])),bb),'constraints':constraints(xx)}
    metadata={'dataset_id':'D19','name':'camels_us','source':manifest,'shape':list(a['values'].shape),'dtype':str(a['values'].dtype),'fields':FIELDS,'units':['mm/day','W/m2','degC','degC','Pa','mm/day'],'sample_interval_seconds':86400,'sequence_length':32,'protected':['basin_id','timestamp','target','split','row_ids'],'nonnegative_fields':[FIELDS[i] for i in (0,1,4,5)],'integer_fields':[],'constraints':{'lower':[0,0,None,None,0,0],'tmin_le_tmax':True},'task':'next-day observed streamflow (mm/day) from preceding32days numerical meteorology and observed history; fixed clean-trained Ridge','model':{'algorithm':'standardized Ridge alpha10 with nonnegative output clipping','fit':'train only','features':'lastday,last7mean/max,32daymean/std,32flowlags','hyperparameters':'fixed before data/model inspection; no test tuning','validation_scope':'known selected basins, later dates; not unseen-basin generalization'},'split':{'train':'1980-1999','development':'2000-2004','calibration':'2005-2009','validation':'2010-2014','isolation':'strict chronological intervals; each32day input+1day target disjoint from every other window; same basin may occur in all phases'},'quality':quality,'limitations':['One first-ID basin per HUC02 is deterministic coverage subset, not full671-basin benchmark.','Only valid33day blocks retained; no imputation; missingness exclusions reported.','Nonoverlapping evaluation origins sample events and cannot estimate full daily event recall.','Fixed-model sensitivity evaluation, not SOTA rainfall-runoff forecasting.','Persistence includes observed flow history; not ungauged-basin forecasting.'],'files':{'prepared.npz':sha(DERIVED/'prepared.npz'),'model.npz':sha(DERIVED/'model.npz')}}
    metadata.update(task_kind='regression',rcv_reference_field='tmin_degC',rcv_target_field='tmax_degC',source_area_unit='m2',streamflow_conversion='cfs * 0.028316846592 * 86400 * 1000 / area_m2',streamflow_quality_policy='Exclude missing, nonfinite or negative values; preserve other source QC categories and record their distributions; no performance-based station substitution')
    metadata['constraints'].update(lower_bounds={FIELDS[i]:0. for i in (0,1,4,5)},integer_columns=[])
    dump(DERIVED/'metadata.json',metadata);dump(OUT/'baseline.json',results);dump(OUT/'precheck.json',{'quality':quality,'split_counts':{p:int((a['split']==i).sum()) for i,p in enumerate(PHASES)},'all_finite':bool(np.isfinite(a['values']).all()),'unique_row_ids':len(np.unique(a['row_ids']))==len(a['row_ids'])})
    val=results['validation'];report=f'''# CAMELS-US D19 预检与固定任务基线

官方 CAMELS-US v1.2；按每个 HUC02 区域最小站点 ID 预选 {len(quality)} 个流域。输入 {a['values'].shape}，32日连续数值窗口预测下一日观测流量。

训练1980—1999，开发2000—2004，校准2005—2009，验证2010—2014。每个输入窗口及下一日目标均与其他样本不重叠；同一流域跨时间复用，仅支持已观测流域的后续时间结论。

验证样本 {val['fixed_model']['n']}；Ridge RMSE {val['fixed_model']['rmse']:.6f} mm/day；持续性基线 RMSE {val['persistence']['rmse']:.6f} mm/day；训练均值基线 {val['train_constant']['rmse']:.6f} mm/day。Ridge流域中位 NSE {val['fixed_model']['median_basin_nse']:.6f}，持续性中位NSE {val['persistence']['median_basin_nse']:.6f}。Ridge整体RMSE略低，但流域中位NSE及MAE劣于持续性；不宣称模型全面更优。保留全部预选流域，不按结果筛选。预选18流域中07290650在验证期没有有效完整窗口，因此验证实际覆盖17流域。

原始流量由 cfs 按流域面积换算为 mm/day。单位、选择规则、原始成员 SHA256/ZIP CRC、缺失排除数见 metadata.json/source_manifest.json。32日不重叠窗口不覆盖所有事件，不提供完整日尺度洪水事件召回结论。

来源：https://zenodo.org/records/15529996；https://hess.copernicus.org/articles/19/209/2015/。
'''
    (OUT/'report.md').write_text(report);print(json.dumps({'shape':list(a['values'].shape),'validation':val},ensure_ascii=False),flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--download-only',action='store_true');args=p.parse_args();acquire() if args.download_only else prepare()

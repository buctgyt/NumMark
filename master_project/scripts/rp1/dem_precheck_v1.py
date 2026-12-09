"""Acquire one public numerical HGT sample and check readiness; no watermarking."""
from pathlib import Path
import gzip,hashlib,json,sys,urllib.request,time
import numpy as np
ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT))
from scripts.rp1 import evaluation_revision_v1 as u
RAW=ROOT/'data/raw/dem_precheck_v1';OUT=ROOT/'results/rp1_use_depth_v1/dem'
REPORT=ROOT/'reports/rp1_use_depth_v1'
URL='https://s3.amazonaws.com/elevation-tiles-prod/skadi/N40/N40W106.hgt.gz'

def acquire(url,path):
    if path.exists():return
    req=urllib.request.Request(url,headers={'User-Agent':'RP1 numerical data research precheck'})
    with urllib.request.urlopen(req,timeout=60) as r:
        data=r.read(40*1024*1024+1);assert len(data)<=40*1024*1024
        headers=dict(r.headers)
    path.write_bytes(data);u.write(path.with_suffix(path.suffix+'.download.json'),dict(url=url,headers=headers,sha256=u.sha(path)))

def main():
    RAW.mkdir(parents=True,exist_ok=True);OUT.mkdir(parents=True,exist_ok=True);REPORT.mkdir(parents=True,exist_ok=True)
    docs={n:'https://raw.githubusercontent.com/tilezen/joerd/master/docs/'+n+'.md' for n in ('formats','attribution','data-sources')}
    failures=[]
    for n,url in docs.items():
        try:acquire(url,RAW/(n+'.md'))
        except Exception as e:failures.append(dict(source=url,error=str(e)))
    try:acquire(URL,RAW/'N40W106.hgt.gz')
    except Exception as e:
        u.write(REPORT/'dem_precheck.json',dict(status='download_blocked',error=str(e),url=URL,new_embeddings=0,docs_failures=failures));return
    body=gzip.decompress((RAW/'N40W106.hgt.gz').read_bytes());n=int(np.sqrt(len(body)//2));assert n*n*2==len(body) and n in (1201,3601)
    z=np.frombuffer(body,dtype='>i2').reshape(n,n);size=256;start=(n-size)//2;crop=z[start:start+size,start:start+size].astype(float)
    lat=41-np.arange(start,start+size)/(n-1);lon=-106+np.arange(start,start+size)/(n-1)
    valid=crop!=-32768;assert valid.all(),'Fixed central256 crop contains missing elevation; no outcome-based crop search'
    # WGS84 ellipsoid local tangent distances; angular spacing is not constant30m.
    phi=np.deg2rad(lat);a=6378137.;e2=6.69437999014e-3;dtheta=np.deg2rad(1/(n-1))
    M=a*(1-e2)/(1-e2*np.sin(phi)**2)**1.5;N=a/np.sqrt(1-e2*np.sin(phi)**2)
    dx=N*np.cos(phi)*dtheta;dy=M*dtheta
    gx=(crop[1:-1,2:]-crop[1:-1,:-2])/(2*dx[1:-1,None]);gy=(crop[:-2,1:-1]-crop[2:,1:-1])/(2*dy[1:-1,None])
    slope=np.rad2deg(np.arctan(np.hypot(gx,gy)));aspect=np.mod(np.rad2deg(np.arctan2(-gx,-gy)),360);flat=np.hypot(gx,gy)==0;aspect[flat]=np.nan
    np.savez_compressed(OUT/'sample.npz',elevation_m=crop,latitude=lat,longitude=lon,valid=valid,slope_degrees=slope,aspect_degrees=aspect,dx_m=dx,dy_m=dy)
    result=dict(status='sample_ready_with_provenance_limits',source='Mapzen/Tilezen Terrain Tiles Skadi multi-source elevation',url=URL,
        registry='https://registry.opendata.aws/terrain-tiles/',source_documentation=docs,tile='N40W106',tile_shape=[n,n],
        encoding='gzip; row-major big-endian signed int16 elevation metres; north-to-south rows',horizontal='WGS84 geographic lat/lon1degree tile',
        angular_spacing_arcsec=3600/(n-1),crop_offset=[start,start],crop_shape=list(crop.shape),crop_selection='fixed geometric centre, before values inspected',
        missing_value=-32768,missing_tile_cells=int((z==-32768).sum()),missing_crop_cells=int((~valid).sum()),
        elevation_range_m=[float(crop.min()),float(crop.max())],grid_dx_m_range=[float(dx.min()),float(dx.max())],grid_dy_m_range=[float(dy.min()),float(dy.max())],
        slope_degrees_quantiles=np.quantile(slope,[0,.5,.95,1]).tolist(),aspect_undefined_flat_cells=int(flat.sum()),
        quality='gzip CRC verified by decompression; dimensions/endianness/finite crop checked; SHA256 is local integrity, no publisher checksum identity',
        slope_definition='interior central differences using WGS84 local spacing; no slope/aspect on outer border; flat aspect undefined',
        vertical_datum='provider formats.md explicitly declares WGS84/EGM96 geoid; not independently surveyed or validated per contributing source; do not label multi-source product pure SRTM',
        attribution='Mapzen Terrain Tiles; preserve provider attribution.md and data-sources.md; no claim of one blanket source license',
        formal_gates=['preserve provider WGS84/EGM96 reference and mixed-source provenance; identify specific contributors only if making source-specific claims','freeze integer1m representation and disturbance budget','freeze numerical terrain task and independent spatial split before embedding'],
        proposed_tasks=['slope changes on common interior cells','circular aspect differences excluding flat cells; near-flat sensitivity separately'],
        not_evaluated=['watermark embedding/detection','DEM-DCT original5m China source reproduction','flow routing/accumulation requiring sink/edge protocol'],
        dataset_count_increment=0,new_embeddings=0,source_sha256=u.sha(RAW/'N40W106.hgt.gz'),sample_sha256=u.sha(OUT/'sample.npz'),docs_failures=failures)
    u.write(REPORT/'dem_precheck.json',result);print(json.dumps(result,ensure_ascii=False),flush=True)
if __name__=='__main__':main()

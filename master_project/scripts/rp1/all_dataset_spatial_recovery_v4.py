"""ST-Mark coordinate-unit correction: real geographic coordinates to local metre units.
Original stable-point/geometric-hash/QIM algorithm, original 64-bit payload.
"""
from pathlib import Path
import sys,json,numpy as np
ROOT=Path(__file__).resolve().parents[2];sys.path[:0]=[str(ROOT),str(ROOT/'src')]
from scripts.rp1 import all_dataset_recovery_refinement_v2 as v2
v1,audit=v2.v1,v2.audit
original=v2.make

def make(row,phase,spec):
    c,o=v2.context(row,phase);o=v2.core(o)
    # Coordinates are declared lon/lat degrees for OISST/ERA5/DEM; never infer
    # positions from numeric data values. Use a fixed spherical equirectangular
    # projection; constant rotation/scale from public coordinates, no labels/key.
    if row['dataset'] not in ('D04','D18','D25'):raise ValueError('Not a registered geographic coordinate source')
    coords=np.asarray(o.coords,float);center=coords.mean(0);latitude=np.deg2rad(center[1]);scale=6371008.8*np.pi/180
    o.coords=(coords-center)*np.array([scale*np.cos(latitude),scale])
    o.p=dict(o.p,coordinate_representation='local_equirectangular_metres',sphere_radius_m=6371008.8,coordinate_origin_degrees=center.tolist(),geometric_coordinate_rounding_m=.01)
    o.capability=dict(o.capability,implementation='same spatial hash and QIM; coordinate rounding now in metres rather than degrees')
    return c,o

def work(row):
    root=v1.output(row);base=audit.read(root/'summary.json')
    if base['status']=='zero_ber':return base
    dest=root/'spatial_v4';v2.make=make;spec=dict(mode='native_preserve',coordinates='local_metres')
    r=v2.evaluate(row,'development',0,spec,dest/'development');checks=[]
    if v1.qualified(r):checks=[v2.evaluate(row,'validation',i,spec,dest/'validation'/f'r{i}') for i in range(3)]
    result=dict(dataset=row['dataset'],method=row['method'],status='zero_ber' if checks and all(v1.qualified(x) for x in checks) else 'unresolved',configuration_source='spatial_coordinate_v4',selected_spec=spec,development=[dict(record=str((dest/'development/record.json').relative_to(ROOT)),ber=r.get('decoded',{}).get('ber'),field_constraints_pass=r.get('field_constraints_pass'),error=r.get('error'))],checks=checks,source_row=row)
    audit.write(dest/'summary.json',result)
    if result['status']=='zero_ber':audit.write(root/'summary.json',result)
    return result

if __name__=='__main__':
    for row in v1.b.rows():
        if row['method']=='ST-Mark' and row['dataset'] in ('D04','D18','D25'):
            r=work(row);print(row['dataset'],r['status'],r['development'],flush=True)

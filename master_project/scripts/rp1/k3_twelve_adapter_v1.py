"""Twelve fixed profiles on genuine sensor-by-week observations."""
import numpy as np
import mhw_nine_adapter_v1 as nine
import task_supplement_adapter_v1 as three
METHODS=three.METHODS+nine.METHODS

def params(method,x,sd,mask,alpha,week_indices):
 assert np.all(np.diff(week_indices)==1) and len(week_indices)==x.shape[1]
 p=three.params(x,sd,mask,alpha) if method in three.METHODS else nine.params(method,alpha,[int(week_indices[0])]*len(x))
 p.update(domain='weekly SST reconstruction observations; fixed sensor rows, original consecutive week columns',time_unit='one real 7-day week',signed_temperatures=True,physical_projection=False)
 return p

def encode(method,x,sd,mask,key,payload,p):
 return (three if method in three.METHODS else nine).encode(method,x,sd,mask,key,payload,p)

def extract(method,x,sd,mask,key,p,side):
 if method in three.METHODS:return {'bits':three.extract(method,x,sd,mask,key,p,side).tolist()}
 return nine.extract(method,x,sd,mask,key,p,side)

def field(method):return nine.field(method)
def payload_for(method,payload):return nine.payload_for(method,payload)

"""Fixed marine-temperature adaptations; no positivity filter or post clipping."""
import numpy as np
import forecast_five_adapter_v1 as five
import forecast_four_adapter_v1 as four
METHODS=five.METHODS+four.METHODS

def params(method,alpha,offsets):
 p=(five if method in five.METHODS else four).parameters(method,alpha,offsets)
 p.update(domain='daily SST; each row a fixed ocean grid, columns consecutive dates',signed_temperatures=True,physical_projection=False)
 if method=='Shehab':p['field_bounds']='unbounded during native search; delivered SST physical range checked before utility'
 return p

def encode(method,x,sd,mask,key,payload,p):
 if method!='Shehab':return (five if method in five.METHODS else four).encode(method,x,sd,mask,key,payload,p)
 # Same fixed native search as forecast; signed SST must not inherit demand's zero lower bound.
 chosen=five.shehab_selection(mask,key,p);nt=x.shape[1];names=five.ids(chosen,nt,p)
 obj=five.ConfigurableShehab(names,np.ones(1),np.full(1,-np.inf),np.full(1,np.inf),fraction=p['alpha'],alpha=p['shehab']['sigmoid_alpha'],partitions=128,max_sweeps=64,max_rows=len(names))
 changed,ss,diag=obj.embed((x/sd[:,None]).ravel()[chosen,None],key,payload)
 y=x.copy();y.ravel()[chosen]=changed[:,0]*sd[chosen//nt]
 diag.update(candidate_cells=int(mask.sum()),selected_cells=len(chosen),conversion='none',signed_input=True)
 return y,x.copy(),{'method':method,'shape':list(x.shape),'native':ss},diag

def extract(method,x,sd,mask,key,p,side):
 if method in four.METHODS:return four.extract(method,x,sd,mask,key,p,side)
 # Bounds affect embedding only; five's detect uses only received values and saved native side.
 return {'bits':five.extract(method,x,sd,mask,key,p,side).tolist()}
def payload_for(method,payload):return four.message_for(method,payload)
def field(method):return 'paper_bits' if method in ('Hu2009','Zhou2007','Sardroudi2010') else 'bits'

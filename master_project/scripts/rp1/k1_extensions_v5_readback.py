"""Independent received-data decoder used only for saved-artifact verification."""
import hashlib,json
import numpy as np


def ordered_hash(*parts):
    stream=bytearray()
    for value in parts:
        b=value if isinstance(value,bytes) else str(value).encode()
        stream.extend(len(b).to_bytes(8,'big'));stream.extend(b)
    return int.from_bytes(hashlib.sha256(stream).digest(),'big')


def json_digest(key,*parts):
    return hashlib.sha256(key+json.dumps(parts,separators=(',',':'),ensure_ascii=False).encode()).digest()


def decode(method,a,ids,key,side,scale):
    votes=np.zeros((64,2),int);n,p=a.shape;selected=0
    if method.startswith('Zhang'):
        for i,rid in enumerate(ids):
            h=ordered_hash(key,rid);group=h%128
            if group>=64:continue
            for v in a[i]:
                if abs(int(v))>=1000:
                    votes[group,int(v)&1]+=1;selected+=1
    elif method.startswith('Gort'):
        for i,rid in enumerate(ids):
            root=json_digest(key,'record',str(rid))
            for value in a[i]:
                v=abs(int(value));length=v.bit_length()
                if length<=6:continue
                high=v>>(length-3)
                field=json_digest(root,'attribute-msb',high)
                group=int.from_bytes(field,'big')%64
                low=int.from_bytes(json_digest(field,'low-bit'),'big')%3
                if 2*(low+1)>=length:continue
                highbit=int.from_bytes(json_digest(field,'high-bit'),'big')%3
                observed=((v>>low)&1)^((v>>(length-1-highbit))&1)
                votes[group,observed]+=1;selected+=1
    elif method.startswith('Huang'):
        centers=np.array(side['initial_centers'],float)/scale
        order=np.argsort(ids,kind='stable');x=a[order]/scale;last=None
        for _ in range(100):
            # Preserve the registered squared-distance arithmetic at float precision.
            distances=np.einsum('ij,ij->i',x,x)[:,None]+np.einsum('ij,ij->i',centers,centers)[None,:]-2*x@centers.T
            label=distances.argmin(1)
            if last is not None and np.array_equal(last,label):break
            last=label.copy()
            for k in range(4):
                if np.any(label==k):centers[k]=x[label==k].mean(0)
        assignments=np.empty(n,int);assignments[order]=label
        sizes=np.bincount(assignments,minlength=4);exact=sizes*64/n
        allocation=np.floor(exact).astype(int)
        for k in sorted(range(4),key=lambda k:(-(exact[k]-allocation[k]),k))[:64-int(allocation.sum())]:allocation[k]+=1
        start=0
        for k in range(4):
            length=int(allocation[k])
            if length and sizes[k]:
                count=min(p,max(1,int(np.ceil(length/sizes[k]))))
                columns=sorted(range(p),key=lambda j:ordered_hash(key,'cluster-field',k,j))[:count]
                for i in np.flatnonzero(assignments==k):
                    for j in columns:
                        group=start+ordered_hash(key,ids[i],k,j)%length
                        votes[group,abs(int(a[i,j]))&1]+=1;selected+=1
            start+=length
    elif method.startswith('DCT'):
        g=side['groups'];buckets=[[] for _ in range(g)]
        for i,rid in enumerate(ids):
            h=ordered_hash(key,rid);buckets[h%g].append((h,rid,i))
        k=np.arange(8)[:,None];u=np.arange(8)[None,:]
        transform=np.cos(np.pi*(2*u+1)*k/16)*.5;transform[0]/=np.sqrt(2)
        coords=sorted([(i,j) for i in range(8) for j in range(8)],key=lambda z:(sum(z),z[0],z[1]))[10:25]
        for index,bucket in enumerate(buckets):
            values=np.zeros(64)
            for slot,(h,rid,i) in enumerate(sorted(bucket)[:64]):
                col=ordered_hash(h,3)%p;values[slot]=(int(a[i,col])&7)/7;selected+=1
            coefficients=transform@values.reshape(8,8)@transform.T
            sample=np.array([coefficients[i,j] for i,j in coords]);pos=sum(sample>1e-12);neg=sum(sample< -1e-12)
            if bucket and pos!=neg:votes[index%64,0 if pos>neg else 1]+=1
    else:raise ValueError(method)
    bits=[]
    for zeros,ones in votes:
        bits.append(0 if zeros>ones else 1 if ones>zeros else -1)
    return bits,selected

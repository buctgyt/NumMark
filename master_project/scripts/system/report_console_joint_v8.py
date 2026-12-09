"""Read-only independent checks, selection ablation, and figures from saved evidence."""
import csv,io,json,hashlib,sqlite3,math,os
from pathlib import Path
from decimal import Decimal,ROUND_HALF_EVEN,localcontext
import numpy as np
os.environ.setdefault('MPLCONFIGDIR','/tmp/datamark-v8-mpl')
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
R=Path(__file__).resolve().parents[2];O=R/'reports/system_maintenance/console_joint_v8';P=R/'papers/dsit2026'
sha=lambda b:hashlib.sha256(b).hexdigest()
def read(p):return json.loads(p.read_text())
def dump(p,x):p.write_text(json.dumps(x,ensure_ascii=False,indent=2,allow_nan=False)+'\n')
def conn(name):return sqlite3.connect(f'file:{R}/results/{name}/console.sqlite3?mode=ro',uri=True)
def art(db,kind,ident,name):
    table,key={'execution':('execution_artifacts','execution_id'),'utility':('utility_artifacts','run_id'),'robustness':('robustness_artifacts','run_id')}[kind]
    b,h=db.execute(f'SELECT data,sha256 FROM {table} WHERE {key}=? AND name=?',(ident,name)).fetchone();assert sha(b)==h;return b

def table(raw):
    x=list(csv.reader(io.StringIO(raw.decode('utf-8-sig'),newline='')));return x[0],[r for r in x[1:] if r]
def close(x,y):assert math.isclose(x,y,rel_tol=1e-9,abs_tol=1e-10),(x,y)
def rmse(x,y):return float(np.sqrt(np.mean((np.asarray(x)-np.asarray(y))**2)))
def predict(model,x):
    out=[]
    for row in np.asarray(x,dtype=np.float32):
        total=0
        for t in model['trees']:
            i=0
            while t['left'][i]!=-1:i=t['left'][i] if row[t['feature'][i]]<=t['threshold'][i] else t['right'][i]
            total+=t['value'][i]
        out.append(total/len(model['trees']))
    return np.array(out)
def recover(raw,context,key):
    h,rows=table(raw);x=[r[h.index(context['field'])] for r in rows];L=context['message_length']
    if context['method']=='Shehab':
        side=context['sidecar'];groups={k:[] for k in range(side['m'])};kb=key.encode();votes=[[0,0] for _ in range(L)]
        for row,v in zip(rows,x):
            pk=hashlib.sha256(b'DataMark/Shehab/ID/'+row[h.index(context['id_field'])].strip().encode()).digest()[:12]
            g=int.from_bytes(hashlib.sha256(kb+hashlib.sha256(pk+kb).digest()).digest(),'big')%side['m'];groups[g].append((pk,float(v)))
        for g,items in groups.items():
            if len(items)<side['minimum']:continue
            a=np.array([v for pk,v in sorted(items)]);stat=float(np.count_nonzero(a>=a.mean()+side['c']*a.std(ddof=0))/len(a));votes[g%L][int(stat>=side['T_star'])]+=1
        return [None if a==b else int(b>a) for a,b in votes]
    import hmac
    order=sorted(range(len(x)),key=lambda i:(hmac.new(key.encode(),b'DataMark/scalar-raw-bits-v1/row/'+i.to_bytes(8,'big'),hashlib.sha256).digest(),i))[:L]
    result=[]
    with localcontext() as ctx:
        ctx.prec=180;q=Decimal(context['strength'])
        for i in order:
            z=Decimal(x[i])/q;n=z.to_integral_value(rounding=ROUND_HALF_EVEN);result.append(None if abs(z-n)==Decimal('.5') else int(n)%2)
    return result

def csvout(name,rows):
    cols=list(dict.fromkeys(k for row in rows for k in row))
    with (O/name).open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=cols);w.writeheader();w.writerows(rows)

r=read(O/'joint_results.json');db=conn('system_console_joint_v8');original=db.execute('SELECT raw FROM datasets WHERE id=?',(r['dataset']['id'],)).fetchone()[0];assert sha(original)==r['dataset']['sha256'];h,raw=table(original);col=h.index('temp');task=r['task'];model=json.loads(art(db,'utility',task['id'],'model.json'));te=model['evaluation_rows'];tr=model['training_rows'];assert not set(te)&set(tr)
fc=[h.index(f) for f in task['condition']['features']];target=h.index('cnt');y=np.array([float(raw[i][target]) for i in te]);x=np.array([[float(raw[i][j]) for j in fc] for i in te]);p0=predict(model,x);close(rmse(y,p0),task['metrics']['original']['rmse'])
summary=[];attackrows=[];newdiag=[];count_attacks=0
for row in r['rows']:
    conf=row['configuration'];rec=row['record'];ident=rec['id'];assert rec['status']=='completed'
    private=json.loads(db.execute('SELECT private_json FROM executions WHERE id=?',(ident,)).fetchone()[0]);truth=private['message'];key=private['key'];assert sha(truth.encode())==rec['condition']['message_sha256'] and sha(key.encode())==rec['condition']['key_sha256']
    marked=art(db,'execution',ident,'watermarked.csv');hh,wm=table(marked);assert hh==h and len(wm)==len(raw)
    context=json.loads(art(db,'execution',ident,'extraction_context.json'));bits=json.loads(art(db,'execution',ident,'extracted_bits.json'))['bits'];assert recover(marked,context,key)==bits
    errors=sum(b!=int(t) for b,t in zip(bits,truth));assert len(bits)==len(truth);close(errors/len(truth),rec['metrics']['recovery']['ber'])
    delta=[]
    for a,b in zip(raw,wm):
        assert all(a[j]==b[j] for j in range(len(h)) if j!=col)
        z=Decimal(b[col]);d=abs(z-Decimal(a[col]));assert 0<=z<=1 and d<=Decimal(str(conf['strength']));delta.append(d)
    mse=float(sum(d*d for d in delta)/len(delta));d=next(v for v in row['assessment']['distortion']['per_column'] if v['field']=='temp');close(d['mse'],mse)
    xm=np.array([[float(wm[i][j]) for j in fc] for i in te]);p1=predict(model,xm);u=row['utility'];um=u['metrics'];close(um['rmse_increase'],rmse(y,p1)-rmse(y,p0));close(um['prediction_delta_rmse'],rmse(p0,p1))
    _,pr=table(art(db,'utility',u['id'],'predictions.csv'));assert [int(v[0]) for v in pr]==te
    for v,p,q in zip(pr,p0,p1):close(float(v[2]),p);close(float(v[3]),q)
    z=dict(configuration=conf['id'],role=conf['role'],method=conf['method'],strength=conf['strength'],alpha=context.get('solver',{}).get('alpha_f'),execution_id=ident,
           clean_ber=errors/len(truth),error_bits=errors,erasure_bits=sum(b is None for b in bits),field_constraints_passed=True,MSE_temp=mse,max_abs_change=float(max(delta)),
           changed_rows=sum(d!=0 for d in delta),changed_eval_rows=int(np.any(x!=xm,axis=1).sum()),rmse_original=rmse(y,p0),rmse_watermarked=rmse(y,p1),delta_rmse=um['rmse_increase'],prediction_difference_rmse=um['prediction_delta_rmse'],utility_cap=.1,utility_passed=um['rmse_increase']<=.1)
    for cell in row['attacks']:
        name=cell['attack']+str(cell['intensity_percent']);z[name+'_ber']=cell['ber'];z[name+'_status']=cell['status'];attackrows.append(dict(configuration=conf['id'],execution_id=ident,attack=cell['attack'],intensity_percent=cell['intensity_percent'],ber=cell['ber'],status=cell['status'],ber_max=cell['ber_max'],record_id=cell['record']['id'] if cell.get('record') else '',reason=cell.get('reason','')))
        b=cell.get('record')
        if not b:continue
        assert b['status']=='completed';sel=json.loads(art(db,'robustness',b['id'],'attack_selection.json'));att=art(db,'robustness',b['id'],'attacked.csv');ah,ar=table(att);assert ah==h
        prefix=f"csv-record-attacks-v1/20261112/{r['dataset']['sha256']}/";order=sorted(range(len(raw)),key=lambda i:(sha(f'{prefix}row/{i}'.encode()),i));n=len(raw)*cell['intensity_percent']//100
        selected=order[:n];k={'delete':'deleted','zero':'zeroed','update':'updated'}[cell['attack']];assert sel[k]==selected and len(selected)==sel['affected_rows'];assert sel['actual_fraction']==n/len(raw)
        if k=='deleted':assert ar==[a for i,a in enumerate(wm) if i not in set(selected)]
        else:
            expected=[v.copy() for v in wm]
            if k=='updated':
                donor=b['condition']['donor'];dr=db.execute('SELECT raw FROM datasets WHERE id=?',(donor['id'],)).fetchone()[0];assert sha(dr)==donor['sha256'];_,donorrows=table(dr);assert not {a[0] for a in raw}&{a[0] for a in donorrows}
                dp=prefix+'donor/'+donor['sha256']+'/';pool=sorted(range(len(donorrows)),key=lambda i:(sha(f'{dp}{i}'.encode()),i))
                for i in selected:assert sel['donors'][str(i)]==pool[i];expected[i][col]=donorrows[pool[i]][col]
            else:
                for i in selected:expected[i][col]='0'
            assert ar==expected
        ab=json.loads(art(db,'robustness',b['id'],'extracted_bits.json'))['bits'];assert recover(att,context,key)==ab;close(sum(t is None or t!=int(q) for t,q in zip(ab,truth))/len(truth),b['metrics']['ber']);count_attacks+=1
    summary.append(z)
    if not conf['source_execution_id']:
        di=json.loads(art(db,'execution',ident,'solver_diagnostics.json'));newdiag.append(dict(configuration=conf['id'],valid_partitions=sum(p['n']>=10 for p in di['partitions']),serialization_adjustments=len(di['serialization_adjustments']),hard_tail_changed_by_serialization=sum(p.get('pre_serialization_tail')!=p.get('post_serialization_tail') for p in di['partitions']),max_roundoff_adjustment=max([float(v['abs_change']) for v in di['serialization_adjustments']] or [0.])))
csvout('完整联合结果.csv',summary);csvout('逐攻击结果.csv',attackrows);csvout('新设置诊断.csv',newdiag)

# Same saved evidence, reduced-information policies. Unknown is not a measured failure.
ablations=[];decisions=[]
def ablate(case,scope,joint,database):
    eligible=[]
    for rr in joint['rows']:
        if not rr['execution_id'] or rr['candidate']['status']!='pending_trial':continue
        e=json.loads(database.execute('SELECT payload FROM executions WHERE id=?',(rr['execution_id'],)).fetchone()[0])
        if e['status']!='completed':continue
        hard=e['metrics']['distortion']['constraints_passed']
        # New main watermarks are also independently verified against [0,1].
        u=rr['utility'];base=joint['task']['metrics']['baseline_qualified'];utility_ok=bool(base and u and u['status']=='completed' and u['metrics']['rmse_increase']<=joint['rmse_increase_max'])
        clean=rr['clean_ber']==0;cells=rr['conditions'];protect=clean and all(v['status']=='met' for v in cells)
        known_fail=not clean or any(v['status']=='not_met' for v in cells)
        unknown=clean and not known_fail and any(v['status']!='met' for v in cells)
        if scope!='zero_update_10':assert bool(hard and base and utility_ok and protect)==(rr['status']=='met'),(case,scope,e['id'],rr['status'])
        eligible.append(dict(id=e['id'],baseline_qualified=bool(base),config=e['method']+' '+str(e['parameters']['strength']),hard=hard,utility=utility_ok,protection=protect,known_protection_fail=known_fail,protection_unknown=unknown,
                             utility_known_fail=bool(base and u and u['status']=='completed' and not utility_ok)))
    for policy in ['full','omit_protection','omit_utility']:
        kept=[e for e in eligible if e['hard'] and e['baseline_qualified'] and (policy=='omit_protection' or e['protection']) and (policy=='omit_utility' or e['utility'])]
        wrong=[e for e in kept if e['known_protection_fail'] or e['utility_known_fail']];unknown=[e for e in kept if not(e['protection'] and e['utility']) and e not in wrong]
        ablations.append(dict(case=case,scope=scope,policy=policy,measured_candidates=len(eligible),retained=len(kept),known_violating_retained=len(wrong),insufficient_evidence_retained=len(unknown),retained_configurations='; '.join(e['config'] for e in kept)))
        for e in eligible:decisions.append(dict(case=case,scope=scope,policy=policy,**e,retained=e in kept))
for scope in ['zero','update','delete','zero_update','all']:ablate('Bike v8',scope,r['scopes'][scope]['joint'],db)
# Derive the already-measured weak-attack branch without any rerun or new thresholds.
j=json.loads(json.dumps(r['scopes']['zero_update']['joint']))
for row in j['rows']:row['conditions']=[c for c in row['conditions'] if c['intensity_percent']==10]
ablate('Bike v8','zero_update_10',j,db)
for name,path,store,scopes in [('Wine v6','reports/system_maintenance/console_joint_v6/wine_results.json','system_console_joint_v6',['zero_10_50','delete_10_50']),('Energy Ridge v5','reports/system_maintenance/console_joint_v5/full_energy/ridge_results.json','system_console_joint_v5',['zero_10_50','delete_10_50'])]:
    old=read(R/path);c=conn(store)
    for scope in scopes:ablate(name,scope,old['scopes'][scope].get('joint',old['scopes'][scope]),c)
    c.close()
csvout('选择过程对照.csv',ablations);csvout('选择过程逐配置依据.csv',decisions)

plt.rcParams.update({'font.family':'DejaVu Sans','font.size':9,'pdf.fonttype':42})
main=[s for s in summary if s['role']=='main_comparison'];fig,ax=plt.subplots(1,3,figsize=(10,3.1))
for method,color,marker in [('QIM','#333333','o'),('Shehab','#37618a','s')]:
    a=[s for s in main if s['method']==method];xx=[s['strength'] for s in a]
    ax[0].plot(xx,[100*s['clean_ber'] for s in a],marker=marker,color=color,label=method)
    ax[1].plot(xx,[s['MSE_temp'] for s in a],marker=marker,color=color,label=method)
    ax[2].plot(xx,[s['delta_rmse'] for s in a],marker=marker,color=color,label=method)
for a in ax:a.set_xlabel('Method parameter (native temp units)');a.set_xticks([.005,.02,.05]);a.set_xticklabels(['0.005','0.02','0.05']);a.grid(alpha=.18)
ax[0].set_ylabel('Clean BER (%)');ax[0].legend();ax[1].set_ylabel('Carrier MSE');ax[1].set_yscale('log');ax[2].set_ylabel('Task RMSE change (rental count)');ax[2].axhline(.1,ls='--',color='#888888',lw=1)
fig.tight_layout()
for ext in ['png','pdf']:fig.savefig(O/('参数保护与用途.'+ext),dpi=200,bbox_inches='tight')
fig.savefig(P/'figures/bike_joint_v8.pdf',bbox_inches='tight');plt.close(fig)
fig,ax=plt.subplots(figsize=(6.7,3.0));chosen=[('Bike v8','zero_update'),('Wine v6','zero_10_50'),('Energy Ridge v5','delete_10_50')];x=np.arange(len(chosen));width=.24
for k,(pol,label,color) in enumerate([('full','All requirements','#333333'),('omit_protection','Omit protection','#8c8c8c'),('omit_utility','Omit utility','#c7c7c7')]):
    a=[next(z for z in ablations if(z['case'],z['scope'],z['policy'])==(c,s,pol)) for c,s in chosen];bars=ax.bar(x+(k-1)*width,[z['retained'] for z in a],width,label=label,color=color)
    ax.bar_label(bars,padding=2)
ax.set_xticks(x);ax.set_xticklabels(['Bike: zero + update','Wine: zero','Energy: deletion']);ax.set_ylabel('Retained configurations');ax.set_ylim(0,10);ax.legend(fontsize=8);fig.tight_layout()
for ext in ['png','pdf']:fig.savefig(O/('选择过程对照.'+ext),dpi=200,bbox_inches='tight')
fig.savefig(P/'figures/selection_ablation_v8.pdf',bbox_inches='tight');plt.close(fig)
dump(O/'independent_verification.json',dict(status='passed',watermarked_datasets=9,attack_conditions=count_attacks,utility_results=9,model_retrained=False,new_ber_experiments=0,
    checks=['输入及文件哈希','禁止修改字段与精确预算/取值范围','保存比特与独立分组/量化算术一致','擦除计入原始消息分母','攻击位置/供体映射/实际变换','独立逐树预测与保存输出','完整及删减信息下逐配置判定'],diagnostics=newdiag,scope='本批与复用产物的一致性；不证明作者算法等价或总体成功概率',source_sha256=sha((O/'joint_results.json').read_bytes()),script_sha256=sha(Path(__file__).read_bytes())))
print(json.dumps(dict(verified_watermarks=len(summary),verified_attacks=count_attacks,ablation_rows=len(ablations),selected_ablations=[z for z in ablations if (z['case'],z['scope']) in chosen]),ensure_ascii=False,indent=2))

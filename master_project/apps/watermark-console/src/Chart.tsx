import {fmt} from './model'
type Point={id:string;x:number;y:number|null;pass:boolean}
export default function Chart({title,unit,points,limit,selected,onSelect}:{title:string;unit:string;points:Point[];limit?:number;selected:string;onSelect:(id:string)=>void}){
 const good=points.filter(p=>p.y!==null) as (Point&{y:number})[]
 if(!good.length)return <div className="chart-empty">{title}：当前条件没有可用记录。</div>
 const W=520,H=230,left=65,right=20,top=24,bottom=43
 const loX=Math.min(...points.map(p=>p.x)),hiX=Math.max(...points.map(p=>p.x));const low=Math.min(0,...good.map(p=>p.y));const high=Math.max(...good.map(p=>p.y),limit??0,0.000001)*1.15
 const x=(n:number)=>left+(n-loX)/Math.max(hiX-loX,1)*(W-left-right)
 const y=(n:number)=>H-bottom-(n-low)/(high-low)*(H-bottom-top)
 return <div className="chart-block"><div className="chart-heading"><strong>{title}</strong><span>{unit} · 越低越好</span></div><svg className="line-chart" viewBox={`0 0 ${W} ${H}`} role="img" aria-label={title+'，仅连接已有参数点，不代表中间参数实测值'}>
 {[0,1,2,3].map(i=>{const value=low+(high-low)*i/3;return <g key={i}><line x1={left} x2={W-right} y1={y(value)} y2={y(value)} className="grid-line"/><text x={left-10} y={y(value)+4} textAnchor="end">{fmt(value,3)}</text></g>})}
 {limit!==undefined&&<g><line x1={left} x2={W-right} y1={y(limit)} y2={y(limit)} className="limit-line"/><text x={W-right} y={y(limit)-7} textAnchor="end" className="limit-label">要求 ≤ {fmt(limit)}{unit==='无量纲'?'':unit}</text></g>}
 {good.length>1&&<polyline fill="none" className="data-line" points={good.map(p=>`${x(p.x)},${y(p.y)}`).join(' ')}/>}
 {points.map(p=><text key={p.id} x={x(p.x)} y={H-23} textAnchor="middle">{p.x}</text>)}
 {good.map(p=><g key={p.id} className="chart-point" role="button" tabIndex={0} aria-label={`${title}，参数 ${p.x}，值 ${fmt(p.y)}${unit}`} onClick={()=>onSelect(p.id)} onKeyDown={e=>{if(e.key==='Enter'||e.key===' '){e.preventDefault();onSelect(p.id)}}}>
 <title>{`参数 ${p.x} · ${fmt(p.y)}${unit}${p.pass?' · 满足全部要求':''}`}</title><circle cx={x(p.x)} cy={y(p.y)} r={selected===p.id?10:7} className={p.pass?'point-pass':'point-other'}/><circle cx={x(p.x)} cy={y(p.y)} r={2.5} fill="white"/></g>)}
 <text x={(W+left-right)/2} y={H-2} textAnchor="middle">strength（无量纲）</text></svg></div>
}

/* Danya GPT: browser-side inference for the independently trained Transformer. */
(function(){
"use strict";
function decode64(s){const raw=atob(s),buf=new ArrayBuffer(raw.length),view=new DataView(buf);for(let i=0;i<raw.length;i++)view.setUint8(i,raw.charCodeAt(i));const out=new Float32Array(raw.length/4);for(let i=0;i<out.length;i++)out[i]=view.getFloat32(i*4,true);return out}
function erf(x){const sign=x<0?-1:1;x=Math.abs(x);const t=1/(1+0.3275911*x);const y=1-(((((1.061405429*t-1.453152027)*t)+1.421413741)*t-0.284496736)*t+0.254829592)*t*Math.exp(-x*x);return sign*y}
// Returns false only when bytes contain an invalid UTF-8 sequence. An incomplete
// final code point is allowed while generation is in progress.
function validUtf8Prefix(bytes){let i=0;while(i<bytes.length){const a=bytes[i];if(a<=0x7f){i++;continue}let n,min;if(a>=0xc2&&a<=0xdf){n=1;min=0x80}else if(a>=0xe0&&a<=0xef){n=2;min=0x800}else if(a>=0xf0&&a<=0xf4){n=3;min=0x10000}else return false;let cp=a&((1<<(6-n))-1);for(let j=1;j<=n;j++){if(i+j>=bytes.length)return true;const b=bytes[i+j];if((b&0xc0)!==0x80)return false;if(j===1&&((a===0xe0&&b<0xa0)||(a===0xed&&b>=0xa0)||(a===0xf0&&b<0x90)||(a===0xf4&&b>=0x90)))return false;cp=(cp<<6)|(b&0x3f)}if(cp<min||cp>0x10ffff||(cp>=0xd800&&cp<=0xdfff))return false;i+=n+1}return true}
function completeUtf8Length(bytes){let i=0,last=0;while(i<bytes.length){const a=bytes[i];if(a<=0x7f){i++;last=i;continue}const n=a>=0xc2&&a<=0xdf?1:a>=0xe0&&a<=0xef?2:a>=0xf0&&a<=0xf4?3:0;if(!n)break;if(i+n>=bytes.length)break;let ok=true;for(let j=1;j<=n;j++){const b=bytes[i+j];if((b&0xc0)!==0x80||(j===1&&((a===0xe0&&b<0xa0)||(a===0xed&&b>=0xa0)||(a===0xf0&&b<0x90)||(a===0xf4&&b>=0x90))))ok=false}if(!ok)break;i+=n+1;last=i}return last}
class DanyaBrowserModel{
 constructor(data){this.step=Number.isFinite(data.step)?data.step:0;this.cfg=data.config;this.merges=data.tokenizer.merges||[];this.w={};for(const [k,v] of Object.entries(data.weights))this.w[k]=decode64(v.data);this.bytes=Array.from({length:256},(_,i)=>[i]);for(const [a,b] of this.merges)this.bytes.push(this.bytes[a].concat(this.bytes[b]));}
 encode(s){let q=Array.from(new TextEncoder().encode(s));for(let r=0;r<this.merges.length;r++){const [a,b]=this.merges[r],n=[];for(let i=0;i<q.length;){if(i+1<q.length&&q[i]===a&&q[i+1]===b){n.push(256+r);i+=2}else n.push(q[i++])}q=n}return q}
 decode(ids){const all=[];for(const id of ids)if(this.bytes[id])all.push(...this.bytes[id]);return new TextDecoder().decode(new Uint8Array(all))}
 vec(name){return this.w[name]}
 norm(x,prefix){const g=this.w[prefix+".weight"],b=this.w[prefix+".bias"];let mean=0;for(const v of x)mean+=v;mean/=x.length;let variance=0;for(const v of x)variance+=(v-mean)*(v-mean);variance/=x.length;const scale=1/Math.sqrt(variance+1e-5);return x.map((v,i)=>(v-mean)*scale*g[i]+b[i])}
 linear(x,prefix,out){const w=this.w[prefix+".weight"],b=this.w[prefix+".bias"],rows=out,cols=x.length,y=new Array(rows);for(let r=0;r<rows;r++){let z=b?b[r]:0,off=r*cols;for(let c=0;c<cols;c++)z+=w[off+c]*x[c];y[r]=z}return y}
 forward(ids){const c=this.cfg,T=ids.length,E=c.n_embd,H=c.n_head,D=E/H;let seq=ids.slice(-c.block_size),states=seq.map((id,pos)=>{const a=this.w["token_embedding.weight"],p=this.w["position_embedding.weight"],x=new Array(E);for(let j=0;j<E;j++)x[j]=a[id*E+j]+p[pos*E+j];return x});
 for(let l=0;l<c.n_layer;l++){const pre=states.map(x=>this.norm(x,"blocks."+l+".ln1")),qkv=pre.map(x=>this.linear(x,"blocks."+l+".attn.qkv",3*E)),att=[];for(let t=0;t<seq.length;t++){const out=new Array(E).fill(0);for(let h=0;h<H;h++){const q=[],keys=[],vals=[];for(let d=0;d<D;d++)q.push(qkv[t][h*D+d]);const scores=[];let max=-Infinity;for(let s=0;s<=t;s++){const k=qkv[s].slice(E+h*D,E+(h+1)*D);let z=0;for(let d=0;d<D;d++)z+=q[d]*k[d];z/=Math.sqrt(D);scores.push(z);if(z>max)max=z}let sum=0;for(let s=0;s<scores.length;s++){scores[s]=Math.exp(scores[s]-max);sum+=scores[s]}for(let s=0;s<=t;s++){const v=qkv[s].slice(2*E+h*D,2*E+(h+1)*D),prob=scores[s]/sum;for(let d=0;d<D;d++)out[h*D+d]+=prob*v[d]}}att.push(out)}
 states=states.map((x,t)=>{const p=this.linear(att[t],"blocks."+l+".attn.proj",E);return x.map((v,i)=>v+p[i])});
 states=states.map(x=>{const n=this.norm(x,"blocks."+l+".ln2"),a=this.linear(n,"blocks."+l+".ff.0",4*E),g=a.map(v=>.5*v*(1+erf(v/Math.SQRT2))),b=this.linear(g,"blocks."+l+".ff.2",E);return x.map((v,i)=>v+b[i])});
 }
 const last=this.norm(states[states.length-1],"final_norm"),w=this.w["lm_head.weight"],logits=new Array(c.vocab_size);for(let r=0;r<c.vocab_size;r++){let z=0,off=r*E;for(let j=0;j<E;j++)z+=w[off+j]*last[j];logits[r]=z}return logits}
 sample(logits,history,{temperature=.85,topK=40,topP=.9,repetitionPenalty=1.12}={},allowed=null){const a=logits.map(x=>x/temperature);if(allowed){const ok=new Uint8Array(a.length);for(const id of allowed)ok[id]=1;for(let i=0;i<a.length;i++)if(!ok[i])a[i]=-Infinity}if(repetitionPenalty>1)for(const id of new Set(history.slice(-64)))if(id<a.length)a[id]=a[id]<0?a[id]*repetitionPenalty:a[id]/repetitionPenalty;let order=a.map((v,i)=>i).filter(i=>Number.isFinite(a[i])).sort((x,y)=>a[y]-a[x]);if(topK>0)order=order.slice(0,topK);const max=a[order[0]],exps=order.map(i=>Math.exp(a[i]-max)),sum=exps.reduce((x,y)=>x+y,0);let keep=[],cum=0;for(let j=0;j<order.length;j++){keep.push([order[j],exps[j]/sum]);cum+=exps[j]/sum;if(cum>=topP&&keep.length>0)break}const total=keep.reduce((s,x)=>s+x[1],0);let r=Math.random()*total;for(const [id,p] of keep){r-=p;if(r<=0)return id}return keep[keep.length-1][0]}
 generate(prompt,{maxNewTokens=80,...opts}={}){const context=this.encode(prompt);if(!context.length)context.push(32);const output=[],generatedBytes=[];const markerBytes=["\n\n","\nПользователь:","\nDanya GPT:","\rПользователь:","\rDanya GPT:"].map(s=>Array.from(new TextEncoder().encode(s)));const hasSuffix=(bytes,marker)=>bytes.length>=marker.length&&marker.every((v,i)=>bytes[bytes.length-marker.length+i]===v);for(let i=0;i<maxNewTokens;i++){const allowed=[];for(let id=0;id<this.bytes.length;id++){const candidate=generatedBytes.concat(this.bytes[id]);if(validUtf8Prefix(candidate))allowed.push(id)}if(!allowed.length)break;const next=this.sample(this.forward(context),context,opts,allowed);output.push(next);const tokenBytes=this.bytes[next];generatedBytes.push(...tokenBytes);context.push(next);if(context.length>this.cfg.block_size)context.shift();if(markerBytes.some(marker=>hasSuffix(generatedBytes,marker)))break}let complete=completeUtf8Length(generatedBytes);for(const marker of markerBytes){for(let i=0;i<=complete-marker.length;i++){if(marker.every((v,j)=>generatedBytes[i+j]===v)){complete=Math.min(complete,i);break}}}return new TextDecoder().decode(new Uint8Array(generatedBytes.slice(0,complete)))}
}

/* Incremental KV-cache inference. Reuses prior keys/values instead of
   recomputing every previous token for each generated token. */
DanyaBrowserModel.prototype.forwardCached=function(token,position,cache){
 const c=this.cfg,E=c.n_embd,H=c.n_head,D=E/H;
 const tokenWeights=this.w["token_embedding.weight"],positionWeights=this.w["position_embedding.weight"];
 let x=new Array(E);
 for(let j=0;j<E;j++)x[j]=tokenWeights[token*E+j]+positionWeights[position*E+j];
 for(let l=0;l<c.n_layer;l++){
  const layer=this.norm(x,"blocks."+l+".ln1");
  const qkv=this.linear(layer,"blocks."+l+".attn.qkv",3*E);
  const q=qkv.slice(0,E),key=qkv.slice(E,2*E),value=qkv.slice(2*E,3*E);
  const store=cache.layers[l];store.keys.push(key);store.values.push(value);
  const attended=new Array(E).fill(0);
  for(let h=0;h<H;h++){
   const offset=h*D,scores=new Array(store.keys.length);let max=-Infinity;
   for(let s=0;s<store.keys.length;s++){
    let score=0;const k=store.keys[s];
    for(let d=0;d<D;d++)score+=q[offset+d]*k[offset+d];
    score/=Math.sqrt(D);scores[s]=score;if(score>max)max=score;
   }
   let total=0;
   for(let s=0;s<scores.length;s++){scores[s]=Math.exp(scores[s]-max);total+=scores[s]}
   for(let s=0;s<scores.length;s++){
    const probability=scores[s]/total,v=store.values[s];
    for(let d=0;d<D;d++)attended[offset+d]+=probability*v[offset+d];
   }
  }
  const projected=this.linear(attended,"blocks."+l+".attn.proj",E);
  x=x.map((v,i)=>v+projected[i]);
  const normalized=this.norm(x,"blocks."+l+".ln2");
  const expanded=this.linear(normalized,"blocks."+l+".ff.0",4*E);
  const activated=expanded.map(v=>.5*v*(1+erf(v/Math.SQRT2)));
  const contracted=this.linear(activated,"blocks."+l+".ff.2",E);
  x=x.map((v,i)=>v+contracted[i]);
 }
 cache.length++;
 const final=this.norm(x,"final_norm"),head=this.w["lm_head.weight"];
 const logits=new Array(c.vocab_size);
 for(let r=0;r<c.vocab_size;r++){let sum=0,offset=r*E;for(let j=0;j<E;j++)sum+=head[offset+j]*final[j];logits[r]=sum}
 return logits;
};
DanyaBrowserModel.prototype.generateCached=function(prompt,options={}){
 const settings={...options},maxNewTokens=settings.maxNewTokens===undefined?80:settings.maxNewTokens;
 delete settings.maxNewTokens;
 if(!Number.isInteger(maxNewTokens)||maxNewTokens<0)throw new Error("maxNewTokens должен быть неотрицательным целым числом");
 let context=this.encode(prompt);if(!context.length)context.push(32);
 context=context.slice(-this.cfg.block_size);
 const makeCache=()=>({length:0,layers:Array.from({length:this.cfg.n_layer},()=>({keys:[],values:[]}))});
 let cache=makeCache(),logits=null;
 const rebuild=()=>{cache=makeCache();for(let i=0;i<context.length;i++)logits=this.forwardCached(context[i],i,cache)};
 rebuild();
 const output=[],generatedBytes=[];
 const markers=["\n\n","\nПользователь:","\nDanya GPT:","\rПользователь:","\rDanya GPT:"].map(s=>Array.from(new TextEncoder().encode(s)));
 const hasSuffix=(bytes,marker)=>bytes.length>=marker.length&&marker.every((v,i)=>bytes[bytes.length-marker.length+i]===v);
 for(let i=0;i<maxNewTokens;i++){
  const allowed=[];
  for(let id=0;id<this.bytes.length;id++)if(validUtf8Prefix(generatedBytes.concat(this.bytes[id])))allowed.push(id);
  if(!allowed.length)break;
  const next=this.sample(logits,context,settings,allowed);
  output.push(next);generatedBytes.push(...this.bytes[next]);context.push(next);
  if(markers.some(marker=>hasSuffix(generatedBytes,marker)))break;
  if(context.length>this.cfg.block_size){context.shift();rebuild()}
  else logits=this.forwardCached(next,cache.length,cache);
 }
 let complete=completeUtf8Length(generatedBytes);
 for(const marker of markers){for(let i=0;i<=complete-marker.length;i++){if(marker.every((v,j)=>generatedBytes[i+j]===v)){complete=Math.min(complete,i);break}}}
 return new TextDecoder().decode(new Uint8Array(generatedBytes.slice(0,complete)));
};

const root=typeof window!=="undefined"?window:globalThis;root.DanyaBrowserModel=DanyaBrowserModel;root.DanyaUtf8PrefixValid=validUtf8Prefix;
})();
// Standalone candidate runtime. Pass the encoder's unrounded 768-component outputs.
const sigmoid = x => 1 / (1 + Math.exp(-x));
const dot = (x,y) => {
  if (x.length !== y.length) throw new RangeError('Feature dimension mismatch');
  return x.reduce((s,v,i) => s + v*y[i],0);
};
const linear = (head,x) => dot(head.w,x)+head.b;
const unit = x => {
  if (x.length !== 768) throw new RangeError('Expected 768 components');
  const length = Math.sqrt(dot(x,x));
  if (!(length > 0 && Number.isFinite(length))) throw new Error('Invalid image vector');
  return Array.from(x,v=>v/length);
};
function ensemble(trees,x) {
  let sum=0;
  for (let node of trees) {
    while (typeof node !== 'number') {
      const v=x[node.f];
      if (!Number.isFinite(v)) throw new Error('Invalid tree feature '+node.f);
      node = v <= node.t ? node.l : node.r;
    }
    sum+=node;
  }
  return sum;
}

// Least-squares projection onto non-increasing threshold probabilities.
export function ordered(values) {
  const blocks=[];
  for (const p of values) {
    if (!(p>=0 && p<=1)) throw new RangeError('Invalid probability');
    blocks.push({p,n:1});
    while (blocks.length>1 && blocks.at(-2).p<blocks.at(-1).p) {
      const b=blocks.pop(), a=blocks.pop(), n=a.n+b.n;
      blocks.push({p:(a.n*a.p+b.n*b.p)/n,n});
    }
  }
  return blocks.flatMap(({p,n})=>Array(n).fill(p));
}

export function popularity(photo,dist,first,flipped) {
  const h=photo.pecore_heads, u=unit(first);
  const one=100*sigmoid(dot(h.weights[0],u)+h.biases[0]);
  if (!flipped) return {score:one};
  const mirror=unit(flipped);
  const v=unit(u.map((a,i)=>a+mirror[i]));
  return distribution(dist,one,v);
}

export function distribution(dist,one,v) {
  const two=100*sigmoid(linear(dist.linear_2tta,v));
  const x=[one,two].map((a,i)=>(a-dist.mean[i])/dist.std[i]);
  const raw=dist.thresholds.map(t=>sigmoid(linear(t,x)));
  const tail=dist.thresholds.findIndex(t=>t.cut===70);
  if (tail<0) throw new Error('Missing threshold 70');
  raw[tail]=sigmoid(linear(dist.p70_emb_head,v));
  raw.push(sigmoid(linear(dist.hurdle_100,v)));
  const probabilities=ordered(raw);
  return {score:two,one,probabilities,cuts:[...dist.thresholds.map(t=>t.cut),100],
          p70:probabilities[tail],p100:probabilities.at(-1)};
}

export function profileFeatures(row,names) {
  const p={};
  for (const k of names.slice(0,19)) p[k]=Math.fround(Number(row[k]??0));
  const {Type:t,Age:a,Fee:f,Quantity:q,PhotoAmt:n,Breed1:b,Breed2:c}=p;
  const care=[p.Vaccinated,p.Dewormed,p.Sterilized];
  const desc=String(row.Description??''), text=desc.toLowerCase();
  const name=String(row.Name??'').trim().toLowerCase(), len=[...desc].length;
  const words=pattern=>new RegExp('(?<![\\p{L}\\p{N}_])(?:'+pattern+')(?![\\p{L}\\p{N}_])','u').test(text);
  Object.assign(p,{
    age_log:Math.log1p(Math.max(0,a)),fee_log:Math.log1p(Math.max(0,f)),is_free:f===0,
    fee_per_pet:f/Math.max(q,1),photos_per_pet:n/Math.max(q,1),has_photo:n>0,has_video:p.VideoAmt>0,
    is_cat:t===2,is_kitten:t===2&&a<=4,is_puppy:t===1&&a<=4,is_young:a<=6,is_adult:a>=12&&a<60,
    is_senior:a>=60,is_litter:q>1,cat_x_age:t===2?Math.log1p(Math.max(0,a)):0,
    is_mixed_breed:b===307||c>0,is_purebred:b!==307&&b!==266&&c===0,is_dsh_cat:b===266,
    care_done:care.filter(i=>i===1).length,care_not_done:care.filter(i=>i===2).length,
    care_unknown:care.filter(i=>i===3).length,num_colors:[p.Color1,p.Color2,p.Color3].filter(i=>i>0).length,
    is_black:p.Color1===1,breed_x_state:b*1000+p.State%1000,type_x_gender_x_ster:t*16+p.Gender*4+p.Sterilized,
    desc_len:len,desc_log_len:Math.log1p(len),desc_words:desc.trim()?desc.trim().split(/\s+/u).length:0,
    desc_excl:(desc.match(/!/g)||[]).length,desc_digits:(desc.match(/\p{Nd}/gu)||[]).length,
    desc_upper_ratio:(desc.match(/[A-Z]/g)||[]).length/Math.max(1,len),
    has_name:name.length>0,name_len:[...String(row.Name??'').trim()].length,
    name_generic:['','no name','noname','puppy','puppies','kitten','kittens','baby','cat','dog','unnamed','boy','girl'].includes(name),
    has_contact:/whatsapp|sms|call|contact|01\p{Nd}|hp|tel|pm me|email|@/u.test(text),
    has_malay:words('kucing|anjing|anak|comel|bela|rumah|makan|sakit|tolong|cari|tuan|untuk|yang|dan|tidak|sudah|belum|percuma|bantu|selamat'),
    has_urgent:words('urgent|asap|emergency|immediately|please help|pls help|desperate|euthan|shelter full|pound|stray'),
    has_medical:words('injur|sick|blind|deaf|mange|fungus|parvo|fiv|felv|limp|surgery|vet|treat|disabled|amput|skin|wound'),
    has_foster:words('foster|boarding|temporary|adopt|rehome|forever home|loving home|good home'),
    has_friendly:words('friendly|playful|sweet|gentle|affectionate|active|cute|adorable|manja|comel|loving|calm|toilet|litter trained'),
    has_cond_req:words('indoors? only|spay|neuter|contract|home visit|adoption fee|must be|serious adopter|no cage|chained')
  });
  return names.map(k=>Math.fround(p[k]));
}

export function adoption(model,photo,row,images=[],cached=null) {
  const x=profileFeatures(row,model.profile_names);
  const pl=ensemble(model.profile,x);
  const pics=images.slice(0,3).map(unit);
  const first=pics[0];
  const pool=cached?unit(cached.pool):first&&unit(first.map((_,i)=>pics.reduce((s,v)=>s+v[i],0)));
  const cosine=cached?cached.cosine:pics.length<2?1:Math.fround(dot(first,pics[1]));
  const vl=first?linear(model.visual,pool):model.no_photo_visual_logit;
  const h=photo.pecore_heads;
  const aux=h.weights.slice(0,13).map((w,i)=>first?sigmoid(dot(w,first)+h.biases[i])*(i?1:100):0);
  const cross=['age_log','is_cat','care_done'].map(k=>x[model.profile_names.indexOf(k)]*vl);
  const other=ensemble(model.trees,[...x,pl,vl,cosine,...aux,...cross,pl*vl]);
  const logits=[first?linear(model.first,[pl,...first]):pl,first?linear(model.pooled,[pl,...pool]):pl,other];
  const risk=sigmoid(linear(model.platt,logits));
  return {risk,tier:risk<=model.tiers[0]?'low':risk>=model.tiers[1]?'high':'monitor'};
}

export function shelter(model,day,row) {
  const stage=model.landmarks['day_'+day];
  if (!stage || row.active!==true) throw new Error('Expected an active stay at a supported landmark');
  const canon=s=>String(s??'').trim().toLowerCase().replace(/[ -]+/g,'_');
  const labels=[canon(row.species),canon(row.sex_group).replace(/^(intact_|spayed_|neutered_)/,'').replace(/_unk$/,''),
    canon(row.intake_type),canon(row.intake_cond)];
  const prefixes=['species_','sex_group_','intake_type_','intake_cond_'];
  const x=model.feature_names.map(k=>{
    const i=prefixes.findIndex(prefix=>k.startsWith(prefix));
    if(i>=0) return Number(canon(k.slice(prefixes[i].length))===labels[i]);
    if(row[k]==null) throw new Error('Missing shelter feature '+k);
    return Math.fround(row[k]);
  });
  return sigmoid(ensemble(stage.trees,x));
}

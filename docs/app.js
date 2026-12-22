"use strict";
const $ = id => document.getElementById(id);
const tools = [
  ["Cancel order","Reason","Duplicate","Changed plans"],
  ["Exchange item","Replacement size","Medium","Large"],
  ["Change address","Delivery destination","Office","Home"],
  ["Modify items","Quantity","2","3"],
  ["Change payment","Payment alias","Demo credit","Demo debit"],
  ["Return item","Return reason","Wrong size","Damaged"],
  ["No action"]
];
let model, selection = null;
function rank(text) {
  // Count character n-grams, apply fitted IDF and normalize just as in study.py.
  const vec = new Map();
  const chars = Array.from(text.toLowerCase().replace(/\s\s+/gu," "));
  for (let n=3;n<=5;n++) {
    for (let i=0;i+n<=chars.length;i++) {
      const term=chars.slice(i,i+n).join("");
      if (Object.hasOwn(model.terms,term)) vec.set(term,(vec.get(term)||0)+model.terms[term]);
    }
  }
  const norm = Math.hypot(...vec.values()) || 1;
  const logits = model.intercept.slice();
  Object.keys(model.terms).forEach((term,j)=>{
    if (vec.has(term)) logits.forEach((_,i)=>logits[i]+=model.weights[i][j]*vec.get(term)/norm);
  });
  const exp=logits.map(x=>Math.exp(x-Math.max(...logits)));
  return exp.map((v,i)=>({i,p:v/exp.reduce((a,b)=>a+b)})).sort((a,b)=>b.p-a.p);
}
function invalidate(){
  selection=null;
  $("output").hidden=true;
  $("message").textContent="";
}
function payload(){
  if(selection===null) return null;
  const [tool,key,...allowed]=tools[selection];
  if(!allowed.includes($("arg").value)) return null;
  return {order:"DEMO-1",tool,[key]:$("arg").value};
}
function preview(){
  $("preview").textContent=JSON.stringify(payload(),null,2);
}
function run(){
  invalidate();
  const text=$("q").value.trim();
  if(!/[a-z]/i.test(text)||text.length>240){
    $("message").textContent="Enter a short English request with letters.";
    return;
  }
  $("output").hidden=false;
  $("result").hidden=true;
  const scores=rank(text);
  $("scores").innerHTML=scores.map(({i,p})=>
    '<div class="rank">'+tools[i][0]+'<div class="track"><div style="width:'+p*100+'%"></div></div><span>'+(p*100).toFixed(1)+'%</span></div>'
  ).join("");
  const {i,p}=scores[0];
  let reason="";
  if(/\b(not|never|don.t|avoid|stop|without)\b/i.test(text)) reason="Possible negation. Clarify the request.";
  else if(/\b(and|or|then|also)\b/i.test(text)) reason="Possible compound request. Try one change at a time.";
  else if(/\b(status|track\w*|where|when|policy|show|how|eta)\b/i.test(text)) reason="Possible information request. Lookups are outside the action set.";
  else if(i===6) reason="The classifier ranked no action first.";
  else if(p<model.threshold) reason="Top score below the 60% validation cutoff. Clarify the intended change.";
  $("decision").textContent=reason?"No tool selected":tools[i][0];
  $("why").textContent=reason||"Score clears 60%. Choose a fictional argument and confirm the preview.";
  $("review").hidden=Boolean(reason);
  if(reason) return;
  selection=i;
  $("field").textContent=tools[i][1];
  $("arg").replaceChildren(...tools[i].slice(2).map(x=>new Option(x,x)));
  preview();
}
function finish(confirm){
  const request=payload();
  const accepted=confirm && request && JSON.stringify(request,null,2)===$("preview").textContent;
  $("result").textContent=JSON.stringify(accepted?{status:"Simulated",request}:{status:"Rejected"},null,2);
  selection=null;
  $("review").hidden=true;
  $("why").textContent="No real order changed. Route another request to start again.";
  $("result").hidden=false;
}
$("arg").onchange=preview;
$("confirm").onclick=()=>finish(true);
$("reject").onclick=()=>finish(false);
$("q").oninput=invalidate;
$("form").onsubmit=e=>{e.preventDefault();if(model)run()};
async function load(){
  const [weights,stats]=await Promise.all(["model","results"].map(async name=>{
    const r=await fetch(name+".json");
    if(!r.ok) throw Error();
    return r.json();
  }));
  model=weights;
  for(const [name,row] of Object.entries(stats)){
    const tr=$("stats").insertRow();
    for(const value of [name,...["micro_f1","macro_f1","precision","recall","coverage"].map(k=>row[k].toFixed(3)),row.unsupported+"/12",row.median_ms]){
      tr.insertCell().textContent=value;
    }
  }
  $("route").disabled=false;
  $("route").textContent="Route request →";
  for(const example of ["Change my shipping address","Order status","Cancel my order","Exchange my order","Book a flight"]){
    const button=document.createElement("button");
    button.type="button";
    button.textContent=example;
    button.onclick=()=>{$("q").value=example;run()};
    $("samples").append(button);
  }
  run();
}
load().catch(()=>{$("message").textContent="Could not load the model or benchmarks. Reload to retry."});

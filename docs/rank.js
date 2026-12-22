function rank(text, model) {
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

if (typeof module !== "undefined") module.exports = rank;

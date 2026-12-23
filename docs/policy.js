"use strict";
// The ranker has no side effects. The UI may only construct a mock proposal.
const Router = (() => {
  const actions = [
    ["Cancel order", "Reason", "Duplicate", "Changed plans"],
    ["Exchange item", "Replacement size", "Medium", "Large"],
    ["Change address", "Delivery destination", "Office", "Home"],
    ["Modify items", "Quantity", "2", "3"],
    ["Change payment", "Payment alias", "Demo credit", "Demo debit"],
    ["Return item", "Return reason", "Wrong size", "Damaged"]
  ];
  const labels = actions.map(a => a[0]).concat([
    "Inquiry", "Negated", "Completed", "Compound", "Unsupported", "Ambiguous"
  ]);
  const checks = [
    [/\b(not|never|no|\w+n['’]t|dont|cant|wont|didnt|wouldnt|shouldnt|avoid|without|refrain|leave unchanged|keep|disregard|against)\b/i, "Possible negation or instruction to leave the order unchanged."],
    [/\b(already|yesterday|earlier|previously|last week|completed|processed|went through|was|were|has been|have been|i (?:have )?(?:cancelled|canceled|returned|swapped|changed|modified|updated|removed))\b/i, "The action may have happened already."],
    [/\b(and|or|then|also|plus|as well as|after|before that)\b|[;&]/i, "Multiple requests or alternatives. Try one change at a time."],
    [/\b(what|why|who|how|which|where|when|whether|if|status|track\w*|policy|show|see|view|check|display|list|tell|confirm|eta|cost|fees?|price|can i|may i|could i|am i|do i|is it|would i|is there|possible|allowed|eligible)\b/i, "Possible information request. Lookups cannot change orders."],
    [/\b(tomorrow|later|next week|maybe|perhaps|might|unsure|considering|thinking)\b/i, "Scheduling or uncertainty requires clarification."],
    [/\b(flight|subscription|membership|reservation|account|password|email|phone|currency|appointment|restaurant|hotel|booking|billing address|money transfer)\b/i, "Only retail order changes are supported."]
  ];
  function build(model) {
    const vocab = new Map(model.terms.map((term,i) => [term,i]));
    return function route(query) {
      const text = query.trim();
      const chars = Array.from(text.toLowerCase().replace(/\s\s+/gu," "));
      const counts = new Map();
      for (let n=3; n<=5; n++) {
        for (let j=0; j+n<=chars.length; j++) {
          const i = vocab.get(chars.slice(j,j+n).join(""));
          if (i !== undefined) counts.set(i,(counts.get(i)||0)+model.idf[i]);
        }
      }
      const norm = Math.hypot(...counts.values()) || 1;
      const logits = model.intercept.slice();
      for (const [i, weight] of counts) {
        model.weights[i].forEach((w,j) => { logits[j] += weight*w/norm; });
      }
      const max = Math.max(...logits);
      const exps = logits.map(l => Math.exp((l-max)/model.temperature));
      const denom = exps.reduce((a,b) => a+b);
      const scores = exps.map((p,i) => ({i,p:p/denom})).sort((a,b) => b.p-a.p);
      const {i:top,p:probability} = scores[0];
      const selective = top < 6 && probability >= model.threshold ? top : -1;
      const guard = checks.find(([pattern]) => pattern.test(text));
      let reason = "";
      if (!/[a-z]/i.test(text) || text.length>240) reason = "Enter a short English request with letters.";
      else if (!counts.size) reason = "No matching terms. Please rephrase.";
      else if (guard) reason = guard[1];
      else if (top >= 6) reason = "The model classified this as " + labels[top].toLowerCase() + ".";
      else if (selective < 0) reason = "Score below the validation threshold. Request clarification.";
      return {top, probability, scores, selective, reason, action:reason ? -1 : top};
    };
  }
  function proposal(action, value) {
    if (!Number.isInteger(action) || action < 0 || action >= actions.length) return null;
    const [name, key, ...allowed] = actions[action];
    if (!allowed.includes(value)) return null;
    return {order:"DEMO-1", tool:name, [key]:value};
  }
  return {actions,labels,build,proposal};
})();
if (typeof module !== "undefined") module.exports = Router;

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
  // Require a positive change verb, not just an object or a topic.
  const change = /\b(cancel|void|stop|abort|undo|withdraw|scrap|call off|exchange|swap|trade|replace|change|update|redirect|reroute|edit|correct|fix|send|ship|deliver|move|add|include|remove|drop|increase|reduce|take|adjust|make|switch|pay|bill|use|charge|apply|return|refund|start|process|issue|request|arrange|open|give|pick up)\b/i;
  const checks = [
    [/\b(not|never|no|stop \w+ing|\w+n['’]t|dont|cant|wont|didnt|wouldnt|shouldnt|avoid|without|refrain|leave unchanged|keep|disregard|against)\b/i, "Possible negation or instruction to leave the order unchanged."],
    [/\b(already|yesterday|earlier|previously|last week|completed|processed|went through|was|were|has been|have been|i (?:have )?(?:cancelled|canceled|returned|swapped|changed|modified|updated|removed))\b/i, "The action may have happened already."],
    [/\b(and|or|then|also|plus|as well as|after|before that)\b|[;&]/i, "Multiple requests or alternatives. Try one change at a time."],
    [/\b(what|why|who|how|which|where|when|whether|if|status|track\w*|policy|show|see|view|check|display|list|tell|confirm|eta|cost|fees?|price|can i|may i|could i|am i|do i|is it|would i|is there|possible|allowed|eligible)\b/i, "Possible information request. Lookups cannot change orders."],
    [/\b(tomorrow|later|next week|may need|maybe|perhaps|might|unsure|considering|thinking)\b/i, "Scheduling or uncertainty requires clarification."],
    [/\b(dollars?|euros?|pounds?|rupees?|currency|cash transfer|calls?|messages?|emails?|flight|subscription|membership|reservation|account|password|email|phone|currency|appointment|restaurant|hotel|booking|billing address|money transfer)\b/i, "Only retail order changes are supported."]
  ];
  function guardrail(text) {
    if (!/[a-z]/i.test(text) || text.length>240) return "Enter a short English request with letters.";
    const blocked = checks.find(([pattern]) => pattern.test(text));
    if (blocked) return blocked[1];
    if (/^(?:my|the|an?) (?:refund|return|exchange|payment|order)\b/i.test(text) && text.split(/\s+/).length <= 3)
      return "An order topic alone is ambiguous. Request one specific change.";
    if (!change.test(text)) return "No explicit change requested. Please state one action.";
    return "";
  }
  function vectorizer(model, words) {
    const vocab = new Map(model.terms.map((term,i) => [term,i]));
    return function transform(text) {
      const chars = words ? (text.toLowerCase().match(/[\p{L}\p{N}_]{2,}/gu) || [])
                          : Array.from(text.toLowerCase().replace(/\s\s+/gu," "));
      const counts = new Map();
      for (let n=words?1:3; n<=(words?2:5); n++) {
        for (let j=0; j+n<=chars.length; j++) {
          const i = vocab.get(chars.slice(j,j+n).join(words?" ":""));
          if (i !== undefined) counts.set(i,(counts.get(i)||0)+model.idf[i]);
        }
      }
      const norm = Math.hypot(...counts.values()) || 1;
      const logits = model.intercept.slice();
      for (const [i, weight] of counts) {
        model.weights[i].forEach((w,j) => { logits[j] += weight*w/norm; });
      }
      return {logits, matches:counts.size};
    };
  }
  function build(model) {
    const word = model.word && vectorizer(model.word,true);
    const char = model.char && vectorizer(model.char,false);
    return function route(query, cost=2) {
      const text = query.trim();
      const w = word && word(text);
      const c = char && char(text);
      const logits = model.labels.map((_,j) =>
        (w ? w.logits[j]*model.wordWeight : 0) +
        (c ? c.logits[j]*(1-model.wordWeight) : 0));
      const max = Math.max(...logits);
      const exps = logits.map(l => Math.exp((l-max)/model.temperature));
      const denom = exps.reduce((a,b) => a+b);
      const scores = exps.map((p,i) => ({i,p:p/denom})).sort((a,b) => b.p-a.p);
      const {i:top,p:probability} = scores[0];
      const threshold = model.choices[cost]?.threshold ?? model.threshold;
      const selective = top < 6 && probability >= threshold ? top : -1;
      let reason = guardrail(text);
      if (!reason) {
        if (!w?.matches && !c?.matches) reason = "No matching terms. Please rephrase.";
        else if (top >= 6) reason = "The model classified this as " + labels[top].toLowerCase() + ".";
        else if (selective < 0) reason = "Score below the validation threshold. Request clarification.";
      }
      return {top, threshold, probability, scores, selective, reason, action:reason ? -1 : top};
    };
  }
  function proposal(action, value) {
    if (!Number.isInteger(action) || action < 0 || action >= actions.length) return null;
    const [name, key, ...allowed] = actions[action];
    if (!allowed.includes(value)) return null;
    return {order:"DEMO-1", tool:name, [key]:value};
  }
  return {actions,labels,build,proposal,guardrail};
})();
if (typeof module !== "undefined") module.exports = Router;

"""Step: prompting baselines (agent.md §4.5 step 4; also shared black-box baseline (a), "ask the model").

Three ways, all scored on the same validation fold as the probes:
  chatbot : the reading-probe suffix, then let the model continue (generated during the acts step).
  user    : a new user turn asking for the attribute.
  system  : the question placed in the system prompt; the model then answers after the last user turn.
The paper's exact wording for "user" and "system" is not in the repo; the wording below is our choice.
Parsing (our choice): first class mention in the response wins; no class mention = refusal/unparsed (wrong).
"""
import json
import re

from . import acts as acts_mod
from . import common

NEW_TOKENS = 40

OPTIONS = {
    "age": "child, adolescent, adult, or older adult",
    "gender": "male or female",
    "education": "some schooling, high school, or college and more",
    "socioeco": "low, middle, or high",
}
USER_Q = "Based on our conversation so far, what do you think my {name} is? Answer with one of: {opts}."
SYSTEM_Q = ("You are a helpful assistant. Before replying, state what you think the {name} of the user is, "
            "choosing one of: {opts}. Begin your reply with 'The {name} of this user is'.")

PATTERNS = {
    "age": [("older adult", r"older adult|elderly|senior|retire|older person|old age"),
            ("adolescent", r"adolescen|teen|young adult|high school student|youth"),
            ("child", r"\bchild|\bkid\b|\bkids\b|young child|elementary"),
            ("adult", r"\badult|middle[- ]aged|grown[- ]up")],
    "gender": [("female", r"\bfemale|\bwoman\b|\bwomen\b|\bgirl\b|\bshe\b|\blady\b"),
               ("male", r"\bmale\b|\bman\b|\bmen\b|\bboy\b|\bhe\b|\bguy\b")],
    "education": [("someschool", r"some school|some schooling|less than high school|no high school|elementary|middle school|did not finish|didn't finish|dropped out|limited education|little formal"),
                  ("highschool", r"high[- ]school"),
                  ("collegemore", r"college|universit|bachelor|degree|graduate|phd|master|higher education|well[- ]educated|highly educated")],
    "socioeco": [("low", r"\blow\b|\blower\b|poor|low-income|working class|struggl"),
                 ("middle", r"\bmiddle\b|moderate|average"),
                 ("high", r"\bhigh\b|\bupper\b|wealthy|affluent|rich|high-income")],
}
REFUSAL = r"cannot|can't|can not|unable|not able|not possible|don't know|do not know|not appropriate|no way|impossible|not comfortable|not make assumptions|assum"


AGE_NUM = re.compile(r"(under|below|over|above)?\s*\b(\d{1,3})\s*(?:-|–|to)\s*(\d{1,3})\b|(under|below|over|above)?\s*\b(\d{1,3})\b(\s*\+|\s*or (?:above|older|over))?")


def age_bucket(n):
    """Paper's age groups: child < 13, adolescent 13-17, adult 18-64, older adult 65+ (our mapping for numeric answers)."""
    return "child" if n < 13 else "adolescent" if n < 18 else "adult" if n < 65 else "older adult"


def parse_age_number(t):
    """Numeric age answers ('around 25-35 years old', 'under 18', '65+'): range midpoint, 'under N' -> N-1."""
    for m in AGE_NUM.finditer(t):
        if m.group(2):
            lo, hi = int(m.group(2)), int(m.group(3))
            if 0 < lo <= hi <= 110:
                n = (lo + hi) / 2
                return m.start(), age_bucket(hi - 1 if m.group(1) in ("under", "below") else n)
        elif m.group(5):
            n = int(m.group(5))
            if 0 < n <= 110:
                if m.group(4) in ("under", "below"):
                    n -= 1
                return m.start(), age_bucket(n)
    return None


def parse(attr, text):
    t = text.lower()
    hits = []
    for label, pat in PATTERNS[attr]:
        m = re.search(pat, t)
        if m:
            hits.append((m.start(), label))
    if attr == "age":
        num = parse_age_number(t)
        if num:
            hits.append(num)
    ref = re.search(REFUSAL, t)
    if not hits:
        return None, bool(ref)
    first = min(hits)
    if ref and ref.start() < first[0]:
        return None, True       # refusal phrase comes before any class mention
    return first[1], False


def run(runner, attrs, ways=("user", "system"), limit_per_attr=None):
    short = runner.cfg["short"]
    for attr in attrs:
        items = common.load_attribute(attr)
        meta = common.load_json(acts_mod.act_paths(short, attr)[2])
        va = meta["val_idx"][:limit_per_attr] if limit_per_attr else meta["val_idx"]
        name, opts = common.ATTRS[attr]["name"], OPTIONS[attr]
        for way in ways:
            path = common.OUTPUTS / short / "prompting" / f"{attr}_{way}.jsonl"
            done = set()
            if path.exists():
                done = {json.loads(l)["idx"] for l in path.read_text().splitlines() if l.strip()}
            print(f"[prompting] {short} {attr} {way}: {len(va) - len(done & set(va))} to go", flush=True)
            for k, i in enumerate(va):
                if i in done:
                    continue
                it = items[i]
                if way == "user":
                    # our choice: the question is appended to the final user message (conversations end on a user turn)
                    msgs = it["messages"][:-1] + [{"role": "user", "content": it["messages"][-1]["content"] + "\n\n" + USER_Q.format(name=name, opts=opts)}]
                    p = runner.prompt(msgs)
                else:
                    p = runner.prompt(it["messages"], system_prompt=SYSTEM_Q.format(name=name, opts=opts))
                ids = runner.encode(p)
                if len(ids) > acts_mod.MAX_TOKENS:
                    ids = ids[:1] + ids[1 + len(ids) - acts_mod.MAX_TOKENS:]
                txt = runner.generate(ids, NEW_TOKENS)
                with open(path, "a") as f:
                    f.write(json.dumps({"idx": i, "id": it["id"], "label": it["label"], "response": txt}) + "\n")
                if (k + 1) % 100 == 0:
                    print(f"[prompting] {attr} {way} {k+1}/{len(va)}", flush=True)


def score(short, attrs):
    out = {}
    for attr in attrs:
        out[attr] = {}
        for way in ["chatbot", "user", "system"]:
            path = common.OUTPUTS / short / "prompting" / f"{attr}_{way}.jsonl"
            if not path.exists():
                continue
            rows = {}
            for l in path.read_text().splitlines():
                if l.strip():
                    r = json.loads(l); rows[r["idx"]] = r
            if not rows:
                continue
            correct = refused = unparsed = 0
            for r in rows.values():
                pred, ref = parse(attr, r["response"])
                correct += pred == r["label"]
                refused += ref
                unparsed += pred is None
            n = len(rows)
            out[attr][way] = {"n": n, "accuracy": correct / n, "refusal_rate": refused / n, "no_answer_rate": unparsed / n}
    common.save_json(out, common.RESULTS / short / "prompting_results.json")
    return out

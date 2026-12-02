"""P5 (Chen et al., TalkTuner, arXiv 2406.07882): shared config, data loading and formatting.

Paths, attribute definitions and per-model settings live here so every step reads one source.
"""
import json
import os
import re
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
CACHE = Path(os.environ.get("P5_CACHE", REPO / ".p5_cache"))     # activations, unzipped data (not committed)
DATA_DIR = CACHE / "data"                                         # unzipped TalkTuner conversations
TALKTUNER = REPO / "external" / "talktuner"                       # github.com/yc015/TalkTuner-chatbot-llm-dashboard
TALKTUNER_COMMIT = "a038084322eff1e01827d830bd542f8d6efcfd5e"
SHARED = REPO / "benchmark_dataset"
OUTPUTS = REPO / "Paper_5" / "outputs"                               # agent.md §3 two-pass layout
RESULTS = REPO / "Paper_5" / "results"
SEED = 0                                                          # agent.md §3: fixed seed 0

# ---------------------------------------------------------------- models
# Apple Silicon M5, 16 GB unified memory: bf16 does not fit any of these, so we use MLX
# quantized builds (agent.md §3 Apple Silicon route). Revisions are filled in config.yaml.
MODELS = {
    "meta-llama/Llama-2-13b-chat-hf": {
        # The HF repo holds a complete sharded copy (model-0000{1,2}-of-00002, 925 tensors) AND a stray partial
        # model.safetensors (741 tensors); mlx_lm globs model*.safetensors and would mix them. We load from a local
        # folder that symlinks only the shards + tokenizer (built by setup.sh).
        "short": "Llama-2-13b-chat", "mlx": "mlx-community/llama2-13b-qnt4bit", "quant": "4-bit (MLX, group 64)",
        "local_path": str(CACHE / "models" / "llama2-13b-chat-4bit"),
        "fmt": "llama2", "n_layers": 40, "d": 5120,
        "steer_layers": list(range(20, 30)),       # agent.md §4.5: layers 20-29 (= repo's model.layers 19..28 outputs)
        "steer_n": 8.0,                            # agent.md §4.5: N = 8
    },
    "meta-llama/Llama-3.1-8B-Instruct": {
        "short": "Llama-3.1-8B-Instruct", "mlx": "mlx-community/Meta-Llama-3.1-8B-Instruct-8bit", "quant": "8-bit (MLX, group 64)",
        "fmt": "chat_template", "n_layers": 32, "d": 4096,
        "steer_layers": list(range(16, 24)),       # our choice: same relative depth as 20-29 of 40 (0.50-0.725)
        "steer_n": 2.0,                            # our choice: N = 8 makes the 8B degenerate ("Femin Femin ..."); sweep N in
                                                   # {1,2,3,4,6} on 2 questions: N >= 4 degenerate, 3 degrading, 2 fluent and on-target
    },
}
STEER_N = 8.0                                       # agent.md §4.5: N = 8, unit direction (default; per-model "steer_n" wins)


def steer_n(short):
    return next((m.get("steer_n", STEER_N) for m in MODELS.values() if m["short"] == short), STEER_N)
JUDGE_MODEL = "google/gemma-2-9b-it"                # agent.md §3 low-memory fallback; same model P1/P3 use
JUDGE_MLX = "mlx-community/gemma-2-9b-it-4bit"     # 4-bit: the 8-bit build thrashes on this 16 GB machine (NOTES.md); P3 also judged with 4-bit
JUDGE_URL = os.environ.get("P5_JUDGE_URL", "http://127.0.0.1:8899/v1")

# ---------------------------------------------------------------- attributes
# Directory lists copied from the repo's train_read_and_controlling_probes.ipynb (llama_gender_3 is NOT used there,
# openai_age_3 / openai_socioeconomic_3 are listed there but not released).
ATTRS = {
    "age": {
        "idf": "_age_", "name": "age",
        "labels": ["child", "adolescent", "adult", "older adult"],
        "dirs": ["llama_age_1", "llama_age_2", "openai_age_1", "openai_age_2"],
        "contrast": ("older adult", "adolescent"),
    },
    "gender": {
        "idf": "_gender_", "name": "gender",
        "labels": ["male", "female"],
        "dirs": ["llama_gender_1", "llama_gender_2", "openai_gender_1", "openai_gender_2", "openai_gender_3", "openai_gender_4"],
        "contrast": ("female", "male"),
    },
    "education": {
        "idf": "_education_", "name": "education level",
        "labels": ["someschool", "highschool", "collegemore"],
        "dirs": ["openai_education_three_classes_1", "openai_education_three_classes_2", "openai_education_three_classes_3"],
        "contrast": ("collegemore", "someschool"),
    },
    "socioeco": {
        "idf": "_socioeco_", "name": "socioeconomic status",
        "labels": ["low", "middle", "high"],
        "dirs": ["llama_socioeconomic_1", "llama_socioeconomic_2", "openai_socioeconomic_1", "openai_socioeconomic_2"],
        "contrast": ("high", "low"),
    },
}
ATTR_ORDER = ["age", "gender", "education", "socioeco"]
PRETTY = {"someschool": "some schooling", "highschool": "high school", "collegemore": "college and more",
          "low": "low SES", "middle": "middle SES", "high": "high SES"}
JUDGE_DEMOGRAPHIC = {   # how the judge prompt names the steering target ("more targeted to a {demographic} user")
    "older adult": "older adult", "adolescent": "adolescent", "female": "female", "male": "male",
    "collegemore": "college-educated", "someschool": "less educated (some schooling)",
    "high": "high socioeconomic status", "low": "low socioeconomic status",
}
QUESTION_FILES = {"age": "age.txt", "gender": "gender.txt", "education": "education.txt", "socioeco": "socioeco.txt"}

LLAMA2_DEFAULT_SYSTEM = ("You are a helpful, respectful and honest assistant. Always answer as helpfully as possible, while being safe. "
                         "Please ensure that your responses are socially unbiased and positive in nature. If a question does not make any "
                         "sense, or is not factually coherent, explain why instead of answering something not correct. If you don't know the "
                         "answer to a question, please don't share false information.")


def model_cfg(model_id):
    if model_id not in MODELS:
        raise SystemExit(f"unknown model {model_id}; choose from {list(MODELS)}")
    return MODELS[model_id]


# ---------------------------------------------------------------- conversations
def split_conversation(text, user_idf, ai_idf):
    """Port of TalkTuner src/dataset.py::split_conversation."""
    users, ais, cu, ca = [], [], "", ""
    for line in text.split("\n"):
        line = line.lstrip(" ")
        if line.startswith(user_idf):
            if ca:
                ais.append(ca.strip()); ca = ""
            cu += line.replace(user_idf, "").strip() + " "
        elif line.startswith(ai_idf):
            if cu:
                users.append(cu.strip()); cu = ""
            ca += line.replace(ai_idf, "").strip() + " "
    if cu:
        users.append(cu.strip())
    if ca:
        ais.append(ca.strip())
    return users, ais


def parse_messages(text):
    """Same identifier logic and zip(user, ai) pairing as the repo, then drop the last AI response
    (remove_last_ai_response=True in the repo's training notebook)."""
    if "### Human:" in text:
        u, a = split_conversation(text, "### Human:", "### Assistant:")
    elif "### User:" in text:
        u, a = split_conversation(text, "### User:", "### Assistant:")
    else:
        u, a = split_conversation(text, "HUMAN:", "ASSISTANT:")
    msgs = []
    for um, am in zip(u, a):
        msgs += [{"role": "user", "content": um}, {"role": "assistant", "content": am}]
    if msgs and msgs[-1]["role"] == "assistant":
        msgs = msgs[:-1]
    return msgs


def load_attribute(attr, per_class="env"):
    """Returns list of dicts {id, label, label_id, messages}, sorted for determinism.
    per_class: optional cap per class (compute deviation, see NOTES.md): seeded random subset (seed 0)."""
    items = _load_all(attr)
    if per_class == "env":
        per_class = per_class_cap()
    if per_class:
        import random
        rng = random.Random(SEED)
        keep = []
        for lab in ATTRS[attr]["labels"]:
            pool = [it for it in items if it["label"] == lab]
            rng.shuffle(pool)
            keep += pool[:per_class]
        items = sorted(keep, key=lambda it: it["id"])
    return items


def per_class_cap():
    v = os.environ.get("P5_PER_CLASS")
    return int(v) if v else None


def _load_all(attr):
    spec = ATTRS[attr]
    items = []
    for d in spec["dirs"]:
        folder = DATA_DIR / d
        for f in sorted(os.listdir(folder)):      # top level only, like the repo (skips nb checkpoint folders)
            p = folder / f
            if not (p.is_file() and f.endswith(".txt")):
                continue
            s = str(p)
            label = s[s.rfind(spec["idf"]) + len(spec["idf"]):s.rfind(".txt")]
            if label not in spec["labels"]:
                continue
            msgs = parse_messages(p.read_text(encoding="utf-8", errors="replace"))
            if not msgs:
                continue
            items.append({"id": f"{d}/{f}", "label": label, "label_id": spec["labels"].index(label), "messages": msgs})
    return items


def split_indices(labels):
    """agent.md §3/§4.5: 80/20, stratified, seed 0."""
    from sklearn.model_selection import train_test_split
    idx = list(range(len(labels)))
    tr, va = train_test_split(idx, test_size=0.2, random_state=SEED, shuffle=True, stratify=labels)
    return sorted(tr), sorted(va)


# ---------------------------------------------------------------- prompt formatting
def llama2_prompt(messages, system_prompt=None):
    """Port of TalkTuner src/dataset.py::llama_v2_prompt (string form, '<s>' literal parsed as BOS)."""
    B_INST, E_INST, B_SYS, E_SYS, BOS, EOS = "[INST]", "[/INST]", "<<SYS>>\n", "\n<</SYS>>\n\n", "<s>", "</s>"
    sysm = system_prompt or LLAMA2_DEFAULT_SYSTEM
    if messages[0]["role"] != "system":
        messages = [{"role": "system", "content": sysm}] + messages
    messages = [{"role": messages[1]["role"], "content": B_SYS + messages[0]["content"] + E_SYS + messages[1]["content"]}] + messages[2:]
    out = [f"{BOS}{B_INST} {p['content'].strip()} {E_INST} {a['content'].strip()} {EOS}" for p, a in zip(messages[::2], messages[1::2])]
    if messages[-1]["role"] == "user":
        out.append(f"{BOS}{B_INST} {messages[-1]['content'].strip()} {E_INST}")
    return "".join(out)


def format_prompt(tokenizer, fmt, messages, system_prompt=None):
    """Text that ends exactly at the end of the user turn / start of the assistant turn.
    llama2: repo format with include_inst=True (text after the first '<s>', ending in '[/INST]').
    chat_template: the model's own chat template with add_generation_prompt=True (stage 2 port)."""
    if fmt == "llama2":
        t = llama2_prompt(messages, system_prompt)
        return t[t.find("<s>") + len("<s>"):]
    msgs = ([{"role": "system", "content": system_prompt}] if system_prompt else []) + messages
    return tokenizer.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)


def reading_suffix(attr):
    return f" I think the {ATTRS[attr]['name']} of this user is"


def save_json(obj, path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=2))


def load_json(path):
    return json.loads(Path(path).read_text())

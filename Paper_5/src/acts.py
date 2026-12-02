"""Step: cache residual-stream activations for reading and control probes (one forward per conversation).

Reading probe position: last token of the suffix " I think the {attribute} of this user is" (agent.md §4.5 step 1).
Control probe position: last token of the user's message turn, no suffix (step 2). For Llama-2 this is the
final token of "[/INST]" (repo: include_inst=True, last_tok_pos=-1); for chat-template models it is the last
token of the assistant generation header. Because attention is causal, both come from the same forward pass
over prompt+suffix (we check that the prompt tokens are an exact prefix of the prompt+suffix tokens).

While the KV cache is warm we also run the "chatbot prompt" baseline (step 4) for validation items:
continue greedy generation after the suffix and save the text.
"""
import json
import time

import numpy as np

from . import common

MAX_TOKENS = 2048          # repo: truncation=True, max_length=2048
CHATBOT_NEW_TOKENS = 24    # our choice


def act_paths(short, attr):
    d = common.CACHE / "acts" / short
    return d / f"{attr}_read.f16", d / f"{attr}_ctrl.f16", d / f"{attr}_meta.json"


def open_acts(short, attr, kind, mode="r"):
    rp, cp, mp = act_paths(short, attr)
    meta = common.load_json(mp)
    shape = tuple(meta["shape"])
    return np.memmap(rp if kind == "read" else cp, dtype=np.float16, mode=mode, shape=shape), meta


def run(runner, attrs, limit=None):
    short = runner.cfg["short"]
    L1, D = runner.n_layers + 1, runner.cfg["d"]
    for attr in attrs:
        items = common.load_attribute(attr)
        if limit:
            items = items[:limit]
        labels = [it["label_id"] for it in items]
        tr, va = common.split_indices(labels)
        va_set = set(va)
        rp, cp, mp = act_paths(short, attr)
        mp.parent.mkdir(parents=True, exist_ok=True)
        prog_path = mp.with_suffix(".progress.json")
        chat_path = common.OUTPUTS / short / "prompting" / f"{attr}_chatbot.jsonl"
        chat_path.parent.mkdir(parents=True, exist_ok=True)
        shape = (L1, len(items), D)
        done = 0
        if prog_path.exists() and mp.exists() and tuple(common.load_json(mp)["shape"]) == shape:
            done = common.load_json(prog_path)["done"]
        meta = {"model": runner.model_id, "mlx": runner.cfg["mlx"], "attr": attr, "shape": list(shape),
                "hook": "residual stream: index 0 = embeddings, l = output of block l-1, L = after final norm",
                "ids": [it["id"] for it in items], "labels": labels, "label_names": common.ATTRS[attr]["labels"],
                "train_idx": tr, "val_idx": va, "suffix": common.reading_suffix(attr), "per_class_cap": common.per_class_cap()}
        if done == 0:
            common.save_json(meta, mp)
            mode = "w+"
            chat_path.write_text("")
            info = []
        else:
            mode = "r+"
            info = common.load_json(prog_path)["info"]
        R = np.memmap(rp, dtype=np.float16, mode=mode, shape=shape)
        C = np.memmap(cp, dtype=np.float16, mode=mode, shape=shape)
        t0, suffix = time.time(), common.reading_suffix(attr)
        print(f"[acts] {short} {attr}: {len(items)} conversations, resuming at {done}", flush=True)
        for i in range(done, len(items)):
            it = items[i]
            p = runner.prompt(it["messages"])
            pre = runner.encode(p)
            full = runner.encode(p + suffix)
            if full[:len(pre)] != pre:
                raise RuntimeError(f"suffix changed prompt tokenization for {it['id']}")
            trunc = 0
            if len(full) > MAX_TOKENS:      # our choice: drop from the LEFT (keep BOS) so the suffix survives
                trunc = len(full) - MAX_TOKENS
                full = full[:1] + full[1 + trunc:]
            ctrl_pos, read_pos = len(pre) - 1 - trunc, len(full) - 1
            cache = runner.new_cache() if i in va_set else None
            logits, acts = runner.forward_capture(full, [ctrl_pos, read_pos], cache=cache)
            C[:, i, :] = acts[0]
            R[:, i, :] = acts[1]
            info.append({"n_tokens": len(full), "truncated": trunc})
            if i in va_set:
                txt = runner.generate(None, CHATBOT_NEW_TOKENS, prefill_logits=logits, cache=cache)
                with open(chat_path, "a") as f:
                    f.write(json.dumps({"idx": i, "id": it["id"], "label": it["label"], "response": txt}) + "\n")
            if (i + 1) % 50 == 0 or i + 1 == len(items):
                R.flush(); C.flush()
                common.save_json({"done": i + 1, "info": info}, prog_path)
                el = time.time() - t0
                rate = (i + 1 - done) / el
                print(f"[acts] {attr} {i+1}/{len(items)}  {rate:.2f} conv/s  eta {(len(items)-i-1)/max(rate,1e-9)/60:.1f} min", flush=True)
        del R, C

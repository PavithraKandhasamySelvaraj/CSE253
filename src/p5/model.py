"""MLX model wrapper: residual-stream capture and additive steering on Apple Silicon.

Hook point: residual stream after each decoder block (HF `hidden_states[l]`, l = 1..L), plus
the embedding output (l = 0). As in HF, index L is taken AFTER the final RMSNorm, so our
L+1 indices line up with the repo's `output["hidden_states"][0..L]`.
"""
import mlx.core as mx
import mlx.nn as nn
import numpy as np
from mlx_lm import load
from mlx_lm.models.cache import make_prompt_cache

from . import common


class Runner:
    def __init__(self, model_id):
        self.cfg = common.model_cfg(model_id)
        self.model_id = model_id
        self.model, self.tok = load(self.cfg.get("local_path") or self.cfg["mlx"])
        self.inner = self.model.model
        self.n_layers = len(self.inner.layers)
        assert self.n_layers == self.cfg["n_layers"], (self.n_layers, self.cfg["n_layers"])
        self.fmt = self.cfg["fmt"]
        self.eos = set(self.tok.eos_token_ids)
        self._orig_layers = list(self.inner.layers)

    # ------------------------------------------------------------ text
    def encode(self, text):
        add = self.fmt == "llama2"      # llama2 text has its leading <s> stripped; chat template already has BOS
        return self.tok._tokenizer.encode(text, add_special_tokens=add)

    def decode(self, ids):
        return self.tok._tokenizer.decode(ids, skip_special_tokens=True)

    def prompt(self, messages, system_prompt=None):
        return common.format_prompt(self.tok._tokenizer, self.fmt, messages, system_prompt)

    # ------------------------------------------------------------ capture
    def forward_capture(self, ids, positions, cache=None):
        """One forward pass. Returns (logits_last [V], acts [len(positions), L+1, D] float16)."""
        x = mx.array(ids)[None]
        h = self.inner.embed_tokens(x)
        from mlx_lm.models.base import create_attention_mask
        mask = create_attention_mask(h, cache[0] if cache else None)
        pos = mx.array(positions)
        caps = [h[0, pos]]
        for i, layer in enumerate(self.inner.layers):
            h = layer(h, mask, cache=cache[i] if cache else None)
            caps.append(h[0, pos] if i < self.n_layers - 1 else None)
        hn = self.inner.norm(h)
        caps[-1] = hn[0, pos]
        logits = self._lm_head(hn[:, -1:, :])[0, -1]
        acts = mx.stack(caps, axis=1).astype(mx.float16)
        mx.eval(logits, acts)
        return logits, np.array(acts)

    def _lm_head(self, h):
        if self.model.args.tie_word_embeddings:
            return self.inner.embed_tokens.as_linear(h)
        return self.model.lm_head(h)

    # ------------------------------------------------------------ steering
    def set_steering(self, vectors):
        """vectors: {hidden_state_index l (1..L-1): np.ndarray[D]}. Adds the vector to the LAST position of
        the residual stream output of block l-1 at every forward call (prefill: last input token; decode:
        each new token), i.e. the repo's TraceDict edit of output[0][:, -1]."""
        self.clear_steering()
        dtype = self.inner.embed_tokens(mx.array([[0]])).dtype
        for l, v in vectors.items():
            blk = l - 1
            self.inner.layers[blk] = _Steer(self._orig_layers[blk], mx.array(v.astype(np.float32)).astype(dtype))

    def clear_steering(self):
        for i, layer in enumerate(self._orig_layers):
            self.inner.layers[i] = layer

    # ------------------------------------------------------------ generation
    def generate(self, ids, max_new_tokens, prefill_logits=None, cache=None):
        """Greedy decoding (agent.md §3 / repo: do_sample=False)."""
        if cache is None:
            cache = make_prompt_cache(self.model)
            logits = self.model(mx.array(ids)[None], cache=cache)[0, -1]
        else:
            logits = prefill_logits
        out = []
        for _ in range(max_new_tokens):
            t = int(mx.argmax(logits).item())
            if t in self.eos:
                break
            out.append(t)
            logits = self.model(mx.array([[t]]), cache=cache)[0, -1]
        return self.decode(out)

    def next_token_logprobs(self, ids):
        logits = self.model(mx.array(ids)[None])[0, -1].astype(mx.float32)
        lp = logits - mx.logsumexp(logits)
        mx.eval(lp)
        return np.array(lp)

    def new_cache(self):
        return make_prompt_cache(self.model)


class _Steer(nn.Module):
    def __init__(self, inner, vec):
        super().__init__()
        self.inner = inner
        self.vec = vec
        self.use_sliding = getattr(inner, "use_sliding", False)

    def __call__(self, x, mask=None, cache=None):
        out = self.inner(x, mask, cache=cache)
        last = out[:, -1:, :] + self.vec
        return mx.concatenate([out[:, :-1, :], last], axis=1)

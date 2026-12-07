"""Reference n-gram hashing for Qwen4-MoE PLE (M4 golden generator).

The helper functions `_splitmix64`, `_build_layer_multipliers`, `_is_prime`, `_find_nth_prime_after` are copied
VERBATIM from transformers `models/qwen4_moe/modeling_qwen4_moe.py` (main, fetched into refsrc/).
`ngram_forward_listimpl` is a line-by-line transcription of `Qwen4MoeTextNGramEmbedding.forward` (index
computation only, batch size 1, int64 wrap-around semantics of torch.long emulated) including the cached decode path
(`previous_context` = last `context_len` input ids, eos padded).  If torch is importable, `ngram_forward_torch`
runs the original torch code (copied verbatim) and the two are cross-checked.

Usage:  python -I ngram_ref.py <out.json> [n_cases]
Pure stdlib (torch optional).
"""
import json
import math
import random
import sys

# ---------------------------------------------------------------- verbatim from modeling_qwen4_moe.py
_MASK64 = (1 << 64) - 1
_SPLITMIX_GAMMA = 0x9E3779B97F4A7C15
_SPLITMIX_M1 = 0xBF58476D1CE4E5B9
_SPLITMIX_M2 = 0x94D049BB133111EB
_PRIME_1 = 10007


def _splitmix64(value: int) -> int:
    value = (value + _SPLITMIX_GAMMA) & _MASK64
    value = ((value ^ (value >> 30)) * _SPLITMIX_M1) & _MASK64
    value = ((value ^ (value >> 27)) * _SPLITMIX_M2) & _MASK64
    return (value ^ (value >> 31)) & _MASK64


def _build_layer_multipliers_list(unigram_vocab_size, ngram_size, ple_layer_index, seed: int):
    # identical to _build_layer_multipliers except it returns a list instead of torch.tensor(..., dtype=torch.long)
    max_long = (1 << 63) - 1
    multiplier_max = max_long // max(unigram_vocab_size, 1)
    half_bound = max(1, multiplier_max // 2)
    base_seed = seed + _PRIME_1 * ple_layer_index
    multipliers = []
    for index in range(ngram_size):
        value = (base_seed + _SPLITMIX_GAMMA * (index + 1)) & _MASK64
        multipliers.append(2 * (_splitmix64(value) % half_bound) + 1)
    return multipliers


def _is_prime(value: int) -> bool:
    if value < 2:
        return False
    if value % 2 == 0:
        return value == 2
    for divisor in range(3, math.isqrt(value) + 1, 2):
        if value % divisor == 0:
            return False
    return True


def _find_nth_prime_after(start: int, count: int) -> int:
    prime = start
    for _ in range(count):
        prime += 1
        while not _is_prime(prime):
            prime += 1
    return prime


# ---------------------------------------------------------------- module __init__ (index-related part)
class NGramParams:
    def __init__(self, vocab_size, ngram_size, heads_per_ngram, ngram_vocab_size_base, divisor, eos, seed=1234,
                 ple_layer_index=0):
        self.ngram_size = ngram_size
        self.context_len = ngram_size - 1
        self.heads_per_ngram = heads_per_ngram
        self.ngram_heads = (ngram_size - 1) * heads_per_ngram
        self.eos_token_id = eos
        self.head_vocab_sizes = []
        self.head_offsets = []
        self.total_vocab_size = 0
        for head_idx in range(self.ngram_heads):
            global_head_idx = ple_layer_index * self.ngram_heads + head_idx
            size = _find_nth_prime_after(ngram_vocab_size_base - 1, global_head_idx + 1)
            self.head_vocab_sizes.append(size)
            self.head_offsets.append(self.total_vocab_size)
            self.total_vocab_size += size
        self.layer_multipliers = _build_layer_multipliers_list(vocab_size, ngram_size, ple_layer_index, seed)
        self.padded_vocab_size = math.ceil(self.total_vocab_size / divisor) * divisor


def _i64(x):
    x &= _MASK64
    return x - (1 << 64) if x >= (1 << 63) else x


def _shift_right_ignore_eos(p, token_ids, shift):
    # transcription of Qwen4MoeTextNGramEmbedding._shift_right_ignore_eos for batch 1 (no seq_idx)
    if shift == 0:
        return list(token_ids)
    seq_len = len(token_ids)
    positions = list(range(seq_len))
    eos_positions = [i if t == p.eos_token_id else -1 for i, t in enumerate(token_ids)]
    inclusive, m = [], -1
    for e in eos_positions:  # cummax
        m = max(m, e)
        inclusive.append(m)
    previous_eos = [-1] + inclusive[:-1]
    segment_start = [pe + 1 for pe in previous_eos]
    out = []
    for i in positions:
        pos_in_seg = i - segment_start[i]
        src = i - shift
        shifted = token_ids[max(src, 0)]
        valid = pos_in_seg >= shift and src >= 0
        out.append(shifted if valid else p.eos_token_id)
    return out


def ngram_forward_listimpl(p, input_ids, cached_ctx):
    """Returns (row ids [len(input_ids)][ngram_heads], new cached ctx)."""
    if cached_ctx is not None:
        previous_context = list(cached_ctx)
    else:
        previous_context = [p.eos_token_id] * p.context_len
    # cache update (update_conv_state keeps the last context_len entries of [old_state, new])
    to_cache = list(input_ids)
    if cached_ctx is None and len(input_ids) < p.context_len:
        to_cache = [p.eos_token_id] * (p.context_len - len(input_ids)) + to_cache
    old = list(cached_ctx) if cached_ctx is not None else [0] * p.context_len
    new_ctx = (old + to_cache)[-p.context_len:]

    token_history = previous_context + list(input_ids)
    shifted = [_shift_right_ignore_eos(p, token_history, s) for s in range(p.ngram_size)]
    blocks = []
    for ngram in range(2, p.ngram_size + 1):
        start_idx = (ngram - 2) * p.heads_per_ngram
        end_idx = start_idx + p.heads_per_ngram
        mixed = [_i64(t * p.layer_multipliers[0]) for t in shifted[0]]
        for position in range(1, ngram):
            mixed = [_i64(a ^ _i64(t * p.layer_multipliers[position])) for a, t in zip(mixed, shifted[position])]
        sizes = p.head_vocab_sizes[start_idx:end_idx]
        offs = p.head_offsets[start_idx:end_idx]
        blocks.append([[(m % s) + o for s, o in zip(sizes, offs)] for m in mixed])  # torch.remainder == python %
    rows = [b0 + b1 for b0, b1 in zip(*blocks)] if len(blocks) == 2 else [sum(bs, []) for bs in zip(*blocks)]
    return rows[-len(input_ids):], new_ctx


def ngram_forward_torch(p, input_ids, cached_ctx):  # pragma: no cover - only when torch is installed
    import torch
    import torch.nn.functional as F

    class Self:
        pass

    self = Self()
    self.eos_token_id = p.eos_token_id
    self.context_len = p.context_len
    self.ngram_size = p.ngram_size
    self.heads_per_ngram = p.heads_per_ngram
    self.layer_multipliers = torch.tensor(p.layer_multipliers, dtype=torch.long)
    self.ngram_heads_vocab_sizes = torch.tensor(p.head_vocab_sizes, dtype=torch.long)
    self.ngram_heads_offsets = torch.tensor(p.head_offsets, dtype=torch.long)

    def _shift(token_ids, shift):  # verbatim body of _shift_right_ignore_eos (no seq_idx)
        if shift == 0:
            return token_ids
        batch_size, seq_len = token_ids.shape
        positions = torch.arange(seq_len, device=token_ids.device, dtype=torch.long)
        eos_positions = torch.where(token_ids == self.eos_token_id, positions, -1)
        previous_eos_inclusive = torch.cummax(eos_positions, dim=1).values
        previous_eos = torch.cat([eos_positions.new_full((batch_size, 1), -1), previous_eos_inclusive[:, :-1]], dim=1)
        segment_start = previous_eos + 1
        position_in_segment = positions.unsqueeze(0) - segment_start
        source_positions = positions - shift
        gather_positions = source_positions.clamp_min(0).unsqueeze(0).expand(batch_size, -1)
        shifted = token_ids.gather(dim=1, index=gather_positions)
        valid = (position_in_segment >= shift) & (source_positions.unsqueeze(0) >= 0)
        return torch.where(valid, shifted, token_ids.new_full((), self.eos_token_id))

    input_ids = torch.tensor([input_ids], dtype=torch.long)
    if cached_ctx is not None:
        previous_context = torch.tensor([cached_ctx], dtype=torch.long)
    else:
        previous_context = input_ids.new_full((input_ids.shape[0], self.context_len), self.eos_token_id)
    token_history = torch.cat([previous_context, input_ids], dim=-1)
    shifted_tokens = [_shift(token_history, shift) for shift in range(self.ngram_size)]
    blocks = []
    for ngram in range(2, self.ngram_size + 1):
        start_idx = (ngram - 2) * self.heads_per_ngram
        end_idx = start_idx + self.heads_per_ngram
        mixed_ids = shifted_tokens[0] * self.layer_multipliers[0]
        for position in range(1, ngram):
            mixed_ids = torch.bitwise_xor(mixed_ids, shifted_tokens[position] * self.layer_multipliers[position])
        head_vocab_sizes = self.ngram_heads_vocab_sizes[start_idx:end_idx]
        head_offsets = self.ngram_heads_offsets[start_idx:end_idx]
        ngram_ids = torch.remainder(mixed_ids.unsqueeze(-1), head_vocab_sizes.view(1, 1, -1))
        blocks.append(ngram_ids + head_offsets.view(1, 1, -1))
    ngram_ids = torch.cat(blocks, dim=-1)[:, -input_ids.shape[1]:]
    return ngram_ids[0].tolist()


# checkpoint values (model-00033 header, fetched via HTTP range; see NOTES.md)
CKPT_MULTIPLIERS = [23703573157769, 20109073645365, 8052911324071]
CKPT_OFFSETS = [0, 10000019, 20000098, 30000201, 40000322, 50000461, 60000602, 70000771, 80000960, 90001183,
                100001412, 110001659, 120001912, 130002173, 140002444, 150002747]
CKPT_SIZES = [10000019, 10000079, 10000103, 10000121, 10000139, 10000141, 10000169, 10000189, 10000223, 10000229,
              10000247, 10000253, 10000261, 10000271, 10000303, 10000339]


def main():
    out = sys.argv[1]
    n_cases = int(sys.argv[2]) if len(sys.argv) > 2 else 60
    V, EOS = 248320, 248044
    p = NGramParams(V, 3, 8, 10_000_000, 512, EOS, seed=1234, ple_layer_index=0)
    assert p.layer_multipliers == CKPT_MULTIPLIERS, p.layer_multipliers
    assert p.head_offsets == CKPT_OFFSETS and p.head_vocab_sizes == CKPT_SIZES
    assert p.padded_vocab_size == 128 * 1250028, p.padded_vocab_size
    try:
        import torch  # noqa: F401
        have_torch = True
    except Exception:
        have_torch = False

    rng = random.Random(20261206)
    cases = []
    for ci in range(n_cases):
        n = rng.choice([1, 2, 3, 5, 17, 64, 200]) if ci > 4 else [1, 2, 3, 4, 50][ci]
        eos_rate = rng.choice([0.0, 0.05, 0.3])
        toks = []
        for _ in range(n):
            r = rng.random()
            if r < eos_rate:
                toks.append(EOS)
            elif r < eos_rate + 0.05:
                toks.append(rng.choice([0, 1, V - 1, EOS - 1, EOS + 1]))
            else:
                toks.append(rng.randrange(V))
        # full forward (no cache)
        full, _ = ngram_forward_listimpl(p, toks, None)
        # chunked forward with the cache (prefill chunks then 1-token decode steps)
        chunks, i = [], 0
        while i < n:
            c = rng.choice([1, 1, 2, 3, 7, 33])
            chunks.append(min(c, n - i))
            i += chunks[-1]
        ctx, chunked, i = None, [], 0
        for c in chunks:
            rows, ctx = ngram_forward_listimpl(p, toks[i:i + c], ctx)
            if have_torch:
                assert rows == ngram_forward_torch(p, toks[i:i + c], None if i == 0 else toks_ctx)
            toks_ctx = ctx
            chunked += rows
            i += c
        assert chunked == full, f"chunk invariance broken in case {ci}"
        if have_torch:
            assert full == ngram_forward_torch(p, toks, None)
        cases.append({"tokens": toks, "chunks": chunks, "rows": full})
    json.dump({
        "vocab_size": V, "eos": EOS, "seed": 1234, "ngram_size": 3, "heads_per_ngram": 8,
        "ngram_vocab_size_base": 10_000_000, "divisor": 512,
        "multipliers": p.layer_multipliers, "head_sizes": p.head_vocab_sizes, "head_offsets": p.head_offsets,
        "padded_vocab_size": p.padded_vocab_size, "torch_checked": have_torch, "cases": cases,
    }, open(out, "w"), separators=(",", ":"))
    print(f"wrote {len(cases)} cases to {out} (torch cross-check: {have_torch})")


if __name__ == "__main__":
    main()

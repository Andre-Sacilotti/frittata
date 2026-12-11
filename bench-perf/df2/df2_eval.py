"""Offline DFlash2 acceptance for Qwen4-35B-A3B (RadixArk/Qwen4-35B-A3B-Dflash2) on our quantized target, on the GPU.

The drafter follows terminal/tools/dflash2/dflash2_ref.py (z-lab DFlash2DraftModel), batched over every anchor position:
each anchor's block only reads the context K/V (fixed, from the engine's tap dump) and its own rows, so all anchors run at once.
Then the speculative loop is walked (anchor, draft, accept the leading matches with the text, move on).

The text is sampled by our engine at temperature 1 (top-p 0.95, top-k 20, the opencode settings): comparing a deterministic
draft with a sampled text accepts token i with probability p_target(d_i | prefix), which is what the live verify does.

usage: df2_eval.py WORK NAME[,NAME...] [--blocks 2,3,4,5,6,7,8] [--gpu 1]
"""
import argparse, json, struct, sys, time
from pathlib import Path
import numpy as np
import torch
import torch.nn.functional as F
from safetensors import safe_open

sys.path.insert(0, "/home/andre/strata/wt/strata-qwen4-df2/engine/third_party/strata-gguf-py")
import gguf

CK = Path("/home/andre/strata/models/Qwen4-35B-A3B-Dflash2")
TARGET = "/home/andre/strata/models/Qwen4-35B-A3B-GGUF/qwen4-35b-a3b-trunk40-q2.gguf"


def rms(x, w, eps):
    return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + eps) * w


def rotate_half(x):
    h = x.shape[-1] // 2
    return torch.cat((-x[..., h:], x[..., :h]), dim=-1)


def target_tensor(cache: Path, name: str) -> np.ndarray:
    """dequantized [rows, cols] float16 of a target GGUF tensor, cached on disk (float16 keeps the quantized values to ~1e-3)"""
    f = cache / (name + ".f16.npy")
    if f.exists():
        return np.load(f, mmap_mode="r")
    r = gguf.GGUFReader(TARGET)
    t = next(t for t in r.tensors if t.name == name)
    rows = int(t.shape[1]); cols = int(t.shape[0])
    t0 = time.time()
    out = np.empty((rows, cols), np.float16)
    raw = np.asarray(t.data).reshape(rows, -1)
    for i in range(0, rows, 8192):
        out[i:i + 8192] = gguf.quants.dequantize(raw[i:i + 8192], t.tensor_type).reshape(-1, cols).astype(np.float16)
    np.save(f, out)
    print("dequantized %s (%s) in %.0f s" % (name, t.tensor_type.name, time.time() - t0), flush=True)
    return np.load(f, mmap_mode="r")


def read_taps(path):
    data = open(path, "rb").read()
    magic, ver, N, nt = struct.unpack_from("<4i", data, 0)
    assert magic == 0x50415453 and ver == 1, (hex(magic), ver)
    layers = struct.unpack_from("<%di" % nt, data, 16)
    off = 16 + 4 * nt
    rec = 8 + 4 * nt * N
    n = (len(data) - off) // rec
    arr = np.frombuffer(data, np.uint8, n * rec, off).reshape(n, rec)
    pt = arr[:, :8].copy().view(np.int32)
    taps = arr[:, 8:].copy().view(np.float32)
    return layers, pt[:, 0], pt[:, 1], taps


class Drafter:
    def __init__(self, dev, embed, head):
        cfg = json.load(open(CK / "config.json"))
        dc = cfg["dflash_config"]
        self.dev = dev
        self.H, self.L = cfg["hidden_size"], cfg["num_hidden_layers"]
        self.NH, self.NKV, self.HD = cfg["num_attention_heads"], cfg["num_key_value_heads"], cfg["head_dim"]
        self.win, self.eps = cfg["sliding_window"], cfg["rms_norm_eps"]
        self.theta = cfg["rope_parameters"]["rope_theta"]
        self.gs, self.ks = dc["conv_group_size"], dc["conv_kernel_size"]
        self.mask_id, self.top_k, self.taps = dc["mask_token_id"], dc["selector_top_k"], dc["target_layer_ids"]
        self.embed, self.head = embed, head            # [V, H] on dev (float16 storage; math in fp32)
        self.vmap = None                               # a pruned draft vocabulary: head rows -> token ids
        self.w = {}
        with safe_open(str(CK / "model.safetensors"), "pt") as f:
            for k in f.keys():
                t = f.get_tensor(k)
                self.w[k] = (t if "codebook" in k else t.float()).to(dev)
        self.inv_freq = (1.0 / (self.theta ** (torch.arange(0, self.HD, 2, dtype=torch.float32) / self.HD))).to(dev)

    def cos_sin(self, pos):
        fr = pos.float()[..., None] * self.inv_freq
        emb = torch.cat([fr, fr], dim=-1)
        return emb.cos(), emb.sin()

    def set_context(self, feats):
        w = self.w
        h = rms(feats @ w["fc.weight"].T, w["hidden_norm.weight"], self.eps)
        n = h.shape[0]
        cos, sin = self.cos_sin(torch.arange(n, device=self.dev))
        self.Kc, self.Vc = [], []
        for l in range(self.L):
            p = "layers.%d.self_attn." % l
            k = rms((h @ w[p + "k_proj.weight"].T).view(n, self.NKV, self.HD), w[p + "k_norm.weight"], self.eps)
            k = k * cos[:, None, :] + rotate_half(k) * sin[:, None, :]
            v = (h @ w[p + "v_proj.weight"].T).view(n, self.NKV, self.HD)
            self.Kc.append(k.permute(1, 0, 2).contiguous())   # [NKV, n, HD]
            self.Vc.append(v.permute(1, 0, 2).contiguous())
        self.n = n

    def conv(self, x, dyn, base):
        """x [A, b, H]; dyn [A, b, ks, groups]; base [ks, H]: out[r] = sum_o (base[o] + dyn[r, o]) * x[r - o] (within the block)"""
        A, b, H = x.shape
        G = H // self.gs
        blocks = x.view(A, b, G, self.gs)
        out = torch.zeros_like(blocks)
        for o in range(base.shape[0]):
            vals = blocks if o == 0 else F.pad(blocks[:, :-o], (0, 0, 0, 0, o, 0))
            out = out + base[o].float().view(1, 1, G, self.gs) * vals + dyn[:, :, o, :, None] * vals
        return out.view(A, b, H)

    def prepare(self, x, p):
        A, b, _ = x.shape
        dyn = (x @ self.w[p + "kernel_projection.weight"].T).view(A, b, 2, self.ks, self.H // self.gs)
        return self.conv(x, dyn[:, :, 0], self.w[p + "base_kernel"][0]), dyn[:, :, 1]

    @torch.no_grad()
    def draft(self, anchors_pos, anchor_tok, b):
        """anchors_pos [A] (positions s), anchor_tok [A]: -> path [A, b-1] (the selector's walk), top1 [A, b-1] (head argmax)"""
        w, dev = self.w, self.dev
        A = anchors_pos.shape[0]
        NH, NKV, HD = self.NH, self.NKV, self.HD
        ids = torch.full((A, b), self.mask_id, dtype=torch.long, device=dev)
        ids[:, 0] = anchor_tok
        h = self.embed[ids].float()                                     # [A, b, H]
        pos = anchors_pos[:, None] + torch.arange(b, device=dev)[None]  # [A, b]
        cos, sin = self.cos_sin(pos)                                    # [A, b, HD]
        kpos = torch.arange(self.n, device=dev)
        # context key j is visible to block row i of anchor s when j < s and (s + i) - j < win
        ctx_vis = (kpos[None, None, :] < anchors_pos[:, None, None]) & ((pos[:, :, None] - kpos[None, None, :]) < self.win)  # [A,b,n]
        rep = NH // NKV
        for l in range(self.L):
            p = "layers.%d." % l
            r = h
            x = rms(h, w[p + "input_layernorm.weight"], self.eps)
            x, kdyn = self.prepare(x, p + "attention_conv.")
            q = rms((x @ w[p + "self_attn.q_proj.weight"].T).view(A, b, NH, HD), w[p + "self_attn.q_norm.weight"], self.eps)
            kn = rms((x @ w[p + "self_attn.k_proj.weight"].T).view(A, b, NKV, HD), w[p + "self_attn.k_norm.weight"], self.eps)
            vn = (x @ w[p + "self_attn.v_proj.weight"].T).view(A, b, NKV, HD)
            q = q * cos[:, :, None] + rotate_half(q) * sin[:, :, None]
            kn = kn * cos[:, :, None] + rotate_half(kn) * sin[:, :, None]
            qg = q.view(A, b, NKV, rep, HD)
            sc_ctx = torch.einsum("abgrd,gnd->agrbn", qg, self.Kc[l]) * HD ** -0.5           # [A, NKV, rep, b, n]
            sc_ctx = sc_ctx.masked_fill(~ctx_vis[:, None, None], float("-inf"))
            sc_blk = torch.einsum("abgrd,acgd->agrbc", qg, kn) * HD ** -0.5                  # [A, NKV, rep, b, b] (all visible)
            att = torch.softmax(torch.cat([sc_ctx, sc_blk], dim=-1), dim=-1)
            o = torch.einsum("agrbn,gnd->abgrd", att[..., :self.n], self.Vc[l]) + \
                torch.einsum("agrbc,acgd->abgrd", att[..., self.n:], vn)
            o = o.reshape(A, b, NH * HD) @ w[p + "self_attn.o_proj.weight"].T
            o = self.conv(o, kdyn, w[p + "attention_conv.base_kernel"][1])
            h = r + o
            r = h
            x = rms(h, w[p + "post_attention_layernorm.weight"], self.eps)
            x, mdyn = self.prepare(x, p + "mlp_conv.")
            m = (F.silu(x @ w[p + "mlp.gate_proj.weight"].T) * (x @ w[p + "mlp.up_proj.weight"].T)) @ w[p + "mlp.down_proj.weight"].T
            m = self.conv(m, mdyn, w[p + "mlp_conv.base_kernel"][1])
            h = r + m
        out = rms(h, w["norm.weight"], self.eps)[:, 1:]                 # [A, b-1, H]
        logits = torch.empty((A, b - 1, self.head.shape[0]), device=dev)
        for i in range(0, self.head.shape[0], 65536):
            logits[..., i:i + 65536] = out @ self.head[i:i + 65536].float().T
        unary, cand = torch.topk(logits, self.top_k, dim=-1)            # [A, b-1, k]
        if self.vmap is not None:
            cand = self.vmap[cand]
        top1 = cand[..., 0]
        hp = out @ w["candidate_selector.hidden_projection.weight"].T   # [A, b-1, rank]
        Acb = w["candidate_selector.predecessor_codebook"]
        Bcb = w["candidate_selector.successor_codebook"]
        pred = anchor_tok.clone()
        path = torch.empty((A, b - 1), dtype=torch.long, device=dev)
        for i in range(b - 1):
            sc = unary[:, i] + torch.einsum("akr,ar->ak", Bcb[cand[:, i]].float(), Acb[pred].float() * hp[:, i])
            j = sc.argmax(-1)
            pred = cand[:, i].gather(-1, j[:, None])[:, 0]
            path[:, i] = pred
        return path, top1


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("work"); ap.add_argument("names")
    ap.add_argument("--blocks", default="2,3,4,5,6,7,8")
    ap.add_argument("--gpu", type=int, default=1)
    ap.add_argument("--chunk", type=int, default=48)
    ap.add_argument("--vocab", default="", help="pruned draft vocabulary (int32 token ids): the draft head reads only these rows")
    ap.add_argument("--tag", default="", help="suffix of the result keys")
    a = ap.parse_args()
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    work = Path(a.work)
    dev = torch.device("cuda", a.gpu)
    cache = work / "cache"; cache.mkdir(exist_ok=True)
    embed = torch.from_numpy(np.ascontiguousarray(target_tensor(cache, "token_embd.weight"))).to(dev)
    head = torch.from_numpy(np.ascontiguousarray(target_tensor(cache, "output.weight"))).to(dev)
    if a.vocab:
        vm = torch.from_numpy(np.fromfile(a.vocab, np.int32).astype(np.int64)).to(dev)
        head = head[vm].contiguous()
    d = Drafter(dev, embed, head)
    if a.vocab:
        d.vmap = vm
    blocks = [int(x) for x in a.blocks.split(",")]
    bmax = max(blocks)
    res_path = work / "eval_results.json"
    results = json.load(open(res_path)) if res_path.exists() else {}
    for name in a.names.split(","):
        sj = json.load(open(work / ("%s.seq.json" % name)))
        prompt, out = sj["prompt"], sj["out"]
        seq = prompt + out
        layers, pos, tok, taps = read_taps(work / ("tap_%s.bin" % name))
        keep = pos < len(seq)
        pos, tok, taps = pos[keep], tok[keep], taps[keep]
        n = int(pos.max()) + 1
        feats = np.zeros((n, taps.shape[1]), np.float32)
        seen = np.zeros(n, bool)
        bad = 0
        for i in range(len(pos)):
            feats[pos[i]] = taps[i]
            seen[pos[i]] = True
            bad += int(tok[i] != seq[pos[i]])
        assert bad == 0, "%d tap rows hold another token than the text" % bad
        if not seen[0] and seen[1]:
            feats[0] = feats[1]; seen[0] = True
        assert seen.all(), "positions missing: %s" % np.where(~seen)[0][:8]
        assert list(layers) == [t + 1 for t in d.taps], (layers, d.taps)   # block-input taps: the dump names the layer read (target + 1)
        d.set_context(torch.from_numpy(feats).to(dev))
        t1 = time.time()
        # drafts for every anchor s in [len(prompt), n) at the widest block; a narrower block reads the leading part of the path
        # (the drafter sees every block row bidirectionally, so a narrower block drafts differently: computed separately below)
        S = np.arange(len(prompt), n)
        seq_t = np.array(seq + [-1] * (bmax + 1), np.int64)
        res = results.setdefault(name, {})
        res["prompt"], res["generated"] = len(prompt), len(out)
        for b in blocks:
            paths, tops = [], []
            for c in range(0, len(S), a.chunk):
                s = torch.from_numpy(S[c:c + a.chunk]).to(dev)
                p_, t_ = d.draft(s, torch.from_numpy(seq_t[S[c:c + a.chunk]]).to(dev), b)
                paths.append(p_.cpu().numpy()); tops.append(t_.cpu().numpy())
            path = np.concatenate(paths); top1 = np.concatenate(tops)
            truth = np.stack([seq_t[S + 1 + i] for i in range(b - 1)], 1)
            match = (path == truth)
            lead = np.where(match.all(1), b - 1, np.argmin(match, 1))       # leading matches per anchor
            # walk the loop: anchor at the first generated token, advance by accepted + 1
            cyc, s = [], len(prompt)
            while s < n and s + 1 < len(seq):
                acc = int(lead[s - len(prompt)])
                acc = min(acc, len(seq) - 1 - s)
                cyc.append(acc + 1)
                s += acc + 1
            cond = [float(match[lead >= i, i].mean()) if (lead >= i).any() else 0.0 for i in range(b - 1)]
            top1_first = float((top1[:, 0] == truth[:, 0]).mean())
            res["b%d%s" % (b, a.tag)] = {"rounds": len(cyc), "tokens_per_round": float(np.mean(cyc)),
                              "all_anchor_mean": float(1 + lead.mean()), "cond_accept": [round(x, 3) for x in cond],
                              "top1_first": round(top1_first, 3), "hist": np.bincount(cyc, minlength=b + 1).tolist()}
            print("%s%s b=%d: %.3f tokens/round over %d rounds (all anchors %.3f), cond %s, head-top1 first %.3f  (%.0f s)" %
                  (name, a.tag, b, np.mean(cyc), len(cyc), 1 + lead.mean(), [round(x, 2) for x in cond], top1_first, time.time() - t1),
                  flush=True)
            t1 = time.time()
        json.dump(results, open(res_path, "w"), indent=1)


if __name__ == "__main__":
    main()

"""Checks the Inkling 2 Mini forward pass against the reference that tests/ink_oracle.py wrote. No GPU.

  ink_check.py jobs    CASES.json JOBS_DIR            writes the job lists for `blood_cpp jobs --inkling`
  ink_check.py inject  REF_DIR INJECT_DIR             writes the reference inputs of every visit for the job `sublayers`
  ink_check.py trace   REF_DIR OUT_DIR [NAME]         every visit of 64 tokens: relative error of each sublayer. With NAME
                                                      sublayers, each one got the reference inputs
  ink_check.py teacher REF_DIR OUT_DIR MODEL_DIR CASES.json   2,048 teacher-forced positions: KL divergence, top-1
                                                      agreement, and the loss on the text. With REF_DIR/again.safetensors
                                                      (the reference on its decode path) also for the reference against itself
  ink_check.py greedy  REF_DIR OUT_DIR                20 prompts of 128 greedy tokens
  ink_check.py shared  OUT_DIR                        shared prefix against private copies
  ink_check.py replay  OUT_DIR                        replayed CUDA graphs against single launches
  ink_check.py snap    OUT_DIR                        a prefix from a snapshot against one that was just read

OUT_DIR has what the jobs wrote, and NAME.jsonl with their output lines.
"""
import json
import os
import sys

import numpy as np

D, VOCAB = 2304, 200058


def bf16(raw, shape):
    return (np.asarray(raw).reshape(shape).astype(np.uint32) << 16).view(np.float32)


class Tensors:
    """A safetensors file, read one tensor at a time."""

    def __init__(self, path):
        self.f = open(path, "rb")
        n = int.from_bytes(self.f.read(8), "little")
        self.base = 8 + n
        self.head = json.loads(self.f.read(n))
        self.head.pop("__metadata__", None)

    def __getitem__(self, name):
        h = self.head[name]
        a, b = h["data_offsets"]
        self.f.seek(self.base + a)
        raw = self.f.read(b - a)
        if h["dtype"] == "BF16":
            return bf16(np.frombuffer(raw, np.uint16), h["shape"])
        return np.frombuffer(raw, {"F32": np.float32}[h["dtype"]]).reshape(h["shape"])


def lines(path):
    return [json.loads(x) for x in open(path) if x.startswith("{")]


def jobs(cases_path, out):
    c = json.load(open(cases_path))
    base = dict(op="run", name="", inject="", ids=[], prefix=[], suffixes=[], n=0, private_kv=False, logits=False, profile=0, times=False, snaps="")
    job = lambda **k: {**base, **k}
    run = lambda name, prefix, suffixes, n, **k: job(name=name, prefix=prefix, suffixes=suffixes, n=n, **k)
    os.makedirs(out, exist_ok=True)

    def write(name, js):
        json.dump(js, open(f"{out}/{name}.json", "w"))
        print(name, len(js), "jobs")
    trace = job(op="trace", name="trace", ids=c["teacher"][0][:64])
    sublayers = {**trace, "name": "sublayers", "inject": "/results/inject"}
    teacher = [job(op="hidden", name=f"teacher{i}", ids=t) for i, t in enumerate(c["teacher"])]
    logits = job(op="hidden", name="logits16", ids=c["teacher"][0][:16], logits=True)
    greedy = [run(f"greedy{i}", g[:-1], [g[-1:]], 128) for i, g in enumerate(c["greedy"])]
    p4, p32, suf = c["prefix_4k"], c["prefix_32k"], c["suffixes"]
    greedy4 = [run(f"greedy_4k{i}", p4, [suf[i]], 64) for i in range(2)]
    write("smoke", [trace, sublayers, logits, teacher[0], run("greedy0", c["greedy"][0][:-1], [c["greedy"][0][-1:]], 16)])
    write("parity", [trace, sublayers, logits, *teacher, *greedy, *greedy4])
    write("speed", [run("short", c["greedy"][0][:-1], [c["greedy"][0][-1:]], 128)]
          + [run(f"{k}_c{n}", p, suf[:n], 128) for k, p in (("4k", p4), ("32k", p32)) for n in (1, 4, 8, 16)])
    # The same steps through replayed CUDA graphs, and launched kernel by kernel (all but the first).
    write("replay", [run("replay", p4[:300], suf[:4], 64), run("direct", p4[:300], suf[:4], 64, profile=63)])
    write("times", [run("times_" + k, p, suf[:n], 16, times=True) for k, p, n in (("short_c1", c["greedy"][0][:-1], 1), ("32k_c1", p32, 1), ("32k_c16", p32, 16))])
    write("vram", [run("32k_c16", p32, suf[:16], 32)])
    # The 32K prompt 4 times over. The last copy must not change what the model can read in the first.
    write("long", [run(f"128k_c{n}", p32 * 4, suf[:n], 32) for n in (1, 16)])
    # A private copy of the prefix goes through the kernel for many rows of one stream, and a shared one through leaves.
    # A prefix that is saved, loaded in the next process, and loaded for a longer prefix. Then its file is damaged.
    more = p32 + p4[:300]
    kept = lambda name, prefix, n: run(name, prefix, suf[:n], 32, snaps="/tmp/snaps")
    write("snap", [kept("cold_c16", p32, 16)])
    write("snap_warm", [kept("warm_c16", p32, 16), kept("warm_c1", p32, 1), run("more_plain", more, suf[:2], 32), kept("more_kept", more, 2)])
    write("snap_damaged", [kept("damaged_c16", p32, 16)])
    write("shared", [run(f"{m}_c{n}", p4[:3000], suf[:n], 48, private_kv=m == "private") for n in (1, 2, 4, 8, 16) for m in ("private", "shared")]
          + [run("long_private_c1", p32, suf[:1], 32, private_kv=True)] + [run(f"long_c{n}", p32, suf[:n], 32) for n in (1, 6, 16)])
    fill = lambda n: job(op="hidden", name="san_fill", ids=p4[:n], logits=True)
    private = lambda n, agents: run("san_private", p4[:n], suf[:agents], 2, private_kv=True)
    # Past 128 rows, past 256 keys in the prefix and in a tail, and past 8 agents.
    write("memcheck", [fill(20), run("san_shared", p4[:257], suf[:9], 2), run("san_shared8", p4[:20], suf[:9], 2), private(257, 2)])
    write("synccheck", [fill(20), run("san_shared", p4[:40], suf[:3], 2), private(40, 2)])
    write("initcheck", [fill(20), run("san_shared", p4[:40], suf[:3], 2), private(40, 2)])
    two = [x[:2] for x in suf[:2]]
    # 9 rows reach the kernels for many rows, with blocks of 8 and of 16. 3 rows reach those for few.
    write("racecheck", [fill(9), run("san_shared16", p4[:9], two, 2), run("san_shared5", p4[:3], two, 1)])


def nrmse(ours, ref):
    return float(np.sqrt(((ours - ref) ** 2).sum() / max((ref ** 2).sum(), 1e-30)))


def layer_of(v):
    return v if v < 6 else 6 + (v - 6) % 12 if v < 42 else v - 24


def recorded(ref):
    """Yields what the reference saw in each visit: {name: array of 64 rows}."""
    names = [n.split(".") for n in sorted(ref.head)][1:]  # without the embedding
    at = 0
    for v in range(48):
        r, conv = {}, 0
        while conv < 2:
            i, kind = names[at]
            at += 1
            t = ref[f"{i}.{kind}"]
            conv += kind == "conv_out"
            r[kind if kind != "conv_out" else "aout" if conv == 1 else "block"] = t.reshape(-1, 64, D)
        if at < len(names) and names[at][1] == "next_mix":
            at += 1
        yield v, r
    assert at == len(names), (at, len(names))


def inject(ref_dir, out):
    os.makedirs(out, exist_ok=True)
    raw = lambda x: (x.view(np.uint32) >> 16).astype(np.uint16)
    for v, r in recorded(Tensors(f"{ref_dir}/layers.safetensors")):
        q = r["attn_in_q"][0]
        raw(np.stack([r[f"attn_in_{s}"][0] if f"attn_in_{s}" in r else q for s in "qkv"])).tofile(f"{out}/{v}.in")
        raw(r["mlp_in"][0]).tofile(f"{out}/{v}.min")
    print("inject: PASS")


def trace(ref_dir, out, name="trace"):
    load = lambda v, n, parts=1: bf16(np.fromfile(f"{out}/{name}/{v}.{n}", np.uint16), (parts, 64, -1))
    worst = {}
    for v, r in recorded(Tensors(f"{ref_dir}/layers.safetensors")):
        if not os.path.exists(f"{out}/{name}/{v}.o2"):
            print("FAIL: the trace stops before visit", v)
            break
        xin = load(v, "in", 3)
        row = {f"in_{s}": nrmse(xin[i], r[f"attn_in_{s}"][0]) for i, s in enumerate("qkv") if f"attn_in_{s}" in r}
        if name == "sublayers":  # what our kernels made, before the reference inputs replaced it
            made = load(v, "made_in", 3)
            row |= {f"made_{s}": nrmse(made[i], r[f"attn_in_{s}"][0]) for i, s in enumerate("qkv") if f"attn_in_{s}" in r}
            row["made_min"] = nrmse(load(v, "made_min")[0], r["mlp_in"][0])
        row["wo"] = nrmse(load(v, "wo")[0], r["attn_wo"][0])
        row["aout"] = nrmse(load(v, "aout")[0], r["aout"][0])
        row["min"] = nrmse(load(v, "min")[0], r["mlp_in"][0])
        row["mlp"] = nrmse(bf16(np.fromfile(f"{out}/{name}/{v}.o2", np.uint16), (64, 8, D)).sum(1), r["mlp_out"][0])
        if v < 3 or v % 6 in (0, 5) or v > 42:
            print(f"visit {v:2d} layer {layer_of(v):2d}", " ".join(f"{k} {x:.5f}" for k, x in row.items()))
        for k, x in row.items():
            worst[k] = max(worst.get(k, (0, 0)), (x, v))
    print("worst", {k: (round(x, 5), f"visit {v}") for k, (x, v) in worst.items()})
    if name == "sublayers":
        print("sublayers:", "PASS" if max(x for x, _ in worst.values()) <= 0.005 else "FAIL")
    return worst


def teacher(ref_dir, out, model, cases):
    ref = Tensors(f"{ref_dir}/teacher.safetensors")
    ids = np.array(json.load(open(cases))["teacher"])
    runs = {"reference": ref["hidden"], "ours": np.stack([bf16(np.fromfile(f"{out}/teacher{i}.hidden", np.uint16), (256, D)) for i in range(8)])}
    if os.path.exists(f"{ref_dir}/again.safetensors"):
        runs["reference, decode path"] = Tensors(f"{ref_dir}/again.safetensors")["hidden"]
    w = Tensors(f"{model}/model-00001-of-00001.safetensors")["model.llm.unembed.weight"][:VOCAB].T.copy()

    def logp(h):
        z = 30 * np.tanh(h @ w / 30)
        z -= z.max(-1, keepdims=True)
        return z - np.log(np.exp(z).sum(-1, keepdims=True))
    mine = np.fromfile(f"{out}/logits16.logits", np.float32).reshape(16, VOCAB)
    own16 = bf16(np.fromfile(f"{out}/logits16.hidden", np.uint16), (16, D))
    print("head kernel against numpy on our hidden states: max", float(np.abs(mine - 30 * np.tanh(own16 @ w / 30)).max()))
    stats = {(a, b): ([], []) for a, b in (("reference", "ours"), ("reference", "reference, decode path"), ("reference, decode path", "ours")) if a in runs and b in runs}
    loss = {k: [] for k in runs}
    for i in range(8):
        lp = {k: logp(h[i]) for k, h in runs.items()}
        for k, x in lp.items():
            loss[k].append(-x[np.arange(255), ids[i][1:]])
        for (a, b), (kl, same) in stats.items():
            kl.append((np.exp(lp[a]) * (lp[a] - lp[b])).sum(-1))
            same.append(lp[a].argmax(-1) == lp[b].argmax(-1))
    r = {}
    for (a, b), (kl, same) in stats.items():
        kl, same = np.concatenate(kl), np.concatenate(same)
        rel = [round(nrmse(runs[b][i], runs[a][i]), 4) for i in range(8)]
        r[f"{a} -> {b}"] = {"positions": len(kl), "kl_mean": float(kl.mean()), "kl_median": float(np.median(kl)), "kl_p99": float(np.quantile(kl, 0.99)),
                            "kl_max": float(kl.max()), "top1": float(same.mean()), "hidden_nrmse": rel}
        print(f"{a} -> {b}", json.dumps(r[f"{a} -> {b}"]))
    base = np.concatenate(loss["reference"])
    for k, x in loss.items():
        x = np.concatenate(x)
        d = x - base
        print(f"loss of {k}: {x.mean():.5f}, difference {d.mean():+.5f} +- {d.std() / len(d) ** 0.5:.5f} (standard error)")
    if "reference, decode path" in runs:
        ratio = r["reference -> ours"]["kl_mean"] / r["reference -> reference, decode path"]["kl_mean"]
        worse = float(np.concatenate(loss["ours"]).mean() - base.mean())
        print(f"teacher: mean KL is {ratio:.3f} times that of the reference against itself, loss {worse:+.5f}:", "PASS" if ratio <= 1.15 and worse <= 0.005 else "FAIL")
    return r


def greedy(ref_dir, out, name="parity"):
    ref = json.load(open(f"{ref_dir}/oracle.json"))
    ours = {x["name"]: x for x in lines(f"{out}/{name}.jsonl") if x["op"] == "run"}
    bad, full = 0, 0
    for key, prefix in (("greedy", "greedy"), ("greedy_4k", "greedy_4k")):
        for i, r in enumerate(ref[key]):
            if f"{prefix}{i}" not in ours:
                continue
            mine = ours[f"{prefix}{i}"]
            n = min(len(mine["tokens"][0]), len(r["ids"]))
            at = next((k for k in range(n) if mine["tokens"][0][k] != r["ids"][k]), None)
            if at is None:
                full += 1
                continue
            ok = r["margin"][at] <= 0.10
            bad += not ok
            print(f"{prefix}{i}: differs at {at} of {n}, reference margin {r['margin'][at]}, ours {mine['margins'][0][at]:.4f}{'' if ok else '  FAIL'}")
    r = {"identical": full, "diverged_at_large_margin": bad, "prompts": len(ours)}
    print(json.dumps(r))
    return r


def shared(out, name="shared"):
    ours = {x["name"]: x for x in lines(f"{out}/{name}.jsonl") if x["op"] == "run"}
    bad = 0
    for k, x in ours.items():
        if not k.startswith("shared"):
            continue
        p = ours["private" + k[len("shared"):]]
        same = x["tokens"] == p["tokens"]
        gap = max(abs(a - b) for u, v in zip(x["margins"], p["margins"]) for a, b in zip(u, v))
        solo = ours["private_c1"]["tokens"][0] == x["tokens"][0]
        bad += not same or not solo
        print(f"{k}: tokens equal to private {same}, largest margin gap {gap:.6f}, agent 0 equal to C=1 {solo}")
    solo = ours["long_private_c1"]
    for k in ("long_c1", "long_c6", "long_c16"):
        same = ours[k]["tokens"][0] == solo["tokens"][0] and ours[k]["margins"][0] == solo["margins"][0]
        bad += not same
        print(f"{k}: tokens and margins of agent 0 equal to a private copy {same}")
    print("shared:", "PASS" if not bad else "FAIL")


def snap(out):
    r = {x["name"]: x for n in ("snap", "snap_warm", "snap_damaged") for x in lines(f"{out}/{n}.jsonl") if x["op"] == "run"}
    same = lambda a, b, n: r[a]["tokens"][:n] == r[b]["tokens"][:n] and r[a]["margins"][:n] == r[b]["margins"][:n]
    ok = same("cold_c16", "warm_c16", 16) and same("cold_c16", "warm_c1", 1) and same("cold_c16", "damaged_c16", 16) and same("more_plain", "more_kept", 2)
    got = {k: (r[k]["restored"], r[k]["saved"]) for k in ("cold_c16", "warm_c16", "warm_c1", "more_kept", "damaged_c16")}
    ok = ok and got == {"cold_c16": (0, True), "warm_c16": (32768, False), "warm_c1": (32768, False), "more_kept": (32768, True), "damaged_c16": (0, True)}
    for k, x in r.items():
        print(f"{k}: prefix {x['prefix_ms']:.0f} ms, first token of all agents after {x['prefix_ms'] + x['first_ms']:.0f} ms, save {x.get('save_ms', 0):.0f} ms")
    cold, warm = (r[k]["prefix_ms"] + r[k]["first_ms"] for k in ("cold_c16", "warm_c16"))
    print(f"16 agents after {r['cold_c16']['prefix']} shared tokens: {cold:.0f} ms cold, {warm:.0f} ms from the file ({cold / warm:.1f} times), {r['warm_c16']['first_ms']:.0f} ms from memory ({cold / r['warm_c16']['first_ms']:.1f} times)")
    print("snap:", "PASS" if ok else "FAIL", got)


def replay(out):
    a, b = (x for x in lines(f"{out}/replay.jsonl") if x["op"] == "run")
    same = a["tokens"] == b["tokens"] and a["margins"] == b["margins"]
    print(f"{a['steps']} steps of {a['agents']} agents through graphs, {b['steps']} launched directly at first: tokens and margins equal {same}")
    print("replay:", "PASS" if same and a["steps"] == 64 and b["steps"] == 1 else "FAIL")


KERNELS = ("ctrl_down_t1 ctrl_down_t4 ctrl_up_t1 ctrl_up_t8 ctrl_blend mlp_down_t1 mlp_down_t4 mlp_up_t1 mlp_up_t8 mlp_blend proj_t1 proj_t4 proj_t8 pro shared wide own run merge "
           "wo_t1 wo_t4 wo_t8 mid router_t1 router_t4 router_t8 route group_8 group_32 up_t1 up_t4 act down_t1 down_t4 sum post post_summed fetch_next fetch_down proj_qkv_t1 proj_gate_t1 proj_qkv_t4 proj_gate_t4 "
           "embed head_t1 head_t4 head_t8 argmax").split()


def times(out, *names):
    """Where the time of a replayed step goes, from the clock stamps of a build with BC_INK_TIMES=1. Mean microseconds per
    kernel in layers with all keys and with a window, and the time without any kernel before it."""
    for name in names:
        t = np.fromfile(f"{out}/times_{name}.times", np.uint64).reshape(64, 48, 2)
        t[:, :, 0] = np.where(t[:, :, 1] > 0, ~t[:, :, 0], 0)
        ran = sorted((int(t[k, v, 0]), int(t[k, v, 1]), k, v) for k in range(64) for v in range(48) if t[k, v, 1])
        total, end = ran[-1][1] - ran[0][0], ran[0][0]
        rows = {}
        for a, b, k, v in ran:
            side = KERNELS[k].startswith("fetch")
            rows.setdefault(k, []).append((b - a, 0 if side else a - end, layer_of(v) % 6 == 5))
            if not side:
                end = max(end, b)
        print(f"{name}: {total / 1e3:.0f} us from the first start to the last end, {len(ran)} kernels")
        print(f"  {'kernel':13s}   n    full  window    gap   total")
        used = [np.unique(np.fromfile(f"{out}/times_{name}/{v}.ids", np.uint32)).size for v in range(48)] if os.path.exists(f"{out}/times_{name}/47.ids") else [0]
        print(f"  experts per visit: mean {np.mean(used):.1f}, most {max(used)}")
        for k in sorted(rows):
            x = rows[k]
            mean = lambda full: (lambda y: f"{sum(y) / len(y) / 1e3:7.2f}" if y else "      -")([d for d, _, f in x if f == full])
            print(f"  {KERNELS[k]:13s} {len(x):3d} {mean(True)} {mean(False)} {sum(g for _, g, _ in x) / len(x) / 1e3:6.2f} {sum(d for d, _, _ in x) / 1e3:7.0f}")


if __name__ == "__main__":
    {"jobs": jobs, "inject": inject, "trace": trace, "teacher": teacher, "greedy": greedy, "shared": shared, "replay": replay, "snap": snap, "times": times}[sys.argv[1]](*sys.argv[2:])

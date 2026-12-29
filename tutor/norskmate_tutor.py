#!/usr/bin/env python3
"""NorskMate tutor: correct a learner's Norwegian (Bokmal) sentence and explain the error, with vLLM.

The base model is used with a few-shot prompt (the same "Feil: ... / Riktig: ..." format as the
tutor benchmark). Modes:
  batch        correct the tutor benchmark sentences + a set of correct sentences, score the
               corrections against the references, and write a demo file with explanations
  speed        tokens/s for 1, 8 and 32 requests at the same time
  interactive  type a sentence, get the correction and the explanation (use with srun --pty)

Usage: python3 norskmate_tutor.py MODEL_DIR OUT_DIR [batch,speed | interactive]
"""
import json, os, sys, time

os.environ.setdefault("VLLM_ENABLE_V1_MULTIPROCESSING", "0")  # as in the course wordle-rl example
from vllm import LLM, SamplingParams

BENCH = "/cluster/projects/nn12345k/teams/tnn/tutor_benchmark"

# 1) exactly the prompt of eval_tutor.py, so the scores are comparable with the tutor benchmark
SHOTS = [("Hun har bodd i Bergen i to år siden.", "Hun har bodd i Bergen i to år."),
         ("Jeg drikker ikke melk fordi jeg ikke liker det ikke.", "Jeg drikker ikke melk fordi jeg ikke liker det."),
         ("Hunden vår liker leke ute i snøen.", "Hunden vår liker å leke ute i snøen."),
         ("Han har tre søsken og to katt.", "Han har tre søsken og to katter.")]
BENCH_PROMPT = "Rett feilen i setningen.\n\n" + "".join(f"Feil: {a}\nRiktig: {b}\n\n" for a, b in SHOTS)

# 2) tutor prompt with a short explanation, and one example without an error
TUTOR_SHOTS = [
    ("Hun har bodd i Bergen i to år siden.", "Hun har bodd i Bergen i to år.",
     "«i to år» already says how long; «siden» is only used for a point in time (for to år siden = two years ago)."),
    ("Hunden vår liker leke ute i snøen.", "Hunden vår liker å leke ute i snøen.",
     "After «liker» the infinitive needs «å»."),
    ("Vi skal reise til Tromsø i sommer.", "Vi skal reise til Tromsø i sommer.",
     "No error. The sentence is correct."),
    ("Han har tre søsken og to katt.", "Han har tre søsken og to katter.",
     "After a number above one the noun is plural: «en katt», «to katter»."),
]
TUTOR_PROMPT = ("Du er en norsklærer. Rett feilen i setningen og forklar kort på engelsk.\n\n"
                + "".join(f"Setning: {a}\nRiktig: {b}\nForklaring: {e}\n\n" for a, b, e in TUTOR_SHOTS))


# 3) prompt v2: an explicit yes/no decision, the no-error example first, and more varied explanations
TUTOR_SHOTS_V2 = [
    ("Vi skal reise til Tromsø i sommer.", "nei", "Vi skal reise til Tromsø i sommer.",
     "No error. The sentence is correct."),
    ("Om morgenen jeg drikker kaffe.", "ja", "Om morgenen drikker jeg kaffe.",
     "Word order (V2): when a sentence starts with something other than the subject, the verb comes before the subject."),
    ("Jeg vet at hun snakker ikke tysk.", "ja", "Jeg vet at hun ikke snakker tysk.",
     "In a subordinate clause (after «at»), «ikke» comes before the verb."),
    ("Han har en stor hus.", "ja", "Han har et stort hus.",
     "«hus» is neuter: «et hus», and the adjective gets -t: «et stort hus»."),
    ("Mange folk liker å gå på ski om vinteren.", "nei", "Mange folk liker å gå på ski om vinteren.",
     "No error. The sentence is correct."),
    ("Vi har besøkt mormor i går.", "ja", "Vi besøkte mormor i går.",
     "With a finished point in time like «i går», use the simple past (preteritum), not «har» + participle."),
    ("Hunden vår liker leke ute i snøen.", "ja", "Hunden vår liker å leke ute i snøen.",
     "After «liker» the infinitive needs «å»."),
]
TUTOR_PROMPT_V2 = ("Du er en norsklærer. Se om setningen har en feil. Hvis ja, rett den og forklar kort på engelsk.\n\n"
                   + "".join(f"Setning: {a}\nFeil: {f}\nRiktig: {b}\nForklaring: {e}\n\n" for a, f, b, e in TUTOR_SHOTS_V2))
PROMPT_VERSION = os.environ.get("PROMPT", "v1")


def tutor_prompt(s):
    if PROMPT_VERSION == "v2":
        return TUTOR_PROMPT_V2 + f"Setning: {s}\nFeil:"
    return TUTOR_PROMPT + f"Setning: {s}\nRiktig:"


def load_pairs():
    pairs = []
    for name in ("tutor_pairs_nob.jsonl", "tutor_pairs_nob_hard.jsonl"):
        for l in open(os.path.join(BENCH, name), encoding="utf-8"):
            if l.strip():
                p = json.loads(l)
                p["set"] = "hard" if "hard" in name else "basic"
                pairs.append(p)
    return pairs


def tutor_answer(text):
    """Parse 'Riktig: ...\\nForklaring: ...' from the generated continuation (v2 starts with 'ja'/'nei')."""
    lines = [l.strip() for l in text.strip().split("\n") if l.strip()]
    if PROMPT_VERSION == "v2":
        lines = [l[len("Riktig:"):].strip() if l.startswith("Riktig:") else l for l in lines[1:]]
    corr = lines[0] if lines else ""
    expl = ""
    for l in lines[1:]:
        if l.startswith("Forklaring:"):
            expl = l[len("Forklaring:"):].strip()
            break
    return corr, expl


def run_batch(llm, out_dir):
    pairs = load_pairs()
    greedy = SamplingParams(temperature=0.0, max_tokens=48, stop=["\n"])
    # a) benchmark-style correction of every learner sentence (comparable with eval_tutor.py)
    outs = llm.generate([BENCH_PROMPT + f"Feil: {p['incorrect']}\nRiktig:" for p in pairs], greedy)
    rows, score = [], {"basic": [0, 0], "hard": [0, 0]}
    for p, o in zip(pairs, outs):
        gen = o.outputs[0].text.strip()
        ok = int(gen == p["correct"])
        score[p["set"]][0] += ok
        score[p["set"]][1] += 1
        rows.append({"id": p["id"], "set": p["set"], "category": p["category"], "incorrect": p["incorrect"],
                     "reference": p["correct"], "model": gen, "exact": ok})
    with open(os.path.join(out_dir, "bench_corrections.jsonl"), "w", encoding="utf-8") as f:
        f.writelines(json.dumps(r, ensure_ascii=False) + "\n" for r in rows)
    # b) tutor demo: learner sentences (with error) and correct sentences (should stay unchanged)
    demo_in = [(p["incorrect"], p["correct"], True, p) for p in pairs[::5]]
    demo_in += [(p["correct"], p["correct"], False, p) for p in pairs[2::10]]
    tutor = SamplingParams(temperature=0.0, max_tokens=120, stop=["\n\n", "Setning:"])
    bench_sents = {p["incorrect"] for p in pairs} | {p["correct"] for p in pairs}
    assert not any(a in bench_sents for a, *_ in TUTOR_SHOTS_V2), "prompt example overlaps with the benchmark"
    outs = llm.generate([tutor_prompt(s) for s, _, _, _ in demo_in], tutor)
    demo, unchanged_ok, fixed_ok, expl_ok = [], [0, 0], [0, 0], [0, 0]
    for (s, ref, has_err, p), o in zip(demo_in, outs):
        corr, expl = tutor_answer(o.outputs[0].text)
        # explanation is at least consistent: "no error" exactly when the sentence was left unchanged
        expl_ok[0] += int(("No error" in expl) == (corr == s)); expl_ok[1] += 1
        if has_err:
            fixed_ok[0] += int(corr == ref); fixed_ok[1] += 1
        else:
            unchanged_ok[0] += int(corr == s); unchanged_ok[1] += 1
        demo.append({"sentence": s, "has_error": has_err, "reference": ref, "model_correction": corr,
                     "verdict": "Riktig!" if corr == s else "Rettet", "model_explanation": expl,
                     "reference_explanation": p.get("explanation", "") if has_err else "", "category": p["category"]})
    with open(os.path.join(out_dir, "tutor_demo.jsonl"), "w", encoding="utf-8") as f:
        f.writelines(json.dumps(r, ensure_ascii=False) + "\n" for r in demo)
    with open(os.path.join(out_dir, "tutor_demo.md"), "w", encoding="utf-8") as f:
        for r in demo:
            f.write(f"- **{r['sentence']}**\n  - NorskMate: {r['model_correction']} ({r['verdict']})\n"
                    f"  - Explanation: {r['model_explanation']}\n  - Reference: {r['reference']}\n")
    return {"bench_exact_basic": round(score["basic"][0] / score["basic"][1], 3),
            "bench_exact_hard": round(score["hard"][0] / score["hard"][1], 3),
            "n_basic": score["basic"][1], "n_hard": score["hard"][1],
            "tutor_fixed_exact": f"{fixed_ok[0]}/{fixed_ok[1]}",
            "tutor_correct_left_unchanged": f"{unchanged_ok[0]}/{unchanged_ok[1]}",
            "tutor_explanation_consistent": f"{expl_ok[0]}/{expl_ok[1]}", "prompt": PROMPT_VERSION}


def run_speed(llm):
    prompt = "Norge er et land i Nord-Europa. "
    sp = SamplingParams(temperature=0.8, max_tokens=128, ignore_eos=True)
    llm.generate([prompt], sp)  # warm-up
    res = {}
    for n in (1, 8, 32):
        t = time.time()
        outs = llm.generate([prompt] * n, sp)
        dt = time.time() - t
        toks = sum(len(o.outputs[0].token_ids) for o in outs)
        res[f"batch_{n}"] = {"seconds": round(dt, 2), "tokens": toks, "tokens_per_s": round(toks / dt, 1),
                             "tokens_per_s_per_request": round(toks / dt / n, 1)}
    return res


def interactive(llm):
    tutor = SamplingParams(temperature=0.0, max_tokens=120, stop=["\n\n", "Setning:"])
    print("NorskMate tutor. Skriv en setning (tom linje for å avslutte).")
    while True:
        try:
            s = input("> ").strip()
        except EOFError:
            break
        if not s:
            break
        corr, expl = tutor_answer(llm.generate([tutor_prompt(s)], tutor)[0].outputs[0].text)
        print("Riktig!" if corr == s else f"Rettet: {corr}")
        print(f"Forklaring: {expl}\n")


def main():
    model, out_dir = sys.argv[1], sys.argv[2]
    modes = (sys.argv[3] if len(sys.argv) > 3 else "batch,speed").split(",")
    os.makedirs(out_dir, exist_ok=True)
    t0 = time.time()
    llm = LLM(model=model, dtype="bfloat16", max_model_len=2048,
              gpu_memory_utilization=float(os.environ.get("GPU_MEM", "0.85")),
              quantization=os.environ.get("QUANT") or None)
    summary = {"model": model, "quantization": os.environ.get("QUANT") or "none (bf16)",
               "load_seconds": round(time.time() - t0, 1)}
    if "interactive" in modes:
        interactive(llm)
        return
    if "batch" in modes:
        summary.update(run_batch(llm, out_dir))
    if "speed" in modes:
        summary["speed"] = run_speed(llm)
    with open(os.path.join(out_dir, "summary.json"), "w") as f:
        json.dump(summary, f, indent=1, ensure_ascii=False)
    print(json.dumps(summary, indent=1, ensure_ascii=False))


if __name__ == "__main__":
    main()

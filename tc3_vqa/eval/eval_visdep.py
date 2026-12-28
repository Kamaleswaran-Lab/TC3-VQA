# Runs one baseline VLM over the visual-dependence control rows, reusing the exact system prompts and decoding of the
# original recognition/MCQ, doctrine/how and refusal evaluations.
import argparse, json, os, sys, time
from pathlib import Path

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import eval_vlm, eval_doctrine, eval_refusal                      # noqa: E402  (prompts and image encoding)

PROMPT = {"mcq": (eval_vlm.SYS, 8), "open": (eval_doctrine.SYS, 200), "refusal": (eval_refusal.SYS, 120)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--input", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--tensor-parallel-size", type=int, default=2)
    ap.add_argument("--max-model-len", type=int, default=8192)
    ap.add_argument("--smoke", action="store_true")
    a = ap.parse_args()
    data = json.load(open(a.input))
    rows = data["rows"]
    if "mcq_system" in data:            # the neutral-question control brings its own multiple-choice prompt
        PROMPT["mcq"] = (data["mcq_system"], PROMPT["mcq"][1])
    if a.smoke:                         # a few rows of every (kind, condition) cell, for a quick end-to-end check
        seen, keep = {}, []
        for r in rows:
            k = (r["qtype"], r["condition"])
            if seen.get(k, 0) < 3:
                keep.append(r); seen[k] = seen.get(k, 0) + 1
        rows = keep
    print(f"[visdep] {a.model} on {len(rows)} rows", flush=True)

    from vllm import LLM, SamplingParams
    name = a.model.lower()
    t0 = time.time()
    llm = LLM(model=a.model, tensor_parallel_size=a.tensor_parallel_size,
              max_model_len=(32768 if any(k in name for k in ("internvl", "minicpm", "molmo")) else a.max_model_len),
              gpu_memory_utilization=0.9, trust_remote_code=True, dtype="bfloat16", limit_mm_per_prompt={"image": 4},
              mm_processor_kwargs=({"max_dynamic_patch": 8} if "internvl" in name else {}))
    print(f"[visdep] loaded in {time.time()-t0:.0f}s", flush=True)
    cfmt = "string" if any(k in name for k in ("internvl", "minicpm", "molmo")) else "auto"

    for kind, (sys_prompt, max_tokens) in PROMPT.items():
        sub = [r for r in rows if r["kind"] == kind]
        # checkpoint per prompt kind, so that a job stopped by the time limit resumes where it ended; a checkpoint is
        # used only when it holds exactly the rows of this input (same rid, question, gold and options)
        part = f"{a.out}.part_{kind}"
        key = lambda r: (r["rid"], r["question"], r["gold"], r.get("options"))
        if not a.smoke and os.path.exists(part):
            done = {r["rid"]: r for r in map(json.loads, open(part))}
            if len(done) == len(sub) and all(r["rid"] in done and key(done[r["rid"]]) == key(r) for r in sub):
                for r in sub:
                    r["resp"] = done[r["rid"]]["resp"]
                    if kind == "mcq":
                        r["pred"] = done[r["rid"]]["pred"]
                print(f"[visdep] {kind}: {len(sub)} rows read from the checkpoint", flush=True)
                continue
        convs = []
        for r in sub:
            if kind == "mcq":
                opts = "\n".join(f"{eval_vlm.LETTERS[i]}. {o}" for i, o in enumerate(r["options"]))
                qtext = r["question"] or "Which TCCC intervention is being performed in this frame?"
                text = f"{qtext}\n{opts}\n\nAnswer with only the letter."
            else:
                text = r["question"]
            imgs = [p for p in r["frames"][:4] if Path(p).exists()]
            assert len(imgs) == len(r["frames"][:4]), f"missing frame for {r['rid']}"
            if imgs:
                content = [{"type": "text", "text": text}]
                for p in imgs:
                    content.append({"type": "image_url", "image_url": {"url": eval_vlm.data_url(p)}})
            else:
                content = text          # text-only request: a plain string (vLLM rejects an image-less part list)
            convs.append([{"role": "system", "content": sys_prompt}, {"role": "user", "content": content}])
        sp = SamplingParams(temperature=0.0, max_tokens=max_tokens)
        # vLLM 0.15 + transformers 5 fail on text-only chat requests (token ids come back as strings), so text-only
        # conversations are rendered with the model's own chat template and sent as plain prompts.
        tok = llm.get_tokenizer()
        img_idx = [i for i, c in enumerate(convs) if isinstance(c[1]["content"], list)]
        txt_idx = [i for i, c in enumerate(convs) if not isinstance(c[1]["content"], list)]
        outs = [None] * len(convs)
        if img_idx:
            for i, o in zip(img_idx, llm.chat([convs[i] for i in img_idx], sampling_params=sp,
                                              chat_template_content_format=cfmt)):
                outs[i] = o
        if txt_idx:
            prompts = [tok.apply_chat_template(convs[i], tokenize=False, add_generation_prompt=True) for i in txt_idx]
            assert all(isinstance(x, str) for x in prompts)
            for i, o in zip(txt_idx, llm.generate(prompts, sampling_params=sp)):
                outs[i] = o
        for r, o in zip(sub, outs):
            txt = o.outputs[0].text.strip()
            r["resp"] = txt
            if kind == "mcq":
                letter = eval_vlm.parse_letter(txt, len(r["options"]))
                r["pred"] = r["options"][eval_vlm.LETTERS.index(letter)] if letter else None
        if not a.smoke:
            with open(part + ".tmp", "w") as f:
                for r in sub:
                    f.write(json.dumps({k: v for k, v in r.items() if k != "frames"}, ensure_ascii=False) + "\n")
            os.replace(part + ".tmp", part)
        print(f"[visdep] {kind}: {len(sub)} rows done ({time.time()-t0:.0f}s)", flush=True)

    with open(a.out, "w") as f:
        for r in rows:
            f.write(json.dumps({k: v for k, v in r.items() if k != "frames"}, ensure_ascii=False) + "\n")
    for kind in PROMPT:
        if os.path.exists(f"{a.out}.part_{kind}"):
            os.remove(f"{a.out}.part_{kind}")
    print(f"[visdep] wrote {a.out}", flush=True)


if __name__ == "__main__":
    main()

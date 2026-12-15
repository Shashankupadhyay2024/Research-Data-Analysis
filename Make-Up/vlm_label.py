"""
Make-up project: label BRISC MRI scans with a local vision LLM - Brain Tumor Detection project
A vision-language model (default: Qwen2.5-VL 3B, run locally with Ollama) looks at each
of the 300 TEST scans from our final project and answers, as JSON:
    {"tumor": true/false, "tumor_type": "glioma|meningioma|pituitary|none",
     "tumor_probability": 0-100, "reason": "one sentence"}
No training at all: the model only sees the prompt (and, for --prompt fewshot,
4 labeled example scans from the TRAINING set). Every answer is saved, so the run can
be stopped and resumed, and the saved outputs can be handed in.

Needs Ollama running on this computer (https://ollama.com) and the model pulled:
        ollama pull qwen2.5vl:3b
Run:    python Make-Up/vlm_label.py --prompt simple
        python Make-Up/vlm_label.py --prompt guided
        python Make-Up/vlm_label.py --prompt fewshot
        python Make-Up/vlm_label.py --prompt simple --limit 20      (quick test)
Output: Make-Up/Results/vlm_<prompt>_outputs.jsonl  (one line per scan: answer, raw text, time)
"""
import argparse
import base64
import io
import json
import os
import time
import urllib.error
import urllib.request
from glob import glob

import numpy as np
import pandas as pd
from PIL import Image

HERE = os.path.dirname(os.path.abspath(__file__))  # folder this script is in
ROOT = os.path.join(HERE, "..")
RESULTS = os.path.join(HERE, "Results")              # Make-Up/Results (kept apart from the final project)
os.makedirs(RESULTS, exist_ok=True)

p = argparse.ArgumentParser()
p.add_argument("--prompt", choices=["simple", "guided", "fewshot"], required=True)
p.add_argument("--model", default="qwen2.5vl:3b", help="any Ollama vision model, e.g. gemma3:4b")
p.add_argument("--limit", type=int, default=None, help="only the first N test scans (quick test)")
p.add_argument("--size", type=int, default=448, help="scans are resized to size x size pixels")
p.add_argument("--host", default="http://localhost:11434", help="where Ollama is running")
p.add_argument("--images", default=os.path.join(ROOT, "brisc"), help="folder with the original BRISC .jpg files")
args = p.parse_args()

# The answer must follow this JSON schema (Ollama "structured outputs"), so it can always be read
SCHEMA = {
    "type": "object",
    "properties": {
        "tumor": {"type": "boolean"},
        "tumor_type": {"type": "string", "enum": ["glioma", "meningioma", "pituitary", "none"]},
        "tumor_probability": {"type": "integer", "minimum": 0, "maximum": 100},
        "reason": {"type": "string"},
    },
    "required": ["tumor", "tumor_type", "tumor_probability", "reason"],
}


# LOAD THE SAME TEST SCANS AS THE FINAL PROJECT (same order as the other models' predictions)
d = np.load(os.path.join(ROOT, "BRISC Data", "brisc_prepped.npz"), allow_pickle=True)
files, y_test, tumor_test = d["files_test"], d["y_test"], d["tumor_test"]
paths = {os.path.splitext(os.path.basename(f))[0]: f
         for f in glob(os.path.join(args.images, "**", "*.jpg"), recursive=True)}
missing = [f for f in files if f not in paths]
if missing:
    raise SystemExit(f"{len(missing)} test scans not found under {os.path.abspath(args.images)} "
                     f"(e.g. {missing[0]}.jpg). The original images are needed (see README).")
todo = list(range(len(files)))[: args.limit] if args.limit else list(range(len(files)))
prompt = open(os.path.join(HERE, "prompts", f"{args.prompt}.txt"), encoding="utf-8").read().strip()


def image_b64(path):
    """Original scan -> RGB, resized to size x size, JPEG, base64 (what Ollama expects)."""
    img = Image.open(path).convert("RGB").resize((args.size, args.size), Image.BICUBIC)
    buf = io.BytesIO()
    img.save(buf, format="JPEG", quality=90)
    return base64.b64encode(buf.getvalue()).decode()


def ollama(path, payload=None, timeout=600):
    req = urllib.request.Request(args.host + path, data=json.dumps(payload).encode() if payload else None,
                                 headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read())


# CHECK OLLAMA + MODEL
try:
    names = [m["name"] for m in ollama("/api/tags")["models"]]
except (urllib.error.URLError, ConnectionError):
    raise SystemExit(f"Can't reach Ollama at {args.host}. Start it (open the Ollama app, or run: ollama serve)")
if not any(n == args.model or n.split(":")[0] == args.model for n in names):
    raise SystemExit(f"Model {args.model} isn't downloaded yet. Run: ollama pull {args.model}")


# FEW-SHOT EXAMPLES: one labeled TRAINING scan per class, shown before the real question
examples, example_files = [], []
if args.prompt == "fewshot":
    csv = pd.read_csv(os.path.join(ROOT, "BRISC Data", "brisc_images.csv"))
    train = csv[csv["split"] == "train"]
    for t, reason in (("glioma", "An irregular mass inside the brain tissue."),
                      ("meningioma", "A round, bright mass attached to the brain's outer lining."),
                      ("pituitary", "A mass at the base of the brain in the pituitary region."),
                      ("none", "Normal brain anatomy with no abnormal mass.")):
        f = train[train["tumor_type"] == (t if t != "none" else "no_tumor")].sort_values("file")["file"].iloc[0]
        answer = {"tumor": t != "none", "tumor_type": t, "tumor_probability": 100 if t != "none" else 0,
                  "reason": reason}
        example_files.append(f)
        examples += [{"role": "user", "content": prompt, "images": [image_b64(paths[f])]},
                     {"role": "assistant", "content": json.dumps(answer)}]
    print("Few-shot examples (training scans): " + ", ".join(example_files))


# RESUME: skip scans already answered in an earlier (stopped) run
out_path = os.path.join(RESULTS, f"vlm_{args.prompt}_outputs.jsonl")
done = set()
if os.path.exists(out_path):
    for line in open(out_path, encoding="utf-8"):
        r = json.loads(line)
        if r["model"] == args.model and r["size"] == args.size:
            done.add(r["file"])
todo = [i for i in todo if files[i] not in done]
print(f"Model {args.model} | prompt '{args.prompt}' | {len(done)} done before, {len(todo)} to go")


# ASK THE MODEL ABOUT EVERY TEST SCAN
t_start = time.time()
with open(out_path, "a", encoding="utf-8") as out:
    for k, i in enumerate(todo, 1):
        messages = examples + [{"role": "user", "content": prompt, "images": [image_b64(paths[files[i]])]}]
        t0 = time.time()
        try:
            r = ollama("/api/chat", {"model": args.model, "messages": messages, "stream": False,
                                     "format": SCHEMA, "keep_alive": "15m",
                                     "options": {"temperature": 0, "seed": 0, "num_predict": 200}})
            raw = r["message"]["content"]
        except Exception as e:  # noqa: BLE001  (keep going; the scan counts as unanswered)
            raw = f"ERROR: {e}"
        seconds = time.time() - t0
        try:
            ans = json.loads(raw)
            ok = isinstance(ans.get("tumor"), bool)
        except (json.JSONDecodeError, AttributeError):
            ans, ok = {}, False
        rec = {"file": str(files[i]), "true_label": int(y_test[i]), "true_type": str(tumor_test[i]),
               "model": args.model, "prompt": args.prompt, "size": args.size, "parsed": ok,
               "tumor": ans.get("tumor"), "tumor_type": ans.get("tumor_type"),
               "tumor_probability": ans.get("tumor_probability"), "reason": ans.get("reason"),
               "raw": raw, "seconds": round(seconds, 2)}
        out.write(json.dumps(rec) + "\n")
        out.flush()
        said = ("tumor" if rec["tumor"] else "no tumor") if ok else "NO ANSWER"
        right = "ok" if ok and int(rec["tumor"]) == int(y_test[i]) else "WRONG"
        eta = (time.time() - t_start) / k * (len(todo) - k)
        print(f"[{k:3d}/{len(todo)}] {tumor_test[i]:<11} -> {said:<9} ({rec['tumor_type']}) {right:<5} "
              f"{seconds:4.1f}s  ~{eta / 60:.0f} min left")

print(f"\nSaved -> Make-Up/Results/vlm_{args.prompt}_outputs.jsonl")

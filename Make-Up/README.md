# Make-up project: a vision LLM labels the MRI scans (extension of the final project)

**Question:** with **no training at all**, can a general-purpose vision-language model
(a "large AI model" that reads images and text) tell whether a brain MRI slice shows a tumor,
and which type? How does it compare with the models we trained in the final project?

**What's new compared with the final project:**
- **A large model with zero training.** Qwen2.5-VL (3B), run locally with Ollama, labels test scans only from a prompt.
- **Two prompting strategies:**
  - a plain question
  - a radiology-guided prompt

  An optional third strategy shows 4 labeled example scans in the chat first (few-shot).
- **A new question:** the LLM also names the tumor type (glioma / meningioma / pituitary / none). The final project only answered tumor vs. no tumor.
- **Explained answers:** every answer comes with the model's own one-sentence reason, so we can see *why* it fails.

It uses test scans from the final project (a balanced sample of 60 by default), so the trained models (HOG + SVM, Small CNN, EfficientNet-B0), scored on the same scans, are the baseline.

## Files

Everything for the make-up project lives in this `Make-Up/` folder (git branch `Make-Up`).
It only *reads* the final project's data (`BRISC Data/`, `brisc/`) and predictions (`Results/`).

```
Make-Up/
├── vlm_label.py        # sends each test scan to the LLM, saves every answer
├── compare_vlm.py      # scores the LLM vs. the trained models, makes the charts
├── prompts/            # the exact prompts (simple, guided, fewshot)
└── Results/
    ├── vlm_simple_outputs.jsonl    # saved model outputs: one line per scan
    ├── vlm_guided_outputs.jsonl    #   (answer, tumor type, probability, reason,
    ├── vlm_fewshot_outputs.jsonl   #    raw text, seconds)
    ├── vlm_results.txt             # report card with every number
    ├── vlm_summary.json            # same numbers as JSON
    ├── vlm_comparison.png          # trained models vs. LLM prompts
    ├── vlm_type_confusion.png      # tumor type: truth vs. what the LLM said
    └── vlm_failures.png            # scans the LLM got wrong + its own reason
```

## Run it (Mac)

You need [Ollama](https://ollama.com) installed (`brew install ollama`, or the app). From the project folder, with `.venv` active:

```bash
(curl -s localhost:11434 >/dev/null || (ollama serve >/dev/null 2>&1 &)) && sleep 3 && ollama pull qwen2.5vl:3b && python Make-Up/vlm_label.py && python Make-Up/compare_vlm.py
```

- **What it runs:** a balanced sample of **60 test scans** (10 glioma, 10 meningioma, 10 pituitary, 30 no tumor) with the plain and guided prompts.
- **Time:** about **5 minutes**, plus a one-time ~3 GB model download. The script shows the minutes left.
- **Stopping:** Ctrl+C stops it; rerunning skips the scans already answered.
- **Optional extras (slower):**
  - `python Make-Up/vlm_label.py --prompt fewshot` adds the 4-example prompt.
  - `--sample 0` uses all 300 test scans.

**How it works:**
- Every answer is forced into JSON with Ollama's structured outputs:
  `{"tumor": true/false, "tumor_type": ..., "tumor_probability": 0-100, "reason": ...}`
- It runs at temperature 0 with a fixed seed, at 336x336 pixels.
- If the model ever gives no usable answer, the scan counts as "no tumor".
- The trained models are scored on the same 60 scans, so the comparison is fair.

The BRISC images are de-identified public research data (CC BY 4.0), and the model runs locally, so no scans are sent to any online service.

# Prompts

Every scan is sent to the vision model with one of these prompts, plus a JSON schema
(in `vlm_label.py`) that forces the answer into this shape:

    {"tumor": true/false, "tumor_type": "glioma|meningioma|pituitary|none",
     "tumor_probability": 0-100, "reason": "one sentence"}

- `simple.txt`  - the plain question, no extra knowledge (zero-shot)
- `guided.txt`  - the same question plus a short description of what each tumor type looks like on MRI (zero-shot, guided)
- `fewshot.txt` - the plain question, but the chat first shows 4 labeled example scans from the TRAINING set
  (one glioma, one meningioma, one pituitary, one healthy) with their correct answers (few-shot, in-context)

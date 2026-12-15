# AI tools used in the make-up project

| Tool | What we used it for |
|---|---|
| **Claude** (Anthropic, Claude app) | Helped plan the experiment; wrote the code (`vlm_label.py`, `compare_vlm.py`, `failure_analysis.py`) and the prompts in `prompts/`; drafted the report text and figure layout; checked every reference against the original papers. We reviewed all code and can explain it. |
| **Qwen2.5-VL 3B** (Alibaba Qwen team), run locally with **Ollama** | The large model being studied. It labeled the 60 MRI test slices (tumor or not, tumor type, probability, reason). Its saved answers are in `Results/vlm_*_outputs.jsonl`. |

**Where the numbers come from:**
- `vlm_label.py` and `compare_vlm.py` ran on our own laptop.
- `failure_analysis.py` reads those saved outputs.
- The baseline predictions come from our final project's trained models.

No number in the report was stated by an AI model without being computed by this code.

**Privacy:** BRISC is a public, de-identified research dataset (CC BY 4.0). Qwen2.5-VL ran locally, so no MRI images were sent to any online service.

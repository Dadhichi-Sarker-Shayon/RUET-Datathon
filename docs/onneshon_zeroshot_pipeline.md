# Best-Ever Zero-Shot Pipeline & Per-Model Bake-Off Guide (Onneshon 2K27)

> [!IMPORTANT]
> Designed specifically for **Kaggle `T4×2` (`sm_75`, 2×16 GB VRAM, `float16`, `sdpa`)** and our **6,923-QA audit** (~28–30% OCR, ~26% spatial, ~21% flora/fauna + 83 Latin binomial Qs, ~12% 2-hop knowledge). Every model is benchmarked on the **exact same locked 500-sample stratified validation set** before any fine-tuning or ensembling.

---

## 1. Universal Zero-Shot Pipeline (What Maximizes Accuracy Without Training)

Standard `model.generate()` zero-shot leaves **5–12% accuracy** on the table. Use this 6-stage zero-shot recipe for every VLM:

### Stage A — Defensive High-Res Image Preprocessing
- Always apply `ImageOps.exif_transpose(img).convert("RGB")` (fixes `RGBA`, `P`, `CMYK`, `L` images found in our EDA).
- Cap max side to **`1536px`** (or **`2048px`** on OCR-flagged images) using `Image.Resampling.LANCZOS` so the `6557×4371` test outlier never OOMs while keeping `1200×799` Bangla signs razor-sharp.

### Stage B — Culture-Grounded Bangla Prompt (Validated by BanglaProtha)
BanglaProtha proved culture-specific framing outperforms vanilla zero-shot on every ≥7B multilingual VLM. Always place the **image BEFORE text** (mandatory best practice for Gemma 4 and clean for all others):

```text
আপনি বাংলাদেশের সংস্কৃতি, ইতিহাস, ভূগোল, প্রাকৃতিক বৈচিত্র্য, দৈনন্দিন জীবন এবং বাংলা লেখা পাঠে পারদর্শী একজন ভিজ্যুয়াল-ল্যাঙ্গুয়েজ বিশেষজ্ঞ।
ছবিটি মনোযোগ দিয়ে পর্যবেক্ষণ করুন—বিশেষ করে সূক্ষ্ম দৃশ্যমান তথ্য, বাম-ডান অবস্থান, এবং ছবিতে থাকা যেকোনো বাংলা বা ইংরেজি লেখা।
নিচের প্রশ্ন এবং পাঁচটি বিকল্প (A, B, C, D, E) পড়ে কেবল সবচেয়ে সঠিক বিকল্পটির ইংরেজি অক্ষর (A, B, C, D অথবা E) নির্বাচন করুন। অন্য কোনো ব্যাখ্যা লিখবেন না।

প্রশ্ন: {question_bn}
A. {opt0}
B. {opt1}
C. {opt2}
D. {opt3}
E. {opt4}

সঠিক উত্তর:
```

> [!TIP]
> For **compact models (`MiniCPM-V-4.7-1B`)**, BanglaProtha showed verbose system instructions can hurt small capacity — ablate a **short prompt** (`প্রশ্ন: ...\nA. ...\nসঠিক উত্তর:`) on MiniCPM-V-4.7-1B alongside the cultural prompt!

### Stage C — Tokenizer-Safe Next-Token Logit Extraction (`forward()`, NOT `generate()`)
A single `model(**inputs)` forward pass is **4–5× faster** than `.generate()` AND returns exact calibrated probabilities over `A–E`.
- **Critical bug fix across Qwen / Gemma / InternVL / Ovis / MiniCPM:** Tokenizers differ on whether `"A"` or `" A"` (with leading space) follows `সঠিক উত্তর:`. At model load, build a per-letter token-ID list `LETTER_IDS[c]` containing all single-token encodings of `[c, f" {c}"]`, then pool with **LogSumExp**:
  $$z_c = \log \sum_{t \in \mathcal{T}_c} \exp(\text{logits}[-1, t]), \quad p = \text{softmax}(z_A, z_B, z_C, z_D, z_E)$$

### Stage D — Dual Option-Order Debiasing (Zero Extra Training)
Run **3 balanced option permutations** per validation sample:
```python
PERMS = [
    [0, 1, 2, 3, 4],  # Identity (Pass 0)
    [2, 4, 1, 0, 3],  # Balanced shift 1
    [4, 3, 2, 1, 0],  # Reversed
]
```
For each sample, map log-probabilities back to original option identity via `inv_perm` and compute:
1. **1-Pass Raw** (Pass 0 only)
2. **1-Pass PriDe Debiased** (estimate systematic letter prior $\hat{q}$ from the 3-perm calibration matrix, then divide $P_{\text{obs}} / \hat{q}$ — lets you run **1-pass fast inference** on easy test items with debiasing!)
3. **3-Perm Semantic Average** ($\text{softmax}(\frac{1}{3}\sum_m \log p^{(m)}_{\text{unperm}})$) + **`perm_stable`** boolean (True if all 3 permutations pick the exact same semantic option).

### Stage E — Adaptive Resolution & Selective Thinking (`enable_thinking=True`)
- **Adaptive visual budget:** Detect OCR or spatial cues via our fast Bangla regex (`is_ocr_or_spatial`). Give those images the model's **high-resolution visual budget** (e.g., Gemma 4 `max_soft_tokens=1120`, Qwen3.5 `max_pixels=1536*28*28`); keep simpler scenes at medium budget (`560` / `1024*28*28`) to save 40% runtime.
- **Selective Thinking Gate (Huge Zero-Shot Boost on the 12% 2-Hop Slice!):**
  - Run `enable_thinking=False` (1-pass logit scoring) on 100% of samples.
  - Trigger `enable_thinking=True` (`max_new_tokens=384`, `do_sample=False`) **ONLY** when:
    - `is_2hop_knowledge == True` **OR**
    - `max_prob < 0.72` **OR** `perm_stable == False` (~20–30% of samples).
  - Parse the final letter defensively (regex `(?<![A-Z])[ABCDE](?![A-Z])` on the answer section after `</think>` / `processor.parse_response()`). On bake-off CV, compare `direct_logit` vs `selective_thinking` per slice so we keep thinking **only** where it genuinely beats logit scoring!

### Stage F — Dual-T4 Data Parallelism (`DP=2`)
Never use `device_map="auto"` for ≤12B 4-bit models on Kaggle `T4×2` — splitting one 9B model across two PCIe T4s adds communication lag. Instead, spawn **2 worker processes** (`CUDA_VISIBLE_DEVICES=0` for even indices, `CUDA_VISIBLE_DEVICES=1` for odd indices, `device_map={"": 0}`) for **true 2.0× speed**!

---

## 2. Exact Per-Model Optimal Zero-Shot Settings (Kaggle T4 `sm_75`)

> [!WARNING]
> **Universal Kaggle T4 Rule:** Always override `torch_dtype=torch.bfloat16` from HF cards to **`torch.float16`** (`bnb_4bit_compute_dtype=torch.float16`, `load_in_4bit=True`, `bnb_4bit_quant_type="nf4"`, `bnb_4bit_use_double_quant=True`) and **`attn_implementation="sdpa"`**.

| Model ID | Loader Class | Optimal Image Resolution Knob | Thinking Knob | Prompt Style | Est. T4×2 Speed (1-pass) |
|---|---|---|---|---|---|
| **`Qwen/Qwen3.5-9B`** *(fallback: `Qwen3-VL-8B-Instruct`)* | `AutoModelForMultimodalLM` | `min_pixels=256*28*28`, `max_pixels=1024*28*28` (std) / **`1536*28*28`** (OCR/spatial) | `apply_chat_template(..., enable_thinking=False/True)` | Full Bangla cultural prompt | ~0.4–0.6 s/img (DP=2) |
| **`google/gemma-4-12B-it`** *(fallback: `gemma-3-12b-it`)* | `AutoModelForMultimodalLM` (`transformers>=5.15`) | **`max_soft_tokens=560`** (std) / **`1120`** (OCR/spatial) *(NEVER leave default 280!)* | `apply_chat_template(..., enable_thinking=False/True)` + `processor.parse_response()` | Full Bangla cultural prompt (**image BEFORE text**) | ~0.7–1.0 s/img (DP=2) |
| **`google/gemma-4-E4B-it`** | `AutoModelForMultimodalLM` | **`max_soft_tokens=560`** (std) / **`1120`** (OCR/spatial) | Same as Gemma-4-12B | Full Bangla cultural prompt (**image BEFORE text**) | ~0.25–0.4 s/img (DP=2) |
| **`OpenGVLab/InternVL3_5-8B-HF`** | `AutoModelForMultimodalLM` (`trust_remote_code=True`) | Native dynamic tiling (ViR); pass RGB capped at `1536px` | Direct logit (no thinking flag) | Full Bangla cultural prompt | ~0.5–0.7 s/img (DP=2) |
| **`ovis-community/ovis-2.5-9B`** *(HF wrapper for `AIDC-AI/Ovis2.5-9B`)* | `AutoModelForImageTextToText` | Native-resolution ViT (pass RGB capped at `1536px`) | `apply_chat_template(..., enable_thinking=False/True)` | Full Bangla cultural prompt | ~0.5–0.7 s/img (DP=2) |
| **`openbmb/MiniCPM-V-4.7-1B`** | `AutoModelForImageTextToText` (`attn_implementation="sdpa"`) | Native Canvas M-RoPE (pass RGB capped at `1344px`) | **`chat_template_kwargs={"enable_thinking": False}`** | Test **short** vs **cultural** Bangla prompt | ~0.12–0.2 s/img (DP=2) |
| **`imageomics/bioclip-2`** *(Biology Specialist)* | `open_clip.create_model_and_transforms("hf-hub:imageomics/bioclip-2")` | Standard 224px + center/multi-crop | N/A (cosine similarity) | Zero-shot prompt templates: `"a photo of {latin_or_en_species}"` over the 5 options (run on Latin/flora/fauna slice!) | **~0.03 s/img** |
| **`hasanmdsadadul/PaddleOCR-VL-1.6-Bangla`** vs **`nvidia/Nemotron-3.5-Parse`** *(OCR Sidecars)* | HF `AutoModel` / `PaddleOCR` | Full image (`1536–2048px`) + **`DBNet++` text-box crops** (+15% pad) | N/A | Evaluate two ways: (1) direct OCR-to-option edit/Jaccard match accuracy on 1-hop OCR slice, (2) accuracy delta when injected into `Qwen3.5-9B` prompt | ~0.2–0.4 s/img |

---

## 3. Exact Bake-Off Matrix & Comparison Metrics (How We Pick the Standouts)

Run EVERY model on the **same locked 500-sample stratified split** (`val_bakeoff_500.csv`, stratified across our 15 QA primary types × 5 answer letters) and log a standardized per-sample parquet/JSONL file:

```json
{
  "id": "train_00133",
  "model": "Qwen/Qwen3.5-9B",
  "primary_type": "2HOP_OCR_TO_KNOWLEDGE",
  "gold": "E",
  "probs_raw": [0.02, 0.05, 0.03, 0.08, 0.82],
  "probs_pride": [0.02, 0.04, 0.03, 0.07, 0.84],
  "probs_3perm": [0.01, 0.03, 0.02, 0.05, 0.89],
  "perm_stable": true,
  "pred_think": "E",
  "latency_sec": 0.48,
  "peak_vram_gb": 6.4
}
```

### Decision Metrics Computed Automatically After Each Model Finishes
1. **Overall Accuracy** (Raw 1-pass vs PriDe 1-pass vs 3-Perm vs Selective Thinking) + **95% Bootstrap CI** + **McNemar's paired test** vs #1 baseline.
2. **Per-Slice Accuracy Matrix** (rows = models, cols = `1HOP_OCR`, `2HOP_OCR`, `2HOP_VISUAL`, `FLORA_FAUNA`, `BIO_LATIN`, `LOCAL_CRAFT`, `SPATIAL_ACTION`, `COLOR_ATTIRE`, `COUNTING`, `CULTURE_REL`, `CELEB_ID`) — immediately exposes *which model wins which slice*.
3. **Oracle / Pairwise Complementarity Matrix** (`P(Model A right OR Model B right)` + simple probability-average ensemble accuracy of every pair/triple) — proves which models genuinely add **ensemble diversity** vs just duplicating errors.
4. **Calibration (NLL & ECE)** & **Positional Bias (Letter Distribution + 3-Perm Flip Rate)**.
5. **10k Hidden-Test Runtime Projection** (`latency_sec × 10,000 / 3600` hours on `T4×2`) — hard-gates any model that would jeopardize the 12-hour Stage-2 limit.

---

## 4. Recommended Zero-Shot Run Order on Kaggle

1. **Run 0 (Local, 10 seconds):** Generate locked `folds.csv` (5-fold stratified by 15 QA types × answer letter) + `val_bakeoff_500.csv` (Fold 0 stratified 500 samples).
2. **Run 1 (Kaggle T4×2, ~15 min):** `Qwen/Qwen3.5-9B` (1-pass + 3-perm + selective thinking on 500 val) + immediately verify full test inference & submit clean Baseline #1 to Kaggle LB.
3. **Run 2 (Kaggle T4×2, ~25 min):** `google/gemma-4-12B-it` (`max_soft_tokens=560/1120`, 1-pass + 3-perm + selective thinking on same 500 val).
4. **Run 3 (Kaggle T4×2, ~20 min):** `google/gemma-4-E4B-it` + `openbmb/MiniCPM-V-4.7-1B` (same 500 val; also decides best QLoRA base!).
5. **Run 4 (Kaggle T4×2, ~25 min):** `OpenGVLab/InternVL3_5-8B-HF` vs `ovis-community/ovis-2.5-9B` (same 500 val; keep the 1 winner!).
6. **Run 5 (Kaggle T4×2, ~10 min):** Specialist zero-shot evals — `imageomics/bioclip-2` (on flora/fauna/Latin slice) + `PaddleOCR-VL-1.6-Bangla` vs `Nemotron-3.5-Parse` (on OCR slice + re-prompting top VLM).
7. **Compare Dashboard:** Run our local analysis script on all saved `preds_*.jsonl` files → inspect per-slice winners, McNemar p-values, and pairwise ensemble gains → promote only the true standouts to OCR+RAG+QLoRA+Stacking!

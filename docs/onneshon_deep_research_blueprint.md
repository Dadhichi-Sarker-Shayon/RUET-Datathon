# Onneshon (RUET CSE Fest 2k27 AI Datathon) — Deep Technical Research Blueprint

> [!IMPORTANT]
> This blueprint synthesizes live web research (as of **December 5, 2026**), our full EDA of [train.jsonl](file:///G:/My%20Drive/RUET%20Datathon/data/ruet-cse-fest-2-k-27-datathon/train.jsonl) (2,976 rows) and [test.jsonl](file:///G:/My%20Drive/RUET%20Datathon/data/ruet-cse-fest-2-k-27-datathon/test.jsonl) (3,947 rows), the [Rulebook](file:///G:/My%20Drive/RUET%20Datathon/info/RUET%20CSE%20Fest%202k27%20AI%20Datathon%20Rulebook.docx), [info.txt](file:///G:/My%20Drive/RUET%20Datathon/info/info.txt), [WACV_26__BanglaProtha.PDF](file:///G:/My%20Drive/RUET%20Datathon/info/WACV_26__BanglaProtha.PDF), and [tmp4180690939189774028.pdf](file:///G:/My%20Drive/RUET%20Datathon/info/tmp4180690939189774028.pdf).

---

## 1. Problem Profile & Kaggle Hardware Envelope

### Dataset Signals (from our full EDA)
- **Scale:** 2,976 labeled train / 3,947 Stage-1 test (~50/50 Public/Private LB) / **≤10,000 Stage-2 hidden test**.
- **Format:** 5-option Bangla MCQ (`A–E`), Accuracy metric, 0 duplicate images (MD5 & 64-bit dHash).
- **Domain composition (Train ≈ Test, minimal shift):**
  - **Visual / Spatial / Attire / Action:** ~37%
  - **Bangla OCR / Scene-Text:** **~23%** (~912 test samples) — median image is `1200×799` (max `6557×4371`), so aggressive downscaling destroys text.
  - **Local Food / Flora / Fauna:** **~22%** (local fish, fruits, birds, flowers, vegetables).
  - **Culture / Festival / Religion / Geography / Landmarks / People:** ~28% combined.
- **Structural signals:**
  - **306 test rows** share the exact 5-option set with train; **355 test rows** share the exact question string with train → strong **train-only retrieval** signal.
  - Answer prior in train: `A: 21.6%, B: 20.8%, D: 20.3%, C: 20.2%, E: 17.2%`.
  - Edge cases: `RGBA`, `P`, `CMYK`, and `L` images exist → always `.convert("RGB")` + enforce max-side cap.

### Kaggle T4×2 (`sm_75`) Hard Engineering Constraints
| Constraint | Detail | Engineering Consequence |
|---|---|---|
| **GPU Architecture** | 2× NVIDIA Tesla T4 (`sm_75`, Turing), 16 GB VRAM each (separate devices) | **No native FP8**, **no native BF16** (use `torch.float16`), **no FlashAttention-2** (`sm_80+` only; use PyTorch `sdpa` or `xformers`). |
| **Host RAM / Session** | ~29–30 GB RAM, **12-hour max** per notebook | Stage 2 hidden test (≤10k samples) allows **≤4.32 seconds/sample average** total end-to-end! |
| **Offline Requirement** | Zero network at inference; no external APIs ever | Bundle Hugging Face checkpoints as Kaggle Datasets/Models; cache pip wheels via **Kaggle Dependency Manager** or offline wheelhouse dataset. |
| **Dual-GPU Strategy** | Two independent 16 GB cards | Either **Data Parallelism (DP=2)** (run 1 model copy per T4 → 2× throughput for ≤12B 4-bit models) OR **Tensor/Pipeline Parallelism** (`device_map="auto"` / vLLM `tensor_parallel_size=2`) for 12B–27B models. **DP=2 is faster and avoids inter-GPU PCIe bottlenecks on T4!** |

### Inference Engines Ranked for Kaggle T4×2
1. **Hugging Face `transformers` + `bitsandbytes` (NF4 4-bit, `compute_dtype=torch.float16`):** Most reliable for brand-new 2026 architectures (`Qwen3.5`, `Gemma 4`, `MiniCPM-V 4.7`) and **direct next-token logit extraction** (essential for MCQ calibration & ensembling).
2. **`vLLM` (`dtype="float16"`, `tensor_parallel_size=2`, AWQ/GPTQ or `bitsandbytes`):** Highest throughput for batched generation / `logprobs` extraction once `sm_75` wheel compatibility is verified offline.
3. **`llama.cpp` (GGUF Q4_K_M / Q5_K_M, compiled with `-DCMAKE_CUDA_ARCHITECTURES=75`):** Lowest RAM/VRAM overhead fallback for tight 16 GB residency (requires both LLM `.gguf` and `mmproj` projector).

---

## 2. Verified Open-Weight VLM Architectures (Dec 2026)

| Priority | Model / HF Checkpoint | Params & Architecture | License | 4-bit VRAM (est.) | Strengths & Role in System |
|---|---|---|---|---|---|
| **Tier 1 (Core)** | `Qwen/Qwen3.5-9B` | ~9–10B dense native multimodal (early fusion, Gated DeltaNet + Gated Attention, Qwen3-VL vision tower) | Open | ~5.5–7 GB (fits 1×T4 easily; **DP=2**!) | **Primary backbone.** Strong native Bangla, OCR, and visual reasoning; fast enough to run on every sample with permutation debiasing. |
| **Tier 1 (Core)** | `google/gemma-4-12B-it` | ~12B dense **encoder-free unified** multimodal (direct raw image patch processing inside LLM backbone, 256K ctx, configurable `enable_thinking`) | **Apache 2.0** | ~7.5–9 GB (fits 1×T4 at 4-bit; **DP=2**!) | **Strongest architectural diversity** vs Qwen (completely different pretraining & encoder-free vision). Gemma-3 12B already topped open-source models on BanglaProtha (84.13% FT); Gemma 4 12B reports 69.1 MMMU-Pro & 140+ languages. |
| **Tier 1 (Fast)** | `google/gemma-4-E4B-it` | ~4.5B effective (~8B w/ embeddings), edge-first unified multimodal | **Apache 2.0** | ~4–5 GB | Fast multilingual counter-model & **prime QLoRA fine-tuning target** on 16 GB T4. |
| **Tier 2 (High-Res)** | `OpenGVLab/InternVL3_5-8B-HF` | ~8.5B dense; Cascade RL + **Visual Resolution Router (ViR)** dynamic tiling | Open | ~5.5–6.5 GB | Mature dynamic multi-tile high-resolution visual perception; great third diverse architecture for complex scenes & counting. |
| **Tier 2 (FT / Edge)** | `openbmb/MiniCPM-V-4.7-1B` | ~1B dense; **Canvas M-RoPE** + early 4×/16× visual-token compression | Open | ~1.5–2 GB | Ultra-cheap specialist for **multi-crop/OCR zoom passes**, fast QLoRA fine-tuning (5× permutation aug), and lightweight ensemble diversity. |
| **Tier 2 (Alt Qwen)** | `Qwen/Qwen3-VL-8B-Instruct` | ~9B dedicated VLM with interleaved-MRoPE & DeepStack spatial features | Open | ~5.5–7 GB | Drop-in backup if `Qwen3.5-9B` has any Kaggle `transformers` version friction. |
| **Tier 3 (Upside)** | `Qwen/Qwen3.6-27B` | ~27–28B dense native multimodal (89.4 OCRBench, 68.3 OCRBench-v2, 75.8 MMMU-Pro) | Open | ~15–18 GB (requires `T4×2` sharding) | **Stage-2 / Escalation-only** candidate (only run on top 15–25% hardest uncertain samples via cascade if latency allows). |
| **Tier 3 (Niche)** | `allenai/Molmo3-4B` | ~4B spatial/pointing/grounding specialist (released Dec 3, 2026) | Open | ~3–4 GB | English-centric; only useful for counting/spatial grounding if translated, not primary Bangla solver. |

> [!WARNING]
> **Skip 100B+ / MoE Frontier Models** (`Nemotron-3.5-Super-VL-120B`, `GLM-5.3-Flash`, `Kimi-K3`, `Mistral-Large-4`, `Ovis2.6-30B-A3B`, `MiniCPM-V-4.7-35B-A3B`). Even when active parameters are 3B–12B, **all expert weights must reside in VRAM**, making them infeasible on Kaggle T4×2.

---

## 3. Bangla OCR & Visual-Zoom Sidecar Pipeline (Targeting the 23.1% OCR Slice)

Because ~1 in 4 questions asks directly about Bangla signs, banners, posters, books, prices, or slogans in 1200×800+ photos, a dedicated **OCR + Crop/Zoom branch** gives massive, orthogonal gains over generic VLM resizing.

### Specialized OCR Models
| Model / Toolkit | Architecture | Bangla Evidence & Notes | Role |
|---|---|---|---|
| **`hasanmdsadadul/PaddleOCR-VL-1.6-Bangla`** / **`PaddlePaddle/PaddleOCR-VL-1.8`** | 2-stage Layout Detector + 0.9B VLM recognizer | Dedicated Bangla LoRA fine-tune on Hugging Face (`1.6-Bangla`) cuts Bangla CER sharply; `1.8` (Dec 3, 2026) is SOTA on OmniDocBench (97.44) & Wild-OmniDocBench (91.18). Ultra-light (~2 GB VRAM). | **Primary OCR sidecar** (fast full-image + crop transcription). |
| **`nvidia/Nemotron-3.5-Parse`** | End-to-end ViT-to-Decoder parser | Explicitly reports **90.25 ANLS-char (7.69 CER) on Bengali** in IndicVisionBench. | **High-accuracy Bengali OCR sidecar** (verify T4 VRAM/speed). |
| **`Surya` OCR** / **`PaddleOCR` (PP-OCR + DBNet++)** / **`CRAFT`** | Differentiable Binarization (`DBNet++`) / Character-affinity (`CRAFT`) text box detector | Fast, accurate **bounding-box detection** for curved/in-the-wild banners, shop signs, and street text (`BanglaWild` style). | **Text-region localizer** → drives automatic high-res cropping! |
| **`deepseek-ai/DeepSeek-OCR-2`** | Hybrid OCR VLM (Apache 2.0) | Strong dense-text fallback. | Optional backup sidecar. |
| **`bbOCR` (Bengali-BRACU-OCR)** | Multi-domain Bangla document pipeline | Handles Bangla conjuncts (*juktakkhor*), illumination, and geometric skew. | Useful preprocessing/postprocessing reference for Bangla script normalization. |

### Visual-CoT / Auto-Zoom Procedure (No Manual BBoxes Needed)
1. **Trigger:** Question matches Bangla OCR regex (`লেখা|ব্যানার|সাইনবোর্ড|পোস্টার|ফলক|পত্রিকা|শিরোনাম|অক্ষরে|স্লোগান|নম্বর|তারিখ|দাম`) **OR** lightweight `DBNet++` detects ≥1 text polygon with area > threshold.
2. **Crop & Zoom:** Merge overlapping detected text bounding boxes (with 15% padding) into up to **2–3 zoomed high-res crops** (avoiding shrinking a 1200×800 banner down to unreadable pixels).
3. **Transcribe:** Run `PaddleOCR-VL-Bangla` / `Nemotron-3.5-Parse` on both the full image and zoomed crops.
4. **Prompt Injection (Soft Evidence):** Append extracted Bangla text **plus** pass the zoomed crop as a second image to the VLM, explicitly instructing it:
   > *"ছবিতে OCR দ্বারা শনাক্ত লেখা: `{ocr_text}` — OCR-এ ভুল থাকতে পারে; মূল ছবি ও জুম করা অংশের সঙ্গে মিলিয়ে যাচাই করুন।"*

---

## 4. License-Audited External Datasets & Offline Cultural RAG Corpora

### A. External Bengali VQA Datasets (for QLoRA Adaptation & Ablations)
| Dataset | Exact Source (HF / GitHub) | Size & Structure | License | Strategic Use |
|---|---|---|---|---|
| **BanglaProtha** (WACV 2026) | HF: `pltops/banglaprotha`<br>GH: `farhanishmam/BanglaProtha` | 6,942 imgs, **8,034 native Bangla 4-option MCQs**, 9 cultural categories | Academic / Open (check repo license) | **Highest-value adaptation dataset.** Directly covers Bangladesh/Bengal food, festivals, religion, nature, attire, sports, social life, art/history, incidents. Can convert 4-option → 5-option or use for direct + binary verification SFT. |
| **BanglaVerse** (EMNLP 2026) | HF: `FaiyazAbdullah114708/BanglaVerse` | 1,152 curated cultural images, **~32.2K artifacts** across 9 domains & 5 Bangla dialects | **Apache-2.0** | Cleanest commercial/competition license; boosts dialectal & deep cultural knowledge. |
| **BangladeshiVQA** (*ChitroSamagra*) | HF: `tanim494/BangladeshiVQA`<br>GH: `tanim494/BangladeshiVQA` | 2,068 Bangladesh images, **7,197 QA pairs** (perception/representation/cognition + **Bangla scene-text OCR**) | **CC BY-NC 4.0** (non-commercial academic) | Best match for Bangladesh-specific OCR + cognitive VQA; verify non-commercial compliance & cite carefully. |
| **Bangla-Bayanno** | HF: `Remian9080/Bangla-Bayanno-full` | 4,750 imgs, **~52K QA pairs** (yes/no, counting, descriptive) | **CC BY 4.0** | Useful for **counting** (3.7–4.2% slice) and Bangla QA instruction tuning. |
| **ChitroJera** | HF: `ehzawad/chitrojera-bn-vqa-eval500` (and GH) | ~15K regional Bangla VQA pairs | Research / Open | Secondary regional VQA augmentation. |
| **CVQA** | HF: `afaji/cvqa` | 10K multicultural MCQs (30 countries incl. Bengali subset) | Research / Open | Small clean cultural MCQ supplement. |

> [!CAUTION]
> **Hard Compliance Boundary:** Never scrape, index, or retrieve from **Prothom Alo** articles/captions or **BanglaCLIP** caption tables for test-time lookup. Per Section 4 of [info.txt](file:///G:/My%20Drive/RUET%20Datathon/info/info.txt#L707), source-matching test images is an instant disqualification offense.

### B. Offline Cultural Knowledge Base (RAG) Corpora
1. **Bangla Wikipedia Dumps (Hugging Face, CC BY-SA):**
   - `sagorsarker/bangla-wikipedia` (cleaned)
   - `sayurio/bangla-wikipedia` (JSONL, streaming-ready)
   - `wikimedia/wikipedia` (`bn` config)
   - *Filtering tip:* Filter to **Bangladesh & Bengal-relevant articles** (~15K–30K high-signal articles covering districts/upazilas, rivers, monuments, architects, Liberation War, native flora/fauna/fish/fruits/birds, national symbols, festivals, traditional games, folk crafts, literature, public institutions) so the offline FAISS index stays compact (<500 MB) and high-precision!
2. **Curated Structured Cultural Glossary (Team-Created Reusable Artifact — boosts the 15% Innovation/Artifacts score!):**
   - Clean Bangla JSONL cards for the exact long-tail failure modes identified in BanglaProtha & our EDA:
     - Bangladesh 64 districts & famous specialties (e.g., Dinajpur litchi *Bedana/China-3*, Jhalokathi floating guava market, Sylhet/Moulvibazar/Bandarban waterfalls, Rajshahi silk/mango).
     - National monuments, memorials & their architects (Savar National Martyrs' Memorial → Syed Mainul Hossain, Central Shaheed Minar → Hamidur Rahman/Novera Ahmed, Mirpur Martyred Intellectuals Memorial, Rayerbazar, Mujibnagar, Curzon Hall, Lalbagh Fort, Sixty Dome Mosque, Kantajew Temple).
     - Traditional fishing nets (`জালটি কোন ধরনের?` appeared 16× in train!), boats (`ডিঙ্গি`, `সাম্পান`, `গয়না`, `বজরা`), agricultural tools, local fish/birds/flowers/leafy greens (`কলমি`, `পুঁই`, `লাল`, `পাট`, `পালং`), and traditional games (`হা-ডু-ডু`, `বৌচি`, `গোল্লাছুট`, `কানামাছি`, `নৌকা বাইচ`).

---

## 5. Core Algorithms, Mathematical Formulations & Procedures

### 5.1 Answer Scoring: Next-Token Logits vs. Binary Candidate Verification
Never rely on unconstrained free-text generation alone. Use two structured scoring primitives:

1. **Direct 5-Way Logit Extraction (Fast — 1 forward pass):**
   - End the prompt with `শেষ উত্তর:` and extract logits at the next-token position for the verified token IDs of `A, B, C, D, E` (note: check both `"A"` and `" A"` / tokenizer-specific IDs per model family!).
   - $$p_i = \frac{\exp(z_i / T)}{\sum_{j \in \{A..E\}} \exp(z_j / T)}$$
2. **Binary Candidate Verification (High-precision — 5 short passes, used on uncertain/cascaded items):**
   - For each option $O_i$, prompt with `(Image, Question, Candidate O_i)` asking `TRUE` or `FALSE` and compute:
   - $$s_i = \log P(\text{TRUE} \mid I, Q, O_i) - \log P(\text{FALSE} \mid I, Q, O_i), \quad p = \text{softmax}(s_1, \dots, s_5)$$
   - Eliminates cross-option position bias completely and provides sharply calibrated scores for stacking.

### 5.2 Option-Order Debiasing: Cyclic Permutation & **PriDe** Algorithm
VLMs exhibit strong positional and letter-ID bias (validated in BanglaProtha Table A.8 where circular eval dropped LoRA models by 10–13%).

- **Algorithm A — 3-Permutation Semantic Averaging (Direct TTA):**
  Run inference with 3 balanced permutations $\pi_1=[0,1,2,3,4]$, $\pi_2=[2,4,1,0,3]$, $\pi_3=[4,3,2,1,0]$, map each output probability vector back via $\pi_m^{-1}$, and average in log-probability (geometric mean) or probability space:
  $$\bar{p}(o_k) = \text{softmax}\left(\frac{1}{M}\sum_{m=1}^{M} \log p^{(m)}(\pi_m^{-1}(k))\right)$$
  *Bonus signal:* **Permutation Stability** (whether $\arg\max$ is identical across permutations) is one of the strongest predictors of correctness for cascade routing!
- **Algorithm B — PriDe (Label-Free Prior Debiasing, Zheng et al.):**
  For fast single-pass models, run cyclic shifts on a small unlabeled calibration subset ($K \approx 100$ samples) to estimate the systematic position/label prior vector $\hat{q} = (q_A, \dots, q_E)$, then debias every test sample in 1 pass:
  $$P_{\text{debiased}}(o_k \mid x) \propto \frac{P_{\text{obs}}(o_k \mid x)}{\hat{q}_{\text{pos}(o_k)}}$$

### 5.3 Offline Multimodal & Hybrid Cultural RAG
- **Index 1 — Train-Only Multimodal kNN Retriever (Zero-leakage few-shot exemplars):**
  - Encode every training example's `(image)` with **`SigLIP2`** (or `Qwen3-VL-Embedding`) and `(question_bn + options_bn + OCR)` with **`BGE-M3`** (dense + sparse) + **`RankBM25`**.
  - Store in offline `FAISS IndexHNSWFlat` (L2-normalized inner product).
  - *Why this is gold here:* Our EDA found **306 test rows with exact 5-option-set matches** and **355 exact question matches** in train! Retrieving the top 1–3 nearest training examples (only from `train_fold` during CV, full `train` at test) teaches exact fine-grained terminology (e.g., fishing net names, bird species) without leaking test labels.
- **Index 2 — Offline Bangla Wikipedia + Curated Cultural Glossary Retriever:**
  - Chunk Bengali Wikipedia using Bangla-aware separators (`["\n\n", "\n", "।", "?", " ", ""]`, 400–500 chars, overlap 60) after stripping wiki markup.
  - **Hybrid Retrieval (RRF — Reciprocal Rank Fusion):** Fuse **`BGE-M3` dense** + **`RankBM25` lexical** scores:
    $$\text{RRF}(d) = \frac{1}{60 + r_{\text{dense}}(d)} + \frac{1}{60 + r_{\text{BM25}}(d)}$$
    (BM25 is vital for exact Bangla proper nouns: district names, architect names, historical terms.)
  - **Query Formulation:** Extract entity keywords from `question_bn + options_bn` + VLM's brief visual caption (or zero-shot entity hypothesis) → query FAISS + BM25 → inject top-2 concise passages **ONLY** when the question is gated as knowledge-dependent (Geography, Landmarks, History, Culture, Food/Flora/Fauna, Person) to avoid distracting visual/counting questions.

### 5.4 Small-Data VLM Fine-Tuning (Unsloth QLoRA on T4 16GB)
With only 2,976 competition training rows, naïve fine-tuning overfits rapidly. Best practices derived from BanglaProtha + Unsloth T4 constraints:
1. **Engine:** `Unsloth` `FastVisionModel` (`load_in_4bit=True`, `use_gradient_checkpointing="unsloth"`, `fp16=True`, `optim="adamw_8bit"`, `per_device_train_batch_size=1`, `grad_accum=8–16`, `r=16`, `lora_alpha=16` or `32`). Cap training image side to `512–672px` to prevent T4 OOM.
2. **Which modules to adapt:** Start with **L-LoRA + Multimodal Adapter/Projector** (`finetune_language_layers=True`, adapter unfrozen, vision encoder frozen) to avoid overfitting; ablate `finetune_vision_layers=True` only on compact models (`Gemma 4 E4B`, `MiniCPM-V 4.7 1B`) with low LR (`5e-5` vs `2e-4`), since BanglaProtha showed VE fine-tuning boosted Gemma-3 12B (`78.15 → 84.13%`) but hurt Llama-3.2V & PaliGemma-2.
3. **5× Option-Permutation Augmentation:** Permute the 5 options across all 5 slots per training item (uniform A–E target coverage) — yielded **+3–9% gain** in BanglaProtha and neutralizes positional memorization. (Always validate per model family — BanglaProtha noted Qwen2.5-VL regressed under naïve 4× aug without LR tuning!)
4. **Dual-Objective + Hybrid Margin-Ranking Loss:**
   - Mix **Objective 1** (Direct 5-way MCQ next-token CE on A–E) + **Objective 2** (Binary `TRUE/FALSE` verification — yields 5× training pairs and improves probability calibration).
   - **Hybrid Ranking Loss** on the 5 choice logits $s = [s_A, \dots, s_E]$ (especially effective against semantically close Bangla distractors):
     $$\mathcal{L}_{\text{total}} = \mathcal{L}_{\text{CE}}(s, y^*) + \lambda \cdot \frac{1}{4}\sum_{j \neq y^*} \max\bigl(0,\; m - (s_{y^*} - s_j)\bigr)$$
5. **External Pre-Adaptation (2-Stage Curriculum):** Stage A warm-start LoRA on **BanglaProtha + BanglaVerse** (Apache-2.0) → Stage B fine-tune with lower LR on **Onneshon 5-fold CV** (saving out-of-fold probabilities for stacking!).

### 5.5 Calibration, Out-of-Fold Stacking & Confidence-Gated Cascade
1. **Post-Hoc Calibration (per base model on OOF predictions):**
   - **Temperature Scaling:** Fit scalar $T_m > 0$ minimizing OOF Negative Log-Likelihood (NLL) on logits $z^{(m)} / T_m$.
   - **Dirichlet Calibration (ODIR):** Learn a regularized $5\times 5$ matrix $W$ + bias $b$ on $\log p^{(m)}$ to fix per-letter residual biases without overfitting.
2. **Feature-Aware Multinomial Logistic Stacker (Trained strictly on OOF predictions!):**
   - Features per option $k \in \{A..E\}$ (shared weights across options to preserve permutation equivariance — huge anti-overfitting trick!):
     - Calibrated log-probabilities $\log p^{(m)}_k$ from each diverse model (`Qwen3.5-9B`, `Gemma-4-12B`, `InternVL3.5-8B`, `Fine-tuned QLoRA model`)
     - Mean & std across option permutations (permutation stability)
     - Option-level OCR token overlap score (`Jaccard` / normalized edit similarity between `ocr_text` and `option_k` — massive signal for the 23% OCR slice!)
     - Option-level RAG passage lexical/dense match score
     - Normalized option length z-score (captures subtle length statistics safely when regularized)
   - Global interaction features: OCR-detected flag, model entropy, top-1 minus top-2 margin, pairwise model agreement.
   - Regularized L2 logistic regression / LightGBM (shallow depth ≤ 3) validated via nested CV + **McNemar's paired test** & 1,000-sample bootstrap CIs.
3. **Confidence-Gated Cascade Routing (Essential for Stage 2: ≤10,000 samples in ≤12h):**
   - **Pass 1 (~0.5–0.8 s/sample on T4×2 DP=2):** `Qwen3.5-9B` (4-bit) single-pass PriDe-debiased logits + fast `DBNet++` / regex OCR detector.
   - **Gate:** If `max_prob ≥ τ` (e.g., `0.90`), `margin ≥ δ`, AND not flagged as OCR-heavy/low-confidence → **accept fast** (~45–55% of dataset).
   - **Pass 2 (Ambiguous / OCR / Knowledge-heavy ~45–55%):**
     - If OCR flagged → `PaddleOCR-VL-Bangla` + high-res text crops → re-score.
     - If knowledge-heavy → Hybrid `BGE-M3 + BM25` Cultural RAG + Train-only kNN exemplars → re-score.
     - Run `Gemma-4-12B` (4-bit) + `InternVL3.5-8B` / QLoRA specialist + 3-permutation debiasing → combine via **OOF Stacker**.
   - *Runtime budget check:* Even on **10,000 hidden test samples**, 50% fast pass (~0.7s) + 50% full multi-model cascade (~4.5s) = **~7.2 hours** on T4×2 — comfortably inside the 12-hour Kaggle limit with a 4.8-hour safety margin!

---

## 6. Unified System Architecture

```mermaid
flowchart TD
    IN["Input: Image (RGB + Cap) + Bangla Question + 5 Options (A-E)"] --> ROUTER["Fast Pre-Analysis: Regex Taxonomy + DBNet++ Text Check"]
    ROUTER --> P1["Pass 1 (T4x2 DP=2): Qwen3.5-9B (4-bit, PriDe Logit Scoring)"]
    P1 --> GATE{"High Confidence (p >= tau) AND No Missed OCR?"}
    GATE -- "Yes (~50%)" --> OUT["Final Calibrated Prediction (A-E)"]
    GATE -- "No (~50%)" --> BRANCH["Targeted Evidence Branches"]
    BRANCH --> OCR["OCR + Zoom Branch: DBNet++ Crops + PaddleOCR-VL-Bangla / Nemotron-Parse"]
    BRANCH --> RAG["Offline RAG Branch: BGE-M3 + BM25 (Bangla Wiki + Cultural Glossary) + SigLIP2 Train-kNN"]
    OCR --> M2["Diverse Model Suite (3-Perm Debiased Logits): Gemma-4-12B + InternVL3.5-8B + QLoRA Specialist"]
    RAG --> M2
    M2 --> CAL["Temperature Scaling + Permutation-Equivariant OOF Stacker"]
    CAL --> OUT
```

---

## 7. Artifacts & Judging Alignment (Targeting All 100 Points)

Because **40% of the final score is NOT the leaderboard** (15% Technical Innovation/Artifacts/Insights/Rigor + 15% Onsite Presentation & Q&A + 10% Paper Clarity & Reproducibility), design these concrete reusable artifacts from Day 1:

1. **Leak-Proof Stratified 5-Fold Split (`folds.csv`)** — stratified jointly by heuristic domain category (OCR, Food/Flora/Fauna, Culture/Geo, Visual/Action) × answer letter; locked across every experiment.
2. **Modular Offline Inference Package** — single deterministic Kaggle Notebook (`Internet=OFF`) with pinned offline wheels, defensive image loader (`.convert("RGB")`), assertion-checked `submission.csv` writer, and per-sample JSONL trace logger (logits, entropy, OCR text, RAG hits, routing decision, latency).
3. **Curated Open-License Bengali Cultural Glossary + Filtered Bangla Wiki FAISS Index** — directly satisfies *"creation of open, reusable resources that advance the problem domain"* (15% criterion).
4. **Systematic Ablation & Diagnostic Table (for the Approach Paper & ≤24 Slides):**
   - Model family bake-off (`Qwen3.5-9B` vs `Gemma-4-12B` vs `Gemma-4-E4B` vs `InternVL3.5-8B` vs `MiniCPM-V-4.7-1B`)
   - Prompting ablation (Zero-shot vs Culture-specific vs Native Bangla vs Local Bilingual)
   - Debiasing ablation (Raw argmax vs Logit softmax vs PriDe vs 3-Permutation + Circular Eval consistency)
   - Evidence branch ablation (+High-res/Zoom, +Bangla OCR sidecar, +Train-kNN, +Cultural RAG, +OCR lexical match feature)
   - Fine-tuning ablation (Zero-shot vs QLoRA L-LoRA vs +Adapter vs +BanglaProtha curriculum vs +5× Perm Aug vs +Margin Ranking loss)
   - Cascade efficiency-accuracy Pareto curve (accuracy vs. runtime/10k samples on Kaggle T4×2) + McNemar paired significance p-values + failure-mode taxonomy across the 9 cultural/OCR categories.

---

## 8. Compressed Execution Plan (Dec 5–12 Qualifier → Dec 15–25 Final Freeze)

- **Day 1 (Dec 5):** Build locked 5-fold stratified split; run 500-sample validation bake-off on Kaggle T4×2 (`Qwen3.5-9B` 4-bit logit scoring, `Gemma-4-E4B`, `Gemma-4-12B` 4-bit, `InternVL3.5-8B`) + verify exact tokenization of `A–E` and make first clean Kaggle baseline submission.
- **Day 2 (Dec 6):** Add **3-permutation / PriDe debiasing**, high-res zoom, and **`PaddleOCR-VL-Bangla` + OCR-option overlap** branch; log paired CV gains on the 23% OCR slice.
- **Day 3 (Dec 7):** Build **Train-only multimodal kNN retriever** (`SigLIP2` + `BGE-M3` + `BM25`) and **Offline Cultural RAG** (filtered `bangla-wikipedia` + curated Bangladesh cultural glossary); gate injection by question type.
- **Day 4 (Dec 8–9):** Run **Unsloth QLoRA** (5× option-permutation aug + dual objective + BanglaProtha/BanglaVerse curriculum) on top compact/mid models (`Gemma-4-E4B`, `Qwen3.5-9B` or `MiniCPM-V-4.7-1B`) across 5 folds to generate clean OOF logits.
- **Day 5 (Dec 10):** Fit **Temperature Scaling + Permutation-Equivariant OOF Logistic Stacker** and tune **Confidence-Gated Cascade** thresholds (`τ, δ`) for both accuracy and ≤12h runtime headroom.
- **Day 6–7 (Dec 11–12):** Freeze offline wheels + Kaggle Datasets/Models, rehearse `Internet=OFF` "Save & Run All", select 2 diverse final submissions based on **5-fold CV + McNemar significance** (not Public LB noise).
- **Stage 2 (Dec 15–25, Post-Qualification):** Scale up with `Qwen3.6-27B` as top-tier cascade escalation on hardest ~15% samples, expand cultural glossary from Stage-1 error analysis, finalize frozen checkpoint + reproducible paper + ≤24 slides.

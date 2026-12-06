# Onneshon 2K27 — Exhaustive Open-Weight Model Catalog (No Stones Unturned)

> [!NOTE]
> Every model below is mapped directly to our **6,923-QA full audit** ([full_qa_audit.txt](file:///C:/Users/USER/.gemini/antigravity-cli/brain/ecceefa0-2437-4aa0-b7d1-f077a0139ae5/scratch/full_qa_audit.txt)) and evaluated against **Kaggle T4×2 (`sm_75`, 2×16 GB separate VRAM, FP16/NF4, no native BF16/FP8/FlashAttention-2, 100% offline, ≤12h session)**.

---

## Quick Slice-to-Model Map (Why Each Category Exists)

| Onneshon QA Slice | Test Share | Best-in-Class Open Models |
|---|---:|---|
| **General + Cultural + 2-Hop VQA** | 100% | `Qwen3.5-9B`, `Gemma-4-12B-it`, `InternVL3.5-8B`, `Ovis2.5-9B`, `Aya-Vision-8B`, `GLM-4.1V-9B-Thinking`, `Qwen3.6-27B` |
| **1-Hop & 2-Hop Bangla OCR** (signs, plaques, plates, vans, launches, badges) | **~28–30%** | `PaddleOCR-VL-1.6-Bangla`, `PaddleOCR-VL-1.8`, `Nemotron-3.5-Parse`, `Jonaki / PP-OCRv6 Bangla`, `dots.ocr`, `DBNet++` / `CRAFT` crops |
| **Flora, Fauna, Fish, Birds, Crops + 83 Latin Scientific Name / Family Qs** | **~21%** | **`BioCLIP-2` (`imageomics/bioclip-2`, `bioclip-2.5-vith14`)** + `SigLIP2` train-kNN + `Qwen3.5/Gemma-4` |
| **Spatial Grounding, Small Objects & Counting** | **~26% spatial / 3.6% count** | `CountGD` / `CountGD++`, `Molmo3-4B`, `GroundingDINO`, `Florence-2`, `SAM 2`, `InternVL3.5-8B` (dynamic tiling) |
| **Bangladeshi / Bollywood / Tollywood Celebrity, Politician & Band ID** | **~1.6% (61+ test Qs)** | `InsightFace` (`buffalo_l` / `antelopev2` ArcFace) + `AdaFace` (offline Wikimedia portrait gallery) + `Gemma-4-12B` / `Qwen3.6-27B` |
| **2-Hop OCR→KB & Visual→KB** (districts, architects, ministries, years, GI tags, poets) | **~12%** | `BGE-M3` + `RankBM25` + `bge-reranker-v2-m3` / `Qwen3-Reranker` + `Qwen3-14B` / `Gemma-4-12B` |
| **Local Bangla ↔ English Bridge** (for English-only specialists like BioCLIP-2 / CountGD / Molmo3) | Enabler | `IndicTrans2` (`ai4bharat/indictrans2-indic-en-1B`), `NLLB-200` |

---

## 1. General-Purpose Open-Weight VLMs (Tiered for Kaggle T4×2)

### Tier 1 — Primary Workhorses (Fit on 1×T4 at 4-bit → Run **DP=2** for 2× Speed)
| Model / HF Checkpoint | Params & Architecture | 4-bit VRAM | License | Why Use It |
|---|---|---:|---|---|
| **`Qwen/Qwen3.5-9B`** | ~9–10B dense native multimodal (Gated DeltaNet + Gated Attention + Qwen3-VL vision) | ~6–7 GB | Open | **#1 baseline & Pass-1 workhorse.** Top balance of Bangla, OCR, spatial detail, and speed. |
| **`google/gemma-4-12B-it`** | ~12B dense **encoder-free unified** multimodal (direct image patches, `enable_thinking`, 140+ langs) | ~8–9 GB | **Apache 2.0** | **#1 diversity counter-model.** Completely different architecture/pretraining from Qwen; Gemma-3 12B already topped BanglaProtha (84.13% FT). |
| **`google/gemma-4-E4B-it`** | ~4.5B effective (~8B w/ embeddings) edge unified VLM | ~4.5–5 GB | **Apache 2.0** | Fast multilingual counter-model + **best mid-size QLoRA fine-tuning target** on 16 GB T4. |
| **`OpenGVLab/InternVL3_5-8B-HF`** | ~8.5B dense; Cascade RL + **Visual Resolution Router (ViR)** dynamic tiling | ~6 GB | Open | Mature multi-tile high-res perception; excels on dense scenes, diagrams, and counting. |
| **`AIDC-AI/Ovis2.5-9B`** | ~9B dense; **native-resolution ViT** (no grid-tiling fragmentation) + DPO/GRPO reflection | ~6–7 GB | Apache 2.0 | Distinct vision alignment architecture; very strong on fine-grained visual details & reflection reasoning. |
| **`zai-org/GLM-4.1V-9B-Thinking`** | ~9B dense RL-guided thinking VLM | ~6–7 GB | Open | Strong step-by-step multimodal reasoning; great candidate for 2-hop Visual/OCR→Knowledge Qs. |
| **`Qwen/Qwen3-VL-8B-Instruct`** (and `-Thinking`) | ~9B dedicated VLM (interleaved-MRoPE + DeepStack) | ~6 GB | Open | Proven Qwen fallback if `Qwen3.5-9B` has any `transformers` compatibility issue on Kaggle. |

### Tier 2 — Multicultural, Indic & Bengali-Focused VLMs (Cultural Diversity)
| Model / HF Checkpoint | Params & Architecture | 4-bit VRAM | License | Why Use It |
|---|---|---:|---|---|
| **`CohereLabs/aya-vision-8b`** | ~8B (Aya Expanse + SigLIP2), trained across **23+ languages** via cross-modal merging | ~5.5–6 GB | CC BY-NC (verify) | Purpose-built for **non-English OCR & cross-cultural VQA** without English-centric catastrophic forgetting. |
| **`neulab/Pangea-7B`** | ~7B (Qwen2-7B + LLaVA-NeXT), trained on **6M PangeaIns** across 39 languages | ~5 GB | Open / Apache | Specifically built for underrepresented non-Western cultural VQA (`PangeaBench`). Older backbone, so test on CV before keeping. |
| **`Krutrim / Chitrarth-1`** | Indic VLM (Krutrim LLM + SigLIP), explicitly trained on **Bengali + 9 Indian languages** | ~5–6 GB | Research (verify) | Directly targets Indic/Bengali visual reasoning & regional OCR (`BharatBench`). |
| **`Maya` (Cohere-for-AI community)** | 8B multilingual VLM (Aya-23 + SigLIP) | ~5.5 GB | Open | Earlier multilingual VLM; superseded by `Aya-Vision-8B`, kept for reference. |

### Tier 3 — Compact / Edge VLMs (Ultra-Fast QLoRA, Multi-Crop & Ensemble Economics)
| Model / HF Checkpoint | Params & Architecture | VRAM | License | Why Use It |
|---|---|---:|---|---|
| **`openbmb/MiniCPM-V-4.7-1B`** | ~1B, **Canvas M-RoPE** + 4×/16× visual token compression (GGUF/AWQ/BNB) | ~1.5–2 GB | Open | Ultra-cheap **multi-crop / zoom specialist** & fastest **5× permutation QLoRA** target. |
| **`Qwen/Qwen3.5-4B`** | ~5B dense native multimodal | ~3.5–4 GB | Open | Fast QLoRA fine-tuning target with full Qwen3.5 architecture. |
| **`google/gemma-4-E2B-it`** | ~2.3B effective (~5.1B total) | ~3 GB | **Apache 2.0** | Ultra-fast edge multilingual baseline. |
| **`AIDC-AI/Ovis2.5-2B`** | ~2B native-res VLM | ~2–3 GB | Apache 2.0 | Fast native-res fine-tuning candidate. |
| **`HuggingFaceTB/SmolVLM2-2.2B-Instruct`** | ~2.2B compact VLM | ~2.5 GB | Apache 2.0 | Only for ablation/comparison (BanglaProtha showed ~41.6% full FT; much weaker than 2026 models). |

### Tier 4 — Heavyweights (Require `T4×2` Sharding — Cascade Escalation Only!)
| Model / HF Checkpoint | Params & Architecture | 4-bit VRAM | License | Why Use It |
|---|---|---:|---|---|
| **`Qwen/Qwen3.6-27B`** | ~27–28B dense native multimodal (**89.4 OCRBench, 68.3 OCRBench-v2, 75.8 MMMU-Pro**) | ~15–18 GB (2×T4) | Open | **Highest-accuracy open model runnable on T4×2.** Run ONLY on top 15–20% hardest cascade samples (especially 2-hop & celebrity/knowledge Qs). |
| **`Qwen/Qwen3.8-27B`** | ~27B dense (newest Qwen open gen) | ~15–18 GB (2×T4) | Open | Experimental alternative to `Qwen3.6-27B`; test only after `3.6-27B` is benchmarked. |
| **`mistralai/Mistral-Small-3.1-24B-Instruct-2503`** | 24B dense multimodal, 128K ctx | ~14–16 GB (2×T4) | **Apache 2.0** | Strong European/global knowledge diversity; verify Bengali comprehension on CV first. |
| **`CohereLabs/aya-vision-32b`** | 32B multilingual VLM (SigLIP2 + Aya Expanse 32B) | ~18–20 GB (2×T4) | CC BY-NC (verify) | Heavyweight multilingual specialist; tight on 2×16 GB VRAM — test carefully. |
| **`microsoft/Phi-4-reasoning-vision-15B`** | 15B dense reasoning VLM | ~9–10 GB (1–2×T4) | MIT / Open | Strong STEM/logic reasoning diversity; weaker Bangla evidence than Qwen/Gemma. |
| **`deepseek-ai/deepseek-vl2-small`** (16B MoE, 2.8B active) / `tiny` (3.4B MoE) | MoE VLM with dynamic patch tokenization | ~10–12 GB / ~3 GB | Open | Strong document/layout understanding; verify Bengali quality. |
| **`OpenGVLab/InternVL3_5-14B-HF`** | 14B dense dynamic-tiling VLM | ~9–10 GB | Open | Stronger drop-in upgrade over `InternVL3.5-8B` if VRAM/latency allows. |
| **`google/gemma-3-12b-it`** / **`gemma-3-27b-it`** | Previous-gen Gemma 3 multimodal | ~8 GB / ~16 GB | Gemma License | Already proven **84.13% FT on BanglaProtha** — solid fallback if Gemma 4 hits any Kaggle library issue. |

---

## 2. Bangla OCR, Document Parsing & Text-Detection Models (~28–30% Slice)

| Model / HF Checkpoint | Size / Arch | VRAM | Bangla Strength & Exact Role |
|---|---|---:|---|
| **`hasanmdsadadul/PaddleOCR-VL-1.6-Bangla`** | 0.9B VLM LoRA fine-tuned on Bangla | ~2 GB | **#1 Dedicated Bangla OCR sidecar.** Explicitly trained to cut Bangla CER (*juktakkhor*/conjuncts). Supports GGUF/HF. |
| **`PaddlePaddle/PaddleOCR-VL-1.8`** | Layout + 0.9B VLM (Dec 3, 2026) | ~2 GB | SOTA general wild/document OCR (**97.44 OmniDocBench, 91.18 Wild-OmniDocBench**). |
| **`nvidia/Nemotron-3.5-Parse`** | End-to-end ViT-to-Decoder parser | ~3–5 GB | Explicitly verified **90.25 ANLS-char (7.69 CER) on Bengali** IndicVisionBench. |
| **`Jonaki` / Bengali PP-OCRv6** (`bengali-pp-ocrv6-nid`, `Orus-OCR-V0`) | Lightweight Bangla PP-OCRv6 recognizer | <1 GB | Specialized printed/NID/sign Bangla line recognizer; ultra-fast paired with `DBNet++`. |
| **`rednote-hilab/dots.ocr`** (`dots.mocr`) | 1.7B–3B unified layout + multilingual OCR VLM | ~3–4 GB | Single-pass layout + low-resource script OCR without external detector. |
| **`deepseek-ai/DeepSeek-OCR-2`** | Hybrid OCR VLM (**Apache 2.0**) | ~4–6 GB | Clean Apache-2.0 dense-text backup. |
| **`lightonai/LightOnOCR-2-1B`** / **`LightOnOCR-3`** | ~1B Pixtral-vision + lightweight decoder | ~2–3 GB | Extreme throughput OCR; check Bengali support on CV. |
| **`datalab-to/chandra`** (`Chandra OCR 2`) | 5B–9B dense layout/table OCR VLM | ~5–7 GB | Top olmOCR-bench; test only if lighter OCR models miss complex signs/banners (check license). |
| **`Surya` OCR** (`vikp/surya`) | Multilingual line detector + transformer recognizer | ~2 GB | Reliable bounding-box detection + Bangla line reading. |
| **Text Detectors for Auto-Zoom:** **PaddleOCR `DBNet++`** / **`CRAFT`** | Lightweight CNN/ResNet text-box detectors | <0.5 GB | **Runs on ALL images in <30 ms** to detect banners/plaques/plates and auto-crop high-res zoom patches! |

---

## 3. Fine-Grained Biology, Species & Scientific-Taxonomy Models (~21% Slice + 83 Latin Binomial Qs!)

| Model / HF Checkpoint | Architecture & Training Data | VRAM | Why This Is a Secret Weapon for Onneshon |
|---|---|---:|---|
| **`imageomics/bioclip-2`** | CLIP ViT-L/14 trained on **TreeOfLife-200M (214M organism images)** | ~1.5 GB | **Zero-shot maps images directly to Latin binomials & taxonomic families** (plants, flowers, vegetables, fruits, birds, fish, mammals)! Directly crushes the **83 scientific-name/family Qs** (`Labeo rohita`, `Momordica charantia`, `Cucurbitaceae`, etc.) in ~30 ms/img. |
| **`imageomics/bioclip-2.5-vith14`** | CLIP ViT-H/14 on TreeOfLife-200M | ~2.5 GB | Even higher fine-grained taxonomic accuracy (fish/bird/plant species). |
| **`timm` / `iNaturalist` EVA-02** (`eva02_large_patch14_448.mim_m38m_ft_in22k_in1k` / iNat21 fine-tunes) | Fine-grained species classifiers | ~1.5 GB | Optional visual backbone for local bird/plant/fish embedding kNN. |

---

## 4. Object Counting, Spatial Grounding & Referring-Expression Cropping Models (~26% Spatial + 3.6% Counting)

| Model / HF Checkpoint | Architecture | VRAM | Exact Role |
|---|---|---:|---|
| **`nikigoli/CountGD`** & **`nikigoli/CountGDPlusPlus`** | GroundingDINO-based open-world multimodal counter | ~1.5 GB | Dedicated **counting specialist** (143 test Qs: birds on pole, chimneys, power towers, motorcycle riders, kids) via translated English target phrase! |
| **`allenai/Molmo3-4B`** | ~4B pointing & spatial grounding VLM (Dec 3, 2026) | ~3–4 GB | Outputs exact `[x, y]` point coordinates for counting & spatial grounding (pair with `IndicTrans2` Bangla→English). |
| **`IDEA-Research/grounding-dino-base`** (or `tiny`) | Open-vocabulary phrase-to-bbox detector | ~1 GB | Locates referring expressions (`"red bucket"`, `"woman in orange scarf"`, `"bicycle handlebar"`) to feed **high-res zoomed crops** back into the VLM! |
| **`microsoft/Florence-2-large`** | 0.77B multi-task vision model (`<OD>`, `<CAPTION_TO_PHRASE_GROUNDING>`, `<REFERRING_EXPRESSION_SEGMENTATION>`) | ~1.5 GB | Ultra-fast region grounding & dense captioning helper. |
| **`facebook/sam2-hiera-large`** (or `base-plus`) | Promptable segmentation | ~1 GB | Optional mask refinement for overlapping/crowded object counting. |

---

## 5. Offline Face Recognition Models (for the 115 Celebrity / Politician / Band Qs)

| Model / HF Checkpoint | Architecture | VRAM | Exact Role |
|---|---|---:|---|
| **`immich-app/buffalo_l`** (InsightFace: `det_10g.onnx` SCRFD + `w600k_r50.onnx` ArcFace) | SCRFD face detector + 512-d ArcFace ResNet50 | <0.5 GB | **100% offline face matching** (~15 ms/img) against a pre-built offline **Wikimedia Commons** portrait embedding gallery of Bangladeshi politicians, presidents, mayors, cricketers, actors/actresses, writers, and Bollywood/Tollywood actors! |
| **`immich-app/antelopev2`** | SCRFD + Glint360K ResNet100 ArcFace | <0.6 GB | Stronger large-scale ArcFace backbone (trained on Glint360K — better South Asian face generalization). |
| **`AdaFace` (`ir101_webface12m` ONNX)** | Quality-adaptive face recognition | <0.5 GB | Better on blurry/distant/profile Prothom Alo news crowd photos where standard ArcFace degrades. |

---

## 6. Offline RAG Embeddings, Rerankers, Translators & Text-Only 2-Hop Reasoners

### A. Visual & Multimodal Retrievers (Train-Only kNN + Cultural Visual KB)
| Model / HF Checkpoint | Modality | VRAM | Role |
|---|---|---:|---|
| **`google/siglip2-so400m-patch14-384`** (or `siglip2-large-patch16-512`) | Image ↔ Text | ~1.5 GB | **#1 visual prototype kNN** against `train.jsonl` (matches fishing nets, greens, flowers, monuments, uniforms). |
| **`Qwen/Qwen3-VL-Embedding`** (2B / 8B) | Joint `(Image + Bangla Text)` | ~2–5 GB | Unified multimodal retrieval across Bengali queries + images. |
| **`facebook/dinov3-vitl16`** (or `facebook/dinov2-large`) | Pure Image SSL | ~1.2 GB | Pure structural/texture similarity (ideal for matching visually identical landmarks, fishing traps, and plants regardless of lighting). |

### B. Bangla Text Embeddings & Cross-Encoder Rerankers (Offline Bangla Wikipedia + Cultural Glossary)
| Model / HF Checkpoint | Size | VRAM | Role |
|---|---|---:|---|
| **`BAAI/bge-m3`** | 568M | ~1.2 GB | **#1 Bangla hybrid retriever** (dense + sparse lexical + ColBERT in one model; pair with `RankBM25`). |
| **`BAAI/bge-reranker-v2-m3`** | 568M | ~1.2 GB | **#1 fast multilingual cross-encoder reranker** for top-20 → top-3 Bangla Wikipedia chunks. |
| **`Qwen/Qwen3-Embedding-0.6B`** / **`4B`** | 0.6B / 4B | ~1.2 / 4 GB | Alternative SOTA multilingual dense embeddings. |
| **`Qwen/Qwen3-Reranker-0.6B`** / **`4B`** | 0.6B / 4B | ~1.2 / 4 GB | Higher-precision causal reranker for tricky 2-hop factual queries. |
| **`intfloat/multilingual-e5-large-instruct`** | 560M | ~1.2 GB | Strong lightweight fallback retriever. |

### C. Offline Bangla ↔ English Translators (Bridge to English-Only Specialists)
| Model / HF Checkpoint | Size | VRAM | Role |
|---|---|---:|---|
| **`ai4bharat/indictrans2-indic-en-1B`** (and `en-indic-1B`) | 1B | ~2 GB | **#1 Bangla ↔ English accuracy** (especially South Asian entities/terms). Bridges Bangla questions to `BioCLIP-2`, `CountGD`, `GroundingDINO`, and `Molmo3-4B`. |
| **`facebook/nllb-200-distilled-600M`** / **`1.3B`** | 0.6B / 1.3B | ~1.2–2.5 GB | Lightweight backup translator (also handles dialects). |

### D. Text-Only 2-Hop Knowledge Reasoners (Optional Stage-2 Booster)
| Model / HF Checkpoint | Size (4-bit VRAM) | Role |
|---|---|---|
| **`Qwen/Qwen3-14B`** (~9 GB) / **`Qwen/Qwen3-8B`** (~5.5 GB) | 8B–14B | Given `[VLM visual description + PaddleOCR Bangla text + Top-3 Bangla Wiki RAG passages]`, performs pure deep factual reasoning on **2-hop OCR→KB and Visual→KB** questions where vision isn't needed anymore. |

---

## 7. Complete Skip List (Do NOT Waste Time On Kaggle T4×2)
- **VRAM-Impossible MoE / 100B+ Frontier Models:** `NVIDIA-Nemotron-3.5-Super-VL-120B-A12B`, `GLM-5.3-Flash` (321B), `Mistral-Large-4-1T-A52B`, `Kimi-K3` (2.8T), `Qwen3.5-122B-A10B`, `Qwen3.5-397B-A17B`, `InternVL3.5-241B-A28B`, `Llama-4-Scout` (109B total), `MiniCPM-V-4.7-35B-A3B`, `Ovis2.6-30B-A3B`, `Qwen3.6-35B-A3B` (total expert weights exceed 2×16 GB T4 residency without severe CPU offload latency).
- **Obsolete 2023–2024 VLMs:** `BLIP-2`, `LLaVA-1.5`, `LLaVA-NeXT`, `Pixtral-12B`, `Llama-3.2-11B-Vision`, `Phi-3.5-Vision`, `Qwen2-VL-7B`, `PaliGemma-2` (all strictly dominated by 2025–2026 Qwen3.5 / Gemma 4 / InternVL3.5 / Ovis2.5 / Aya-Vision).

---

## 8. Recommended Winning Shortlist (The Practical 8-Model Dream Stack)
You don't need all 50+ models — here is the **highest-ROI, maximally diverse subset** that covers **100% of our 15 QA slices** inside Kaggle T4×2:

1. **Pass 1 Fast Backbone (DP=2):** `Qwen/Qwen3.5-9B` (4-bit NF4, PriDe logit scoring)
2. **Primary Diverse Counter-Model (DP=2):** `google/gemma-4-12B-it` (4-bit NF4, encoder-free Apache 2.0)
3. **3rd Diverse High-Res / Fine-Tune Model:** `OpenGVLab/InternVL3_5-8B-HF` (or `AIDC-AI/Ovis2.5-9B`) + QLoRA on `google/gemma-4-E4B-it` / `openbmb/MiniCPM-V-4.7-1B`
4. **Bangla OCR + Crop Sidecar (~28–30% slice):** `DBNet++` detector + `hasanmdsadadul/PaddleOCR-VL-1.6-Bangla` (and benchmark `nvidia/Nemotron-3.5-Parse`)
5. **Biology/Species Expert (~21% + 83 Latin Qs):** `imageomics/bioclip-2` (30 ms/img!)
6. **Counting & Spatial Grounding Expert (~29% slice):** `nikigoli/CountGDPlusPlus` + `IDEA-Research/grounding-dino-base` (bridged via `ai4bharat/indictrans2-indic-en-1B`)
7. **Offline Face Expert (115 celeb/politician Qs):** `immich-app/antelopev2` (offline ArcFace over Wikimedia Commons public figures)
8. **Offline RAG Engine (~12% 2-hop + 306 option-set overlaps):** `google/siglip2-so400m-patch14-384` (train visual kNN) + `BAAI/bge-m3` + `RankBM25` + `BAAI/bge-reranker-v2-m3`
*(+ Stage-2 Escalation Upside: `Qwen/Qwen3.6-27B` on top 15% uncertain cascade items!)*

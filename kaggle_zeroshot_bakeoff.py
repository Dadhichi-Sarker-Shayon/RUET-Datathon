"""
Unified Zero-Shot Bake-Off Runner for Onneshon (RUET CSE Fest 2k27 AI Datathon)
Target: Kaggle Notebook T4x2 (sm_75, 2x16GB VRAM, float16, sdpa, DP=2)

Runs apples-to-apples zero-shot evaluation on val_bakeoff_500.csv (or full test.jsonl)
with:
  - Defensive RGB + EXIF image loading & safe max-side resize
  - Model-specific optimal high-res knobs (Qwen max_pixels, Gemma-4 max_soft_tokens)
  - Tokenizer-safe LogSumExp next-token logit extraction for A-E
  - 1-pass raw + 1-pass PriDe debiased + 3-permutation semantic averaging
  - Selective enable_thinking=True gate on 2-hop / low-confidence / unstable samples
  - True DP=2 across both T4 GPUs (2 worker processes, zero PCIe sharding overhead)

Usage inside Kaggle Notebook:
  MODEL_KEY = "qwen35_9b"  # qwen35_9b | gemma4_12b | gemma4_e4b | internvl35_8b | ovis25_9b | minicpm_v47_1b | bioclip2
  RUN_MODE  = "val500"     # val500 | test | both
  !python kaggle_zeroshot_bakeoff.py --model qwen35_9b --mode val500
"""

import argparse
import csv
import gc
import json
import math
import multiprocessing as mp
import os
import re
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
from PIL import Image, ImageOps

LETTERS = "ABCDE"
PERMS = [
    [0, 1, 2, 3, 4],
    [2, 4, 1, 0, 3],
    [4, 3, 2, 1, 0],
]

# Verified Dec-2026 model registry tailored for Kaggle T4 (sm_75, float16, NF4 4-bit)
MODEL_REGISTRY = {
    "qwen35_9b": {
        "hf_id": "Qwen/Qwen3.5-9B",
        "fallback_id": "Qwen/Qwen3-VL-8B-Instruct",
        "family": "qwen",
        "loader": "multimodal",
        "std_max_pixels": 1024 * 28 * 28,
        "hi_max_pixels": 1536 * 28 * 28,
        "min_pixels": 256 * 28 * 28,
        "max_side": 1536,
        "hi_max_side": 2048,
        "supports_thinking": True,
        "think_kwarg_style": "direct",
        "trust_remote_code": False,
    },
    "gemma4_12b": {
        "hf_id": "google/gemma-4-12B-it",
        "fallback_id": None,
        "family": "gemma4",
        "loader": "multimodal",
        "std_soft_tokens": 560,
        "hi_soft_tokens": 1120,
        "max_side": 1536,
        "hi_max_side": 2048,
        "supports_thinking": True,
        "think_kwarg_style": "direct",
        "trust_remote_code": False,
        "compute_dtype": "float32",  # Gemma-4 12B overflows float16 (>65504) on T4 sm_75 -> NaN!
    },
    "gemma4_e4b": {
        "hf_id": "google/gemma-4-E4B-it",
        "fallback_id": None,
        "family": "gemma4",
        "loader": "multimodal",
        "std_soft_tokens": 560,
        "hi_soft_tokens": 1120,
        "max_side": 1536,
        "hi_max_side": 2048,
        "supports_thinking": True,
        "think_kwarg_style": "direct",
        "trust_remote_code": False,
        "attn_impl": "eager",
    },
    "internvl35_8b": {
        "hf_id": "OpenGVLab/InternVL3_5-8B-HF",
        "fallback_id": None,
        "family": "internvl",
        "loader": "multimodal",
        "max_side": 1536,
        "hi_max_side": 1792,
        "supports_thinking": False,
        "think_kwarg_style": None,
        "trust_remote_code": True,
    },
    "ovis25_9b": {
        "hf_id": "ovis-community/ovis-2.5-9B",
        "fallback_id": "AIDC-AI/Ovis2.5-9B",
        "family": "ovis",
        "loader": "image_text",
        "max_side": 1536,
        "hi_max_side": 1792,
        "supports_thinking": True,
        "think_kwarg_style": "direct",
        "trust_remote_code": True,
    },
    "minicpm_v47_1b": {
        "hf_id": "openbmb/MiniCPM-V-4.7-1B",
        "fallback_id": None,
        "family": "minicpm",
        "loader": "image_text",
        "max_side": 1344,
        "hi_max_side": 1536,
        "supports_thinking": True,
        "think_kwarg_style": "nested",
        "trust_remote_code": True,
    },
    "bioclip2": {
        "hf_id": "hf-hub:imageomics/bioclip-2",
        "fallback_id": None,
        "family": "bioclip",
        "loader": "open_clip",
        "max_side": 1024,
        "hi_max_side": 1024,
        "supports_thinking": False,
        "think_kwarg_style": None,
        "trust_remote_code": False,
    },
}

OCR_SPATIAL_RE = re.compile(
    r"(লেখা|ব্যানার|সাইনবোর্ড|পোস্টার|ফলক|বইয়ের নাম|পত্রিকা|শিরোনাম|অক্ষরে|স্লোগান|নম্বর|প্লেট|লিখিত|লিখেছে|বোর্ডে|"
    r"দাম কত|মূল্য কত|প্ল্যাকার্ড|ফেস্টুন|তোরণ|নামোল্লিখিত|দেয়াললিখন|ক্যাপশন|লোগো|সিল|টিকিট|মোড়কে|প্যাকেটে|লেবেলে|"
    r"নোটিশে|পঙ্‌ক্তি|বাঁ |বাম |ডান |পাশে|পেছনে|সামনে|উপরে|ওপরে|নিচে|মাঝে|সাপেক্ষে|কোন দিকে|কোন অংশে|সর্ববামে|সর্বডানে|"
    r"কয়টি|কতটি|কতজন|কতগুলো|সংখ্যা কত)"
)
HOP2_RE = re.compile(
    r"(কোন জেলা|কোন উপজেলা|কোন বিভাগ|কোন শহরে|কোন দেশে|কোথায় অবস্থিত|কোথায় অবস্থিত|স্থপতি|প্রতিষ্ঠাতা|রচয়িতা|লেখক|"
    r"কবি কে|কত সালে|কোন সালে|কোন তারিখে|কোন সংস্থা|কোন মন্ত্রণালয়|সদরদপ্তর|আদি নিবাস|বৈজ্ঞানিক নাম|উদ্ভিদ পরিবার|"
    r"পরিবারের অন্তর্ভুক্ত|জিআই|ইউনেস্কো|কোন আমলে|কার শাসনামলে|উপাধি|প্রতিষ্ঠিত হয়|অনুপাত কত|কোন দেশের জাতীয়|"
    r"রাষ্ট্রপ্রধান|কতজন .* জনগোষ্ঠী|কতটি দল|কোন সংগীত ঐতিহ্য|কোন সম্প্রদায়|কোন রাজনৈতিক দল|নির্বাচনী প্রতীক|রাজনৈতিক জোট|"
    r"সম্পর্কে কোনটি সঠিক|কোন ঐতিহাসিক ঘটনা|কোন আন্দোলনের|কতটি করে ঘুঁটি|প্রথম নারী|কোন ঋতুর প্রতীক|কোন নদীর তীরে)"
)


def is_hi_res_needed(q: str) -> bool:
    return bool(OCR_SPATIAL_RE.search(q))


def is_2hop_question(q: str) -> bool:
    return bool(HOP2_RE.search(q))


def load_image_safe(path: str, max_side: int) -> Image.Image:
    with Image.open(path) as im:
        im = ImageOps.exif_transpose(im).convert("RGB")
        w, h = im.size
        if max(w, h) > max_side:
            scale = max_side / float(max(w, h))
            im = im.resize((max(1, int(round(w * scale))), max(1, int(round(h * scale)))), Image.Resampling.LANCZOS)
        return im.copy()


def build_prompt(question_bn: str, options: List[str], short: bool = False) -> str:
    opts_block = "\n".join(f"{LETTERS[i]}. {options[i]}" for i in range(5))
    if short:
        return f"প্রশ্ন: {question_bn}\n{opts_block}\nসঠিক উত্তর:"
    return (
        "আপনি বাংলাদেশের সংস্কৃতি, ইতিহাস, ভূগোল, প্রাকৃতিক বৈচিত্র্য, দৈনন্দিন জীবন এবং বাংলা লেখা পাঠে পারদর্শী একজন ভিজ্যুয়াল-ল্যাঙ্গুয়েজ বিশেষজ্ঞ।\n"
        "ছবিটি মনোযোগ দিয়ে পর্যবেক্ষণ করুন—বিশেষ করে সূক্ষ্ম দৃশ্যমান তথ্য, বাম-ডান অবস্থান, এবং ছবিতে থাকা যেকোনো বাংলা বা ইংরেজি লেখা।\n"
        "নিচের প্রশ্ন এবং পাঁচটি বিকল্প (A, B, C, D, E) পড়ে কেবল সবচেয়ে সঠিক বিকল্পটির ইংরেজি অক্ষর (A, B, C, D অথবা E) নির্বাচন করুন। অন্য কোনো ব্যাখ্যা লিখবেন না।\n\n"
        f"প্রশ্ন: {question_bn}\n"
        f"{opts_block}\n\n"
        "সঠিক উত্তর:"
    )


def build_thinking_prompt(question_bn: str, options: List[str]) -> str:
    """Dedicated step-by-step prompt for enable_thinking=True (no conflicting 'do not explain' rule)."""
    opts_block = "\n".join(f"{LETTERS[i]}. {options[i]}" for i in range(5))
    return (
        "আপনি বাংলাদেশের সংস্কৃতি, ইতিহাস, ভূগোল, প্রাকৃতিক বৈচিত্র্য, দৈনন্দিন জীবন এবং বাংলা লেখা পাঠে পারদর্শী একজন ভিজ্যুয়াল-ল্যাঙ্গুয়েজ বিশেষজ্ঞ।\n"
        "ধাপে ধাপে বিশ্লেষণ করুন:\n"
        "১) ছবিতে থাকা সূক্ষ্ম দৃশ্যমান তথ্য, বাম-ডান অবস্থান এবং যেকোনো বাংলা বা ইংরেজি লেখা (ব্যানার, সাইনবোর্ড, ফলক, নম্বরপ্লেট, ব্যাজ) নির্ভুলভাবে শনাক্ত করুন।\n"
        "২) প্রয়োজনে ছবির তথ্যকে বাংলাদেশের ইতিহাস, ভূগোল, সংস্কৃতি বা বৈজ্ঞানিক জ্ঞানের সাথে যুক্ত করে প্রতিটি বিকল্প যাচাই করুন।\n"
        "৩) সবশেষে নতুন লাইনে ঠিক এই ফরম্যাটে উত্তর লিখুন: Final Answer: X (যেখানে X হলো A, B, C, D অথবা E)।\n\n"
        f"প্রশ্ন: {question_bn}\n"
        f"{opts_block}\n"
    )


# Offline Bangla -> English/Latin species mapping so BioCLIP-2 scores pure-Bangla flora/fauna options accurately
BN_SPECIES_MAP = {
    # Fish
    "ইলিশ": "Tenualosa ilisha Hilsa shad fish", "রুই": "Labeo rohita Rohu carp fish",
    "কাতলা": "Gibelion catla Catla fish", "মৃগেল": "Cirrhinus cirrhosus Mrigal carp fish",
    "কালবাউশ": "Labeo calbasu Orangefin labeo fish", "বোয়াল": "Wallago attu helicopter catfish",
    "বোয়াল": "Wallago attu helicopter catfish", "শোল": "Channa striata striped snakehead fish",
    "টাকি": "Channa punctata spotted snakehead fish", "গজার": "Channa marulius giant snakehead fish",
    "চিতল": "Chitala chitala clown knifefish", "আইড়": "Sperata aor long-whiskered catfish",
    "আইড়": "Sperata aor long-whiskered catfish", "পাঙ্গাশ": "Pangasius pangasius shark catfish",
    "পাঙ্গাস": "Pangasius pangasius shark catfish", "তেলাপিয়া": "Oreochromis niloticus Tilapia fish",
    "তেলাপিয়া": "Oreochromis niloticus Tilapia fish", "কৈ": "Anabas testudineus climbing perch fish",
    "মাগুর": "Clarias batrachus walking catfish", "শিং": "Heteropneustes fossilis stinging catfish",
    "পাবদা": "Ompok pabda Pabdah catfish", "টেংরা": "Mystus tengara Tengara catfish",
    "পুঁটি": "Puntius sophore pool barb fish", "চিংড়ি": "Macrobrachium rosenbergii freshwater prawn shrimp",
    "চিংড়ি": "Macrobrachium rosenbergii freshwater prawn shrimp", "কোরাল": "Lates calcarifer barramundi fish",
    "রূপচাঁদা": "Pampus argenteus silver pomfret fish",
    # Flowers
    "শাপলা": "Nymphaea nouchali white water lily flower", "পদ্ম": "Nelumbo nucifera sacred lotus flower",
    "কৃষ্ণচূড়া": "Delonix regia royal poinciana red flame tree flower", "কৃষ্ণচূড়া": "Delonix regia royal poinciana red flame tree flower",
    "পলাশ": "Butea monosperma flame of the forest orange flower", "শিমুল": "Bombax ceiba red silk cotton tree flower",
    "কদম": "Neolamarckia cadamba burflower tree round yellow flower", "জারুল": "Lagerstroemia speciosa giant crape-myrtle purple flower",
    "জবা": "Hibiscus rosa-sinensis red hibiscus flower", "লাল জবা": "Hibiscus rosa-sinensis red hibiscus flower",
    "রক্তকরবী": "Nerium oleander red oleander flower", "বাগানবিলাস": "Bougainvillea spectabilis bougainvillea flower",
    "মধুমঞ্জরী": "Combretum indicum Rangoon creeper flower", "কচুরিপানা": "Pontederia crassipes water hyacinth flower",
    "কলমি ফুল": "Ipomoea aquatica water spinach morning glory flower", "চাঁদমালা": "Nymphoides indica water snowflake flower",
    "গন্ধরাজ": "Gardenia jasminoides cape jasmine white flower", "শিউলি": "Nyctanthes arbor-tristis night-flowering jasmine",
    "কাশফুল": "Saccharum spontaneum wild sugarcane white grass flower", "সূর্যমুখী": "Helianthus annuus sunflower",
    "গোলাপ": "Rosa rose flower", "সরিষা ফুল": "Brassica juncea yellow mustard flower", "সরিষা": "Brassica juncea yellow mustard field",
    # Leafy greens & Vegetables
    "কলমি শাক": "Ipomoea aquatica water spinach leafy vegetable", "পাট শাক": "Corchorus olitorius jute leaves vegetable",
    "পালং শাক": "Spinacia oleracea spinach leaves", "লাল শাক": "Amaranthus tricolor red amaranth leaves",
    "পুঁই শাক": "Basella alba Malabar spinach vine", "মুলা": "Raphanus sativus white radish",
    "শালগম": "Brassica rapa turnip", "ওলকপি": "Brassica oleracea kohlrabi", "গাজর": "Daucus carota carrot",
    "মিষ্টি আলু": "Ipomoea batatas sweet potato", "আলু": "Solanum tuberosum potato", "বেগুন": "Solanum melongena eggplant brinjal",
    "করলা": "Momordica charantia bitter gourd", "পটল": "Trichosanthes dioica pointed gourd",
    "ঝিঙা": "Luffa acutangula ridged gourd", "লাউ": "Lagenaria siceraria bottle gourd",
    "চালকুমড়া": "Benincasa hispida ash gourd wax gourd", "শসা": "Cucumis sativus cucumber",
    "শিম": "Lablab purpureus hyacinth bean", "বরবটি": "Vigna unguiculata yardlong bean",
    "মটরশুঁটি": "Pisum sativum green pea", "টমেটো": "Solanum lycopersicum tomato",
    # Fruits & Crops & Trees
    "আম": "Mangifera indica mango fruit", "কাঁঠাল": "Artocarpus heterophyllus jackfruit",
    "লিচু": "Litchi chinensis lychee fruit", "পেঁপে": "Carica papaya papaya fruit",
    "আনারস": "Ananas comosus pineapple fruit", "কলা": "Musa acuminata banana fruit",
    "পেয়ারা": "Psidium guajava guava fruit", "পেয়ারা": "Psidium guajava guava fruit",
    "জাম": "Syzygium cumini Java plum black plum fruit", "করমচা": "Carissa carandas Bengal currant fruit",
    "লুকলুকি": "Flacourtia jangomas Indian coffee plum", "আলুবোখারা": "Prunus domestica plum",
    "কালো আঙুর": "Vitis vinifera black grapes", "তরমুজ": "Citrullus lanatus watermelon",
    "ধান": "Oryza sativa rice paddy crop", "গম": "Triticum aestivum wheat crop",
    "ভুট্টা": "Zea mays maize corn crop", "পাট": "Corchorus capsularis jute plant fiber",
    "যব": "Hordeum vulgare barley crop", "জোয়ার": "Sorghum bicolor sorghum crop",
    "কেওড়া": "Sonneratia apetala mangrove apple tree", "কেওড়া": "Sonneratia apetala mangrove apple tree",
    "ঝাউ": "Casuarina equisetifolia whistling pine casuarina tree", "গেওয়া": "Excoecaria agallocha mangrove tree",
    "বাইন": "Avicennia officinalis Indian mangrove tree", "সুন্দরী": "Heritiera fomes Sundari mangrove tree",
    "সুপারিগাছ": "Areca catechu betel nut palm tree", "কলাগাছ": "Musa banana plant", "কলা গাছ": "Musa banana plant",
    "পেঁপেগাছ": "Carica papaya tree", "পেঁপে গাছ": "Carica papaya tree", "রাবারগাছ": "Hevea brasiliensis rubber tree",
    "চা-গাছ": "Camellia sinensis tea bush plant", "কচু গাছ": "Colocasia esculenta taro elephant ear plant",
    "ফার্ন": "Polypodiopsida fern plant", "আদা গাছ": "Zingiber officinale ginger plant",
    # Birds & Animals
    "দোয়েল": "Copsychus saularis Oriental magpie-robin bird", "দোয়েল": "Copsychus saularis Oriental magpie-robin bird",
    "শালিক": "Acridotheres tristis common myna bird", "কোকিল": "Eudynamys scolopaceus Asian koel bird",
    "ময়না": "Gracula religiosa hill myna bird", "মাছরাঙা": "Alcedo atthis kingfisher bird",
    "বক": "Ardea alba white egret heron bird", "কাক": "Corvus splendens house crow bird",
    "টিয়া": "Psittacula krameri rose-ringed parakeet", "ঘুঘু": "Spilopelia chinensis spotted dove",
    "রয়েল বেঙ্গল টাইগার": "Panthera tigris tigris Bengal tiger", "মহিষ": "Bubalus bubalis water buffalo",
    "গরু": "Bos indicus zebu cattle cow", "ঘোড়া": "Equus caballus horse", "ঘোড়া": "Equus caballus horse",
    "ছাগল": "Capra hircus goat", "গাধা": "Equus asinus donkey", "খচ্চর": "Equus mulus mule",
}


def bioclip_option_to_prompt(opt: str) -> str:
    m = re.search(r"\(([A-Za-z][A-Za-z\s\-]+)\)", opt)
    if m:
        return f"a photo of {m.group(1).strip()}"
    s = opt.strip()
    if re.search(r"[A-Za-z]{3,}", s):
        return f"a photo of {s}"
    if s in BN_SPECIES_MAP:
        return f"a photo of {BN_SPECIES_MAP[s]}"
    for k, v in BN_SPECIES_MAP.items():
        if k in s:
            return f"a photo of {v}"
    return f"a photo of {s}"


def parse_letter_defensive(text: str) -> Optional[str]:
    if not text:
        return None
    # Strip thinking block if model emitted raw <think>...</think>
    if "</think>" in text:
        text = text.split("</think>")[-1]
    t = text.strip().upper()
    # Prefer explicit final answer pattern at end
    matches = re.findall(r"(?<![A-Z])([ABCDE])(?![A-Z])", t)
    if not matches:
        return None
    return matches[-1]


def softmax_np(x: np.ndarray) -> np.ndarray:
    x = np.asarray(x, dtype=np.float64)
    x = x - np.max(x)
    e = np.exp(x)
    return e / np.sum(e)


def log_softmax_np(x: np.ndarray) -> np.ndarray:
    x = np.asarray(x, dtype=np.float64)
    m = np.max(x)
    return (x - m) - np.log(np.sum(np.exp(x - m)))


def unpermute_probs(perm_probs: np.ndarray, perm: List[int]) -> np.ndarray:
    """Map probabilities from displayed order `perm` back to canonical option indices 0..4."""
    out = np.zeros(5, dtype=np.float64)
    for disp_idx, orig_idx in enumerate(perm):
        out[orig_idx] = perm_probs[disp_idx]
    return out


def compute_pride_prior(raw_perm_probs_list: List[List[np.ndarray]]) -> np.ndarray:
    """
    Estimate systematic position/label prior q = [q_A..q_E] from cyclic/balanced permutations.
    `raw_perm_probs_list`: list over calibration items of [p_perm0, p_perm1, ...], each in DISPLAYED order.
    """
    acc = np.zeros(5, dtype=np.float64)
    n = 0
    for item_perms in raw_perm_probs_list:
        for p in item_perms:
            acc += np.asarray(p, dtype=np.float64)
            n += 1
    prior = acc / max(1, n)
    return np.clip(prior, 1e-6, 1.0)


def apply_pride(probs_obs: np.ndarray, prior: np.ndarray) -> np.ndarray:
    adj = np.asarray(probs_obs, dtype=np.float64) / np.clip(prior, 1e-6, 1.0)
    s = np.sum(adj)
    return adj / s if s > 0 else np.full(5, 0.2)


def aggregate_perm_logprobs(unpermed_probs_list: List[np.ndarray]) -> Tuple[np.ndarray, bool]:
    """Geometric-mean aggregation of unpermuted probability vectors + stability flag."""
    log_sum = np.zeros(5, dtype=np.float64)
    preds = []
    for p in unpermed_probs_list:
        p_clip = np.clip(np.asarray(p, dtype=np.float64), 1e-12, 1.0)
        log_sum += np.log(p_clip)
        preds.append(int(np.argmax(p_clip)))
    agg = softmax_np(log_sum / len(unpermed_probs_list))
    return agg, (len(set(preds)) == 1)


def resolve_letter_token_ids(tokenizer) -> Dict[str, List[int]]:
    """Find all single-token surface forms ('A', ' A') for each choice letter."""
    mapping = {}
    for ch in LETTERS:
        ids = []
        for surface in (ch, f" {ch}", f"\n{ch}"):
            toks = tokenizer.encode(surface, add_special_tokens=False)
            if len(toks) == 1 and toks[0] not in ids:
                ids.append(toks[0])
        if not ids:
            # Fallback: last token of encoding
            toks = tokenizer.encode(ch, add_special_tokens=False)
            ids = [toks[-1]]
        mapping[ch] = ids
    return mapping


def extract_choice_probs_from_logits(last_logits, letter_ids: Dict[str, List[int]]) -> Tuple[np.ndarray, float, int]:
    """LogSumExp over all single-token IDs per letter, then softmax over A-E.
    Also returns total vocab probability mass landing on A-E tokens + raw argmax token ID (for prefill diagnostics)."""
    import torch

    logits_f32 = last_logits.float()
    all_ids = [tid for ch in LETTERS for tid in letter_ids[ch]]
    full_log_z = torch.logsumexp(logits_f32, dim=0).item()
    letter_log_z = torch.logsumexp(logits_f32[all_ids], dim=0).item()
    letter_mass = float(math.exp(max(-50.0, letter_log_z - full_log_z)))
    top1_id = int(torch.argmax(logits_f32).item())

    scores = []
    for ch in LETTERS:
        ids = letter_ids[ch]
        vals = logits_f32[ids]
        scores.append(torch.logsumexp(vals, dim=0).item())
    return softmax_np(np.array(scores, dtype=np.float64)), letter_mass, top1_id


def load_vlm(spec: dict, gpu_id: int):
    import torch
    from transformers import (
        AutoModelForImageTextToText,
        AutoModelForMultimodalLM,
        AutoProcessor,
        BitsAndBytesConfig,
    )

    compute_dt = torch.float32 if spec.get("compute_dtype") == "float32" else torch.float16
    bnb_cfg = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_compute_dtype=compute_dt,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_use_double_quant=True,
    )
    loader_cls = AutoModelForMultimodalLM if spec["loader"] == "multimodal" else AutoModelForImageTextToText
    candidates = [spec["hf_id"]] + ([spec["fallback_id"]] if spec.get("fallback_id") else [])
    last_err = None
    for repo_id in candidates:
        try:
            print(f"[GPU {gpu_id}] Loading {repo_id} (NF4 4-bit, {compute_dt}, {spec.get('attn_impl', 'sdpa')})...")
            processor = AutoProcessor.from_pretrained(repo_id, trust_remote_code=spec["trust_remote_code"])
            model = loader_cls.from_pretrained(
                repo_id,
                quantization_config=bnb_cfg,
                device_map={"": f"cuda:{gpu_id}"},
                torch_dtype=compute_dt,
                attn_implementation=spec.get("attn_impl", "sdpa"),
                trust_remote_code=spec["trust_remote_code"],
            ).eval()
            return repo_id, processor, model
        except Exception as e:
            print(f"[GPU {gpu_id}] Failed loading {repo_id}: {e}")
            last_err = e
    raise RuntimeError(f"Could not load any checkpoint for {spec['hf_id']}: {last_err}")


def prepare_inputs(processor, spec: dict, image: Image.Image, prompt_text: str, hi_res: bool, enable_thinking: bool, device, model_dtype=None):
    import torch
    # Image ALWAYS before text (required best practice for Gemma 4, clean for all VLMs)
    messages = [
        {
            "role": "user",
            "content": [
                {"type": "image", "image": image},
                {"type": "text", "text": prompt_text},
            ],
        }
    ]
    ct_kwargs = {"tokenize": False, "add_generation_prompt": True}
    if spec["supports_thinking"]:
        if spec["think_kwarg_style"] == "direct":
            ct_kwargs["enable_thinking"] = enable_thinking
        elif spec["think_kwarg_style"] == "nested":
            ct_kwargs["chat_template_kwargs"] = {"enable_thinking": enable_thinking}

    try:
        rendered = processor.apply_chat_template(messages, **ct_kwargs)
    except TypeError:
        # Fallback if a specific fallback checkpoint (e.g. Gemma 3 / Qwen3-VL) doesn't take enable_thinking
        rendered = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)

    proc_kwargs = {"text": [rendered], "images": [image], "return_tensors": "pt"}
    if spec["family"] == "qwen":
        proc_kwargs["min_pixels"] = spec["min_pixels"]
        proc_kwargs["max_pixels"] = spec["hi_max_pixels"] if hi_res else spec["std_max_pixels"]
    elif spec["family"] == "gemma4":
        proc_kwargs["max_soft_tokens"] = spec["hi_soft_tokens"] if hi_res else spec["std_soft_tokens"]

    try:
        inputs = processor(**proc_kwargs)
    except TypeError:
        inputs = processor(text=[rendered], images=[image], return_tensors="pt")
    out = {}
    for k, v in inputs.items():
        if hasattr(v, "to"):
            if model_dtype is not None and torch.is_floating_point(v):
                out[k] = v.to(device=device, dtype=model_dtype)
            else:
                out[k] = v.to(device=device)
        else:
            out[k] = v
    return out


def run_bioclip_worker(rows: List[dict], data_dir: str, gpu_id: int, out_path: str):
    import open_clip
    import torch

    device = f"cuda:{gpu_id}" if torch.cuda.is_available() else "cpu"
    model, _, preprocess = open_clip.create_model_and_transforms("hf-hub:imageomics/bioclip-2")
    tokenizer = open_clip.get_tokenizer("hf-hub:imageomics/bioclip-2")
    model = model.to(device).eval()

    results = []
    with torch.inference_mode():
        for r in rows:
            t0 = time.time()
            img = load_image_safe(os.path.join(data_dir, r["image"]), 1024)
            img_t = preprocess(img).unsqueeze(0).to(device)
            prompts = [bioclip_option_to_prompt(o) for o in r["options_bn"]]
            txt_t = tokenizer(prompts).to(device)
            im_f = model.encode_image(img_t)
            tx_f = model.encode_text(txt_t)
            im_f = im_f / im_f.norm(dim=-1, keepdim=True)
            tx_f = tx_f / tx_f.norm(dim=-1, keepdim=True)
            logits = (100.0 * (im_f @ tx_f.T)).squeeze(0).cpu().numpy()
            probs = softmax_np(logits)
            results.append({
                "id": r["id"],
                "model": "imageomics/bioclip-2",
                "primary_type": r.get("primary_type", "UNKNOWN"),
                "gold": r.get("answer"),
                "probs_raw": probs.tolist(),
                "probs_3perm": probs.tolist(),
                "perm_raw_list": [probs.tolist()],
                "perm_stable": True,
                "pred_think": None,
                "latency_sec": round(time.time() - t0, 4),
            })
    with open(out_path, "w", encoding="utf-8") as f:
        for rec in results:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")


def run_vlm_worker(
    gpu_id: int,
    model_key: str,
    rows: List[dict],
    data_dir: str,
    out_path: str,
    n_perms: int,
    enable_selective_think: bool,
    think_conf_thresh: float,
    short_prompt: bool,
    adaptive_perm_thresh: float = 0.0,
):
    import torch

    spec = MODEL_REGISTRY[model_key]
    if spec["family"] == "bioclip":
        run_bioclip_worker(rows, data_dir, gpu_id, out_path)
        return

    torch.cuda.set_device(gpu_id)
    device = torch.device(f"cuda:{gpu_id}")
    used_repo, processor, model = load_vlm(spec, gpu_id)
    tokenizer = getattr(processor, "tokenizer", processor)
    letter_ids = resolve_letter_token_ids(tokenizer)
    print(f"[GPU {gpu_id}] {used_repo} letter token IDs: {letter_ids}")

    perms_to_run = PERMS[:n_perms]
    results = []
    peak_vram = 0.0

    for idx, r in enumerate(rows):
        t0 = time.time()
        hi_res = is_hi_res_needed(r["question_bn"])
        max_side = spec["hi_max_side"] if hi_res else spec["max_side"]
        image = load_image_safe(os.path.join(data_dir, r["image"]), max_side)

        perm_raw_list = []
        unpermed_list = []
        letter_mass_p0 = 0.0
        with torch.inference_mode():
            for p_idx, perm in enumerate(perms_to_run):
                disp_opts = [r["options_bn"][i] for i in perm]
                prompt_text = build_prompt(r["question_bn"], disp_opts, short=short_prompt)
                use_amp = (spec.get("compute_dtype") != "float32")
                try:
                    inputs = prepare_inputs(processor, spec, image, prompt_text, hi_res, enable_thinking=False, device=device, model_dtype=model.dtype)
                    with torch.amp.autocast("cuda", dtype=torch.float16, enabled=use_amp):
                        out = model(**inputs)
                except torch.cuda.OutOfMemoryError:
                    torch.cuda.empty_cache()
                    small_img = load_image_safe(os.path.join(data_dir, r["image"]), 896)
                    inputs = prepare_inputs(processor, spec, small_img, prompt_text, False, enable_thinking=False, device=device, model_dtype=model.dtype)
                    with torch.amp.autocast("cuda", dtype=torch.float16, enabled=use_amp):
                        out = model(**inputs)
                p_disp, lmass, top1_id = extract_choice_probs_from_logits(out.logits[0, -1], letter_ids)
                if p_idx == 0:
                    letter_mass_p0 = lmass
                    if idx < 5:
                        tok_str = repr(tokenizer.decode([top1_id]))
                        print(f"[GPU {gpu_id}] diag {r['id']}: top1={tok_str} (id={top1_id}), letter_mass={lmass:.3f}, p0={np.round(p_disp, 3).tolist()}")
                perm_raw_list.append(p_disp.tolist())
                unpermed_list.append(unpermute_probs(p_disp, perm))
                del inputs, out
                # Adaptive permutation gating for fast full-test/hidden-test runs
                if p_idx == 0 and adaptive_perm_thresh > 0.0 and float(np.max(p_disp)) >= adaptive_perm_thresh and not is_2hop_question(r["question_bn"]):
                    break

        probs_raw = unpermed_list[0]
        probs_3perm, perm_stable = aggregate_perm_logprobs(unpermed_list)

        # Selective thinking gate (uses dedicated 2-hop reasoning prompt + 768 token budget)
        pred_think = None
        should_think = (
            enable_selective_think
            and spec["supports_thinking"]
            and (is_2hop_question(r["question_bn"]) or float(np.max(probs_3perm)) < think_conf_thresh or not perm_stable)
        )
        if should_think:
            prompt_text = build_thinking_prompt(r["question_bn"], r["options_bn"])
            use_amp = (spec.get("compute_dtype") != "float32")
            with torch.inference_mode():
                try:
                    inputs = prepare_inputs(processor, spec, image, prompt_text, hi_res, enable_thinking=True, device=device, model_dtype=model.dtype)
                    with torch.amp.autocast("cuda", dtype=torch.float16, enabled=use_amp):
                        gen = model.generate(**inputs, max_new_tokens=768, do_sample=False)
                except torch.cuda.OutOfMemoryError:
                    torch.cuda.empty_cache()
                    small_img = load_image_safe(os.path.join(data_dir, r["image"]), 896)
                    inputs = prepare_inputs(processor, spec, small_img, prompt_text, False, enable_thinking=True, device=device, model_dtype=model.dtype)
                    with torch.amp.autocast("cuda", dtype=torch.float16, enabled=use_amp):
                        gen = model.generate(**inputs, max_new_tokens=768, do_sample=False)
                in_len = inputs["input_ids"].shape[-1]
                decoded = processor.decode(gen[0][in_len:], skip_special_tokens=False)
                if hasattr(processor, "parse_response"):
                    try:
                        parsed = processor.parse_response(decoded)
                        decoded = parsed.get("response", decoded)
                    except Exception:
                        pass
                pred_think = parse_letter_defensive(decoded)
                del inputs, gen

        vram_gb = torch.cuda.max_memory_allocated(gpu_id) / (1024 ** 3)
        peak_vram = max(peak_vram, vram_gb)

        rec = {
            "id": r["id"],
            "model": used_repo,
            "model_key": model_key,
            "primary_type": r.get("primary_type", "UNKNOWN"),
            "gold": r.get("answer"),
            "probs_raw": probs_raw.tolist(),
            "probs_3perm": probs_3perm.tolist(),
            "perm_raw_list": perm_raw_list,
            "n_perms_used": len(unpermed_list),
            "letter_mass_p0": round(letter_mass_p0, 4),
            "perm_stable": perm_stable,
            "pred_think": pred_think,
            "hi_res": hi_res,
            "latency_sec": round(time.time() - t0, 4),
            "peak_vram_gb": round(peak_vram, 2),
        }
        results.append(rec)
        if (idx + 1) % 25 == 0 or (idx + 1) == len(rows):
            print(f"[GPU {gpu_id}] {model_key}: {idx+1}/{len(rows)} done | avg {np.mean([x['latency_sec'] for x in results]):.2f}s | peak VRAM {peak_vram:.2f} GB")

    with open(out_path, "w", encoding="utf-8") as f:
        for rec in results:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")

    del model, processor
    gc.collect()
    torch.cuda.empty_cache()


def finalize_and_write(shard_paths: List[str], ordered_ids: List[str], final_jsonl: str, sub_csv: Optional[str] = None):
    records = {}
    for sp in shard_paths:
        with open(sp, encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    rec = json.loads(line)
                    records[rec["id"]] = rec
        os.remove(sp)

    ordered = [records[rid] for rid in ordered_ids]

    # Post-hoc PriDe prior estimation from displayed-order probabilities
    prior = compute_pride_prior([[np.array(p) for p in r["perm_raw_list"]] for r in ordered])
    for r in ordered:
        r["probs_pride"] = apply_pride(np.array(r["probs_raw"]), prior).tolist()
        r["pride_prior"] = prior.tolist()

    with open(final_jsonl, "w", encoding="utf-8") as f:
        for r in ordered:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    # Quick summary if gold labels exist
    first_gold = ordered[0].get("gold") if ordered else None
    if isinstance(first_gold, str) and first_gold in LETTERS:
        acc_raw = np.mean([LETTERS[int(np.argmax(r["probs_raw"]))] == r["gold"] for r in ordered])
        acc_pride = np.mean([LETTERS[int(np.argmax(r["probs_pride"]))] == r["gold"] for r in ordered])
        acc_3p = np.mean([LETTERS[int(np.argmax(r["probs_3perm"]))] == r["gold"] for r in ordered])
        acc_thk = np.mean([(r["pred_think"] or LETTERS[int(np.argmax(r["probs_3perm"]))]) == r["gold"] for r in ordered])
        print(f"=== FINAL {final_jsonl} (n={len(ordered)}) ===")
        print(f"  1-Pass Raw      : {100*acc_raw:.2f}%")
        print(f"  1-Pass PriDe    : {100*acc_pride:.2f}% (prior={np.round(prior, 3).tolist()})")
        print(f"  3-Perm Averaged : {100*acc_3p:.2f}%")
        print(f"  + Sel. Thinking : {100*acc_thk:.2f}%")

    if sub_csv:
        with open(sub_csv, "w", encoding="utf-8", newline="") as f:
            w = csv.writer(f)
            w.writerow(["id", "answer"])
            for r in ordered:
                pt = r.get("pred_think")
                if isinstance(pt, str) and pt in LETTERS:
                    ans = pt
                elif r.get("n_perms_used", 3) == 1:
                    ans = LETTERS[int(np.argmax(r["probs_pride"]))]
                else:
                    ans = LETTERS[int(np.argmax(r["probs_3perm"]))]
                assert ans in LETTERS
                w.writerow([r["id"], ans])
        print(f"Wrote verified submission: {sub_csv} ({len(ordered)} rows)")


def resolve_data_dir(data_dir: str) -> str:
    if os.path.exists(os.path.join(data_dir, "train.jsonl")):
        return data_dir
    for root, _, files in os.walk("/kaggle/input"):
        if "train.jsonl" in files:
            print(f"Auto-discovered data_dir: {root}")
            return root
    raise FileNotFoundError(f"Could not find train.jsonl under {data_dir} or /kaggle/input")


def load_rows_for_mode(data_dir: str, split_csv: Optional[str], mode: str) -> Tuple[str, List[dict]]:
    data_dir = resolve_data_dir(data_dir)
    fn = "test.jsonl" if mode == "test" else "train.jsonl"
    with open(os.path.join(data_dir, fn), encoding="utf-8") as f:
        rows = [json.loads(line) for line in f if line.strip()]
    if mode == "val500":
        assert split_csv and os.path.exists(split_csv), f"Missing val500 split CSV: {split_csv}"
        meta = {}
        order = []
        with open(split_csv, encoding="utf-8") as f:
            for r in csv.DictReader(f):
                meta[r["id"]] = r["primary_type"]
                order.append(r["id"])
        by_id = {r["id"]: r for r in rows}
        selected = []
        for rid in order:
            item = dict(by_id[rid])
            item["primary_type"] = meta[rid]
            selected.append(item)
        return data_dir, selected
    return data_dir, rows


def self_check():
    """Fast CPU unit check for permutation math, PriDe debiasing, and defensive parsing."""
    p = np.array([0.05, 0.70, 0.10, 0.10, 0.05])
    # Suppose original option 1 is always strongly favored under every permutation
    unpermed = []
    raw_perms = []
    for perm in PERMS:
        disp = np.array([p[i] for i in perm])
        raw_perms.append(disp)
        unpermed.append(unpermute_probs(disp, perm))
    agg, stable = aggregate_perm_logprobs(unpermed)
    assert stable and int(np.argmax(agg)) == 1
    prior = compute_pride_prior([raw_perms])
    assert abs(np.sum(prior) - 1.0) < 1e-6
    assert parse_letter_defensive("<think>maybe A or B</think>\nFinal Answer: D") == "D"
    assert parse_letter_defensive("No letter here") is None
    assert "Delonix regia" in bioclip_option_to_prompt("কৃষ্ণচূড়া")
    assert "Labeo rohita" in bioclip_option_to_prompt("ল্যাবিও রোহিতা (Labeo rohita)")
    assert "অন্য কোনো ব্যাখ্যা লিখবেন না" not in build_thinking_prompt("প্রশ্ন?", ["a", "b", "c", "d", "e"])
    # Test finalize_and_write with test-mode gold=None records
    import tempfile
    with tempfile.TemporaryDirectory() as td:
        sp = os.path.join(td, "shard.jsonl")
        recs = [
            {
                "id": "test_00001", "gold": None,
                "probs_raw": [0.05, 0.80, 0.05, 0.05, 0.05],
                "probs_3perm": [0.05, 0.80, 0.05, 0.05, 0.05],
                "perm_raw_list": [[0.05, 0.80, 0.05, 0.05, 0.05]],
                "n_perms_used": 1, "pred_think": None,
            },
            {
                "id": "test_00002", "gold": None,
                "probs_raw": [0.05, 0.05, 0.05, 0.80, 0.05],
                "probs_3perm": [0.05, 0.05, 0.05, 0.80, 0.05],
                "perm_raw_list": [[0.05, 0.05, 0.05, 0.80, 0.05], [0.05, 0.80, 0.05, 0.05, 0.05], [0.80, 0.05, 0.05, 0.05, 0.05]],
                "n_perms_used": 3, "pred_think": None,
            },
        ]
        with open(sp, "w", encoding="utf-8") as f:
            for r in recs:
                f.write(json.dumps(r) + "\n")
        out_j = os.path.join(td, "out.jsonl")
        out_c = os.path.join(td, "sub.csv")
        finalize_and_write([sp], ["test_00001", "test_00002"], out_j, out_c)
        with open(out_c, encoding="utf-8") as f:
            lines = [l.strip() for l in f if l.strip()]
        assert lines == ["id,answer", "test_00001,B", "test_00002,D"], lines
    print("kaggle_zeroshot_bakeoff.py self_check PASSED.")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", choices=list(MODEL_REGISTRY.keys()), default="qwen35_9b")
    ap.add_argument("--mode", choices=["val500", "test", "self_check"], default="val500")
    ap.add_argument("--data_dir", default="/kaggle/input/ruet-cse-fest-2-k-27-datathon")
    ap.add_argument("--split_csv", default="/kaggle/working/val_bakeoff_500.csv")
    ap.add_argument("--out_dir", default="/kaggle/working/preds")
    ap.add_argument("--n_perms", type=int, default=3, choices=[1, 3])
    ap.add_argument("--think", action="store_true", help="Enable selective thinking on uncertain/2-hop items")
    ap.add_argument("--think_thresh", type=float, default=0.72)
    ap.add_argument("--adaptive_perm_thresh", type=float, default=0.0, help="Skip perms 2-3 if p0 max_prob >= thresh (e.g. 0.90 for fast test)")
    ap.add_argument("--short_prompt", action="store_true")
    ap.add_argument("--n_gpus", type=int, default=0, help="0 = auto-detect CUDA count")
    args = ap.parse_args()

    if args.mode == "self_check":
        self_check()
        return

    import torch

    os.makedirs(args.out_dir, exist_ok=True)
    data_dir, rows = load_rows_for_mode(args.data_dir, args.split_csv, args.mode)
    args.data_dir = data_dir
    ordered_ids = [r["id"] for r in rows]

    n_gpus = args.n_gpus if args.n_gpus > 0 else max(1, torch.cuda.device_count())
    print(f"Running {args.model} on mode={args.mode} ({len(rows)} samples) across {n_gpus} GPU(s)...")

    shard_paths = []
    if n_gpus == 1:
        sp = os.path.join(args.out_dir, f"_{args.model}_{args.mode}_gpu0.jsonl")
        shard_paths.append(sp)
        run_vlm_worker(0, args.model, rows, args.data_dir, sp, args.n_perms, args.think, args.think_thresh, args.short_prompt, args.adaptive_perm_thresh)
    else:
        mp.set_start_method("spawn", force=True)
        procs = []
        for g in range(n_gpus):
            shard_rows = rows[g::n_gpus]
            sp = os.path.join(args.out_dir, f"_{args.model}_{args.mode}_gpu{g}.jsonl")
            shard_paths.append(sp)
            p = mp.Process(
                target=run_vlm_worker,
                args=(g, args.model, shard_rows, args.data_dir, sp, args.n_perms, args.think, args.think_thresh, args.short_prompt, args.adaptive_perm_thresh),
            )
            p.start()
            procs.append(p)
        for p in procs:
            p.join()
            if p.exitcode != 0:
                raise RuntimeError(f"Worker process failed with exit code {p.exitcode}")

    final_jsonl = os.path.join(args.out_dir, f"preds_{args.model}_{args.mode}.jsonl")
    sub_csv = os.path.join(args.out_dir, "submission.csv") if args.mode == "test" else None
    finalize_and_write(shard_paths, ordered_ids, final_jsonl, sub_csv)


if __name__ == "__main__":
    main()

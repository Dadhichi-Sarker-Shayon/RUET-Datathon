"""Create locked 5-fold stratified split (folds.csv) + 500-sample bake-off split (val_bakeoff_500.csv)."""
import csv, json, os, re
from collections import Counter, defaultdict

BASE = r"G:\My Drive\RUET Datathon\data\ruet-cse-fest-2-k-27-datathon"
OUT_DIR = r"G:\My Drive\RUET Datathon\splits"
os.makedirs(OUT_DIR, exist_ok=True)


def classify_primary(q: str) -> str:
    has_ocr = bool(re.search(
        r"(লেখা|ব্যানার|সাইনবোর্ড|পোস্টার|ফলক|বইয়ের নাম|পত্রিকা|শিরোনাম|অক্ষরে|স্লোগান|নম্বর|প্লেট|লিখিত|লিখেছে|বোর্ডে|দাম কত|মূল্য কত|প্ল্যাকার্ড|ফেস্টুন|তোরণ|নামোল্লিখিত|দেয়াললিখন|ক্যাপশন|লোগো|সিল|টিকিট|মোড়কে|প্যাকেটে|লেবেলে|স্টলে|স্টলটি কোন প্রকাশনীর|নোটিশে|পঙ্‌ক্তি)",
        q,
    ))
    has_hop2 = bool(re.search(
        r"(কোন জেলা|কোন উপজেলা|কোন বিভাগ|কোন শহরে|কোন দেশে|কোথায় অবস্থিত|কোথায় অবস্থিত|স্থপতি|প্রতিষ্ঠাতা|রচয়িতা|লেখক|কবি কে|কত সালে|কোন সালে|কোন তারিখে|কোন সংস্থা|কোন মন্ত্রণালয়|সদরদপ্তর|আদি নিবাস|বৈজ্ঞানিক নাম|উদ্ভিদ পরিবার|পরিবারের অন্তর্ভুক্ত|জিআই|ইউনেস্কো|কোন আমলে|কার শাসনামলে|উপাধি|প্রতিষ্ঠিত হয়|অনুপাত কত|কোন দেশের জাতীয়|কোন দেশের রাষ্ট্রপ্রধান|কতজন .* জনগোষ্ঠী|কতটি দল|কোন সংগীত ঐতিহ্য|কোন সম্প্রদায়|কোন সম্প্রদায়|কোন রাজনৈতিক দল|নির্বাচনী প্রতীক|রাজনৈতিক জোট|সম্পর্কে কোনটি সঠিক|কোন ঐতিহাসিক ঘটনা|কোন আন্দোলনের|কতটি করে ঘুঁটি|মূল প্রণেতা|প্রথম নারী|কোন ঋতুর প্রতীক|কোন নদীর তীরে)",
        q,
    ))
    if has_ocr and has_hop2:
        return "2HOP_OCR_TO_KNOWLEDGE"
    if has_ocr:
        return "1HOP_DIRECT_OCR"
    if re.search(r"(অভিনেত্রী|অভিনেতা|ব্যক্তিটি কে|ইনি কে|ইনি কোন|গায়ক|গায়িকা|শিল্পী কে|ব্যান্ড দল|কবি কে|লেখক কে|খেলোয়াড়|পরিচয় কোনটি|কোন মন্ত্রণালয়ের মন্ত্রী|কোন দেশের রাষ্ট্রপ্রধান|কে বক্তব্য|হাত নাড়ানো .* পরিচয়)", q):
        return "PERSON_CELEB_ID"
    if has_hop2:
        return "2HOP_VISUAL_TO_KNOWLEDGE"
    if re.search(r"(বৈজ্ঞানিক নাম|উদ্ভিদ পরিবার|পরিবারের অন্তর্ভুক্ত|আদি নিবাস|প্রজাতি)", q):
        return "BIO_SCIENCE_TAXONOMY"
    if re.search(r"(কয়টি|কতটি|কতজন|কতগুলো|সংখ্যা কত|কটি |কয়টি|কত জন|মোট কত)", q):
        return "COUNTING"
    if re.search(r"(স্মৃতিসৌধ|স্মৃতিস্তম্ভ|ভাস্কর্য|স্থপতি|মসজিদ|মন্দির|গির্জা|প্যাগোডা|মাজার|দুর্গ|কিল্লা|প্রাসাদ|মুঘল|ঐতিহাসিক|মুক্তিযুদ্ধ|ভাষা আন্দোলন|ইতিহাস|স্থাপনা|ভবনটির|সেতুটির|বিশ্ববিদ্যালয়|বিশ্ববিদ্যালয়)", q):
        return "LANDMARK_ARCH_HIST"
    if re.search(r"(কোন জেলা|কোন উপজেলা|কোন বিভাগ|কোন শহর|কোথায়|কোথায়|কোন এলাকায়|কোন স্থানে|অবস্থিত|কোন নদী|কোন হ্রদ|হ্রদটির নাম|ঝরনাটি|পাহাড়|দ্বীপ|সমুদ্রসৈকত|কোন দেশের)", q):
        return "GEOGRAPHY_PLACE"
    if re.search(r"(উৎসব|ধর্ম|ধর্মীয়|ধর্মীয়|উপলক্ষ|অনুষ্ঠান|দিবস|পূজা|ঈদ|রমজান|বৈশাখ|ফাল্গুন|ঐতিহ্য|সংস্কৃতি|প্রতীক|জাতীয়|জাতীয়|নৃগোষ্ঠী|আচার|নামাজের|রুকন|তিলক|শোভাযাত্রা|মেলাটি|বাদ্যযন্ত্র|নৃত্য|লোকজ|পালাগান)", q):
        return "CULTURE_RELIGION_FEST"
    if re.search(r"(মাছ|জালটি|জালের|ফাঁদ|মাছ ধরার|নৌকা|খেলা|খেলছে|খেলনা|যানটি|যানবাহন|সরঞ্জাম|উপকরণ|যন্ত্র|ঝুড়ি|পাত্রে|সূচিকর্ম|শিল্প|তৈরি করছেন|বুনছেন|কারিগর|তাঁত|মাটির)", q):
        return "LOCAL_CRAFT_GEAR_GAME"
    if re.search(r"(ফল|শাক|সবজি|খাবার|মিষ্টি|পিঠা|পাখি|প্রাণী|গাছ|ফুল|উদ্ভিদ|ফসল|ধান|চাষ|চা-বাগান|মসলা|পাতা|বীজ)", q):
        return "FLORA_FAUNA_FOOD"
    if re.search(r"(পেশা কী|কোন পেশা|কোন পেশাজীবী|কোন সংগঠনের|কোন বাহিনীর)", q):
        return "PROFESSION_ORG"
    if re.search(r"(রঙ|রং|রঙের|পরনে|পোশাক|শাড়ি|পাঞ্জাবি|লুঙ্গি|ওড়না|টি-শার্ট|শার্ট|টুপি|জুতা|হেলমেট|টাই|ব্লেজার|চাদর|গামছা|চশমা)", q):
        return "COLOR_ATTIRE"
    if re.search(r"(বাঁ |বাম |ডান |পাশে|পেছনে|সামনে|উপরে|ওপরে|নিচে|মাঝে|সাপেক্ষে|কোন দিকে|কোন অংশে|অবস্থান|সর্ববামে|সর্বডানে|একেবারে বাম|একেবারে ডান|মধ্যবর্তী)", q):
        return "SPATIAL_GROUNDING"
    if re.search(r"(কী করছেন|কী করছে|কাজ করছেন|কী ঘটছে|পরিস্থিতি|কী হচ্ছে|কী নিয়ে|বহন|ধরে আছেন|হাতে কী|মাথায় কী|কোমরে কী|কাঁধে কী|পায়ের|ভেতরে কী|উপর কী|পড়ে আছে|ঝুলছে|ভাসছে|রাখা আছে|ব্যবহার করছেন|কীভাবে|উদ্দেশ্য কী|কী শুকানো|কী বিক্রি|কী মাপ)", q):
        return "ACTION_OBJECT_SCENE"
    return "OTHER"


def main():
    with open(os.path.join(BASE, "train.jsonl"), encoding="utf-8") as f:
        rows = [json.loads(line) for line in f if line.strip()]

    # Deterministic stratified 5-fold assignment by (primary_type, answer) without external deps
    import random
    rng = random.Random(42)
    strata = defaultdict(list)
    for r in rows:
        ptype = classify_primary(r["question_bn"])
        strata[(ptype, r["answer"])].append((r["id"], ptype, r["answer"]))

    records = []
    fold_cursor = 0
    for key in sorted(strata):
        bucket = strata[key]
        rng.shuffle(bucket)
        for rid, ptype, ans in bucket:
            records.append({"id": rid, "fold": fold_cursor % 5, "primary_type": ptype, "answer": ans})
            fold_cursor += 1

    # Preserve original train.jsonl order
    by_id = {rec["id"]: rec for rec in records}
    ordered = [by_id[r["id"]] for r in rows]

    folds_path = os.path.join(OUT_DIR, "folds.csv")
    with open(folds_path, "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["id", "fold", "primary_type", "answer"])
        w.writeheader()
        w.writerows(ordered)

    # Fold 0 (~596 rows) -> stratified 500-sample bake-off set (exact 500 rows)
    fold0 = [rec for rec in ordered if rec["fold"] == 0]
    f0_strata = defaultdict(list)
    for rec in fold0:
        f0_strata[rec["primary_type"]].append(rec)

    # Proportional allocation summing to exactly 500
    n_target = 500
    alloc = {}
    fracs = []
    for k, items in f0_strata.items():
        exact = len(items) * n_target / len(fold0)
        base = min(len(items), int(exact))
        alloc[k] = base
        fracs.append((exact - base, k))
    rem = n_target - sum(alloc.values())
    for _, k in sorted(fracs, reverse=True):
        if rem <= 0:
            break
        if alloc[k] < len(f0_strata[k]):
            alloc[k] += 1
            rem -= 1

    val500 = []
    for k in sorted(f0_strata):
        items = list(f0_strata[k])
        rng.shuffle(items)
        val500.extend(items[: alloc[k]])
    val500_ids = {x["id"] for x in val500}
    val500_ordered = [rec for rec in fold0 if rec["id"] in val500_ids]

    val500_path = os.path.join(OUT_DIR, "val_bakeoff_500.csv")
    with open(val500_path, "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["id", "fold", "primary_type", "answer"])
        w.writeheader()
        w.writerows(val500_ordered)

    # Self-checks
    assert len(ordered) == 2976
    assert len(set(r["id"] for r in ordered)) == 2976
    assert len(val500_ordered) == 500
    assert all(r["fold"] == 0 for r in val500_ordered)
    print("folds.csv:", Counter(r["fold"] for r in ordered))
    print("val_bakeoff_500.csv:", len(val500_ordered), "ans:", Counter(r["answer"] for r in val500_ordered))
    print("val_bakeoff_500 types:", dict(Counter(r["primary_type"] for r in val500_ordered).most_common()))


if __name__ == "__main__":
    main()

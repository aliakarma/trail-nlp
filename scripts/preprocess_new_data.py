import csv
import json
import random
import shutil
from pathlib import Path
from trail.data.noise_augment import CharacterNoisePipeline

# Set random seed for reproducibility of splits and noise
random.seed(42)

def backup_original_data():
    original_dir = Path("data/saraiki_trust_bench")
    backup_dir = Path("data/saraiki_trust_bench_original")
    if original_dir.exists() and not backup_dir.exists():
        print(f"Backing up original data from {original_dir} to {backup_dir} ...")
        shutil.copytree(original_dir, backup_dir)
        print("Backup complete.")

def generate_dialect_variant(text):
    # Rule based spelling shift matching the empirical register difference: اے <=> ہے
    if " ہے" in text:
        return text.replace(" ہے", " اے")
    elif " اے" in text:
        return text.replace(" اے", " ہے")
    return text

def preprocess_sentiment(noise_pipeline):
    csv_path = Path("Dataset/sentiment_dataset.csv")
    out_dir = Path("data/saraiki_trust_bench/sentiment")
    out_dir.mkdir(parents=True, exist_ok=True)
    
    records = []
    print("Reading sentiment CSV ...")
    with csv_path.open("r", encoding="utf-8-sig") as fh:
        reader = csv.DictReader(fh)
        for i, row in enumerate(reader):
            text_sr = row["text_saraiki"]
            text_en = row["text_english"]
            label = int(row["label"])
            
            records.append({
                "id": f"sent_{i:05d}",
                "language": "saraiki",
                "text": text_sr,
                "label": label,
                "text_en": text_en,
                "noisy_text": noise_pipeline(text_sr),
                "dialect_text": generate_dialect_variant(text_sr)
            })
            
    # Shuffle and split 70/15/15
    random.shuffle(records)
    n = len(records)
    n_train = int(n * 0.70)
    n_dev = int(n * 0.15)
    
    train_records = records[:n_train]
    dev_records = records[n_train:n_train + n_dev]
    test_records = records[n_train + n_dev:]
    
    for split_name, split_data in [("train", train_records), ("dev", dev_records), ("test", test_records)]:
        out_path = out_dir / f"{split_name}.jsonl"
        with out_path.open("w", encoding="utf-8") as out_fh:
            for rec in split_data:
                # Rename ID to match split
                rec_copy = rec.copy()
                rec_copy["id"] = f"sent_{split_name}_{rec_copy['id'].split('_')[1]}"
                out_fh.write(json.dumps(rec_copy, ensure_ascii=False) + "\n")
        print(f"Saved {len(split_data)} records to {out_path}")

def preprocess_qa(noise_pipeline):
    csv_path = Path("Dataset/qa_dataset.csv")
    out_dir = Path("data/saraiki_trust_bench/qa")
    out_dir.mkdir(parents=True, exist_ok=True)
    
    rows = []
    print("Reading QA CSV ...")
    with csv_path.open("r", encoding="utf-8-sig") as fh:
        reader = csv.DictReader(fh)
        for row in reader:
            rows.append(row)
            
    records = []
    n = len(rows)
    for i, row in enumerate(rows):
        q_en = row["question_english"]
        a_en = row["answer_english"]
        q_sr = row["question_saraiki"]
        a_sr = row["answer_saraiki"]
        
        # 50% answerable, 50% unanswerable by perturbing context
        is_answerable = (i % 2 == 0)
        
        if is_answerable:
            context = a_sr
            context_en = a_en
            answers = {"text": [a_sr], "answer_start": [0]}
        else:
            # Pick a random answer from another row as context
            rand_idx = (i + random.randint(1, n - 1)) % n
            context = rows[rand_idx]["answer_saraiki"]
            context_en = rows[rand_idx]["answer_english"]
            answers = {"text": [], "answer_start": []}
            
        records.append({
            "id": f"qa_{i:05d}",
            "language": "saraiki",
            "question": q_sr,
            "context": context,
            "answers": answers,
            "is_answerable": is_answerable,
            "question_en": q_en,
            "context_en": context_en,
            "noisy_context": noise_pipeline(context),
            "dialect_context": generate_dialect_variant(context)
        })
        
    # Shuffle and split 70/15/15
    random.shuffle(records)
    n_train = int(n * 0.70)
    n_dev = int(n * 0.15)
    
    train_records = records[:n_train]
    dev_records = records[n_train:n_train + n_dev]
    test_records = records[n_train + n_dev:]
    
    for split_name, split_data in [("train", train_records), ("dev", dev_records), ("test", test_records)]:
        out_path = out_dir / f"{split_name}.jsonl"
        with out_path.open("w", encoding="utf-8") as out_fh:
            for rec in split_data:
                rec_copy = rec.copy()
                rec_copy["id"] = f"qa_{split_name}_{rec_copy['id'].split('_')[1]}"
                out_fh.write(json.dumps(rec_copy, ensure_ascii=False) + "\n")
        print(f"Saved {len(split_data)} records to {out_path}")

def preprocess_mt(noise_pipeline):
    csv_path = Path("Dataset/mt_dataset.csv")
    out_dir = Path("data/saraiki_trust_bench/mt")
    out_dir.mkdir(parents=True, exist_ok=True)
    
    records = []
    print("Reading MT CSV ...")
    with csv_path.open("r", encoding="utf-8-sig") as fh:
        reader = csv.DictReader(fh)
        for i, row in enumerate(reader):
            eng_src = row["english_source"]
            saraiki_tgt = row["saraiki_target"]
            
            records.append({
                "id": f"mt_{i:05d}",
                "source_lang": "en",
                "target_lang": "sr",
                "source": eng_src,
                "target": saraiki_tgt,
                "noisy_source": noise_pipeline(eng_src)
            })
            
    # Shuffle and split 70/15/15
    random.shuffle(records)
    n = len(records)
    n_train = int(n * 0.70)
    n_dev = int(n * 0.15)
    
    train_records = records[:n_train]
    dev_records = records[n_train:n_train + n_dev]
    test_records = records[n_train + n_dev:]
    
    for split_name, split_data in [("train", train_records), ("dev", dev_records), ("test", test_records)]:
        out_path = out_dir / f"{split_name}.jsonl"
        with out_path.open("w", encoding="utf-8") as out_fh:
            for rec in split_data:
                rec_copy = rec.copy()
                rec_copy["id"] = f"mt_{split_name}_{rec_copy['id'].split('_')[1]}"
                out_fh.write(json.dumps(rec_copy, ensure_ascii=False) + "\n")
        print(f"Saved {len(split_data)} records to {out_path}")

def main():
    backup_original_data()
    noise_pipeline = CharacterNoisePipeline(p_per_char=0.05, seed=42)
    preprocess_sentiment(noise_pipeline)
    preprocess_qa(noise_pipeline)
    preprocess_mt(noise_pipeline)
    print("Data preprocessing complete!")

if __name__ == "__main__":
    main()

import os
import torch
import pandas as pd
import numpy as np
import json
import sys
import argparse
import importlib.util
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score, precision_recall_fscore_support
from sklearn.model_selection import train_test_split
from transformers import AutoTokenizer, AutoModelForSequenceClassification, Trainer, TrainingArguments

# Hubungkan ke folder src agar bisa meng-import el_codebert
sys.path.append(os.path.abspath(os.path.dirname(__file__)))
from el_codebert import ELCodeBERTForSequenceClassification

# Import modul dataset_loader secara dinamis
spec = importlib.util.spec_from_file_location("dataset_loader", "src/02_dataset_loader.py")
dataset_loader = importlib.util.module_from_spec(spec)
spec.loader.exec_module(dataset_loader)
prepare_dataset = dataset_loader.prepare_dataset

# Konfigurasi keempat model yang akan dievaluasi
MODEL_CONFIGS = [
    {
        "name": "pretrained_standard",
        "display_name": "Pre-trained CodeBERT (Standard)",
        "model_path": "microsoft/codebert-base",
        "is_pretrained": True,
        "is_el": False,
    },
    {
        "name": "pretrained_el",
        "display_name": "Pre-trained EL-CodeBERT",
        "model_path": "microsoft/codebert-base",
        "is_pretrained": True,
        "is_el": True,
    },
    {
        "name": "finetuned_standard",
        "display_name": "Fine-tuned Standard CodeBERT",
        "model_path": "models/codebert-finetuned",
        "is_pretrained": False,
        "is_el": False,
    },
    {
        "name": "finetuned_el",
        "display_name": "Fine-tuned EL-CodeBERT",
        "model_path": "models/el-codebert-finetuned",
        "is_pretrained": False,
        "is_el": True,
    },
]

def load_label_mapping():
    """Mencari dan memuat label_mapping.json dari direktori model yang ada."""
    possible_paths = [
        "models/codebert-finetuned/label_mapping.json",
        "models/new-codebert-finetuned/label_mapping.json",
        "models/el-codebert-finetuned/label_mapping.json"
    ]
    for path in possible_paths:
        if os.path.exists(path):
            with open(path, "r") as f:
                mapping = json.load(f)
            label_to_id = mapping["label_to_id"]
            id_to_label = {int(k): v for k, v in mapping["id_to_label"].items()}
            return label_to_id, id_to_label
    raise FileNotFoundError("Tidak menemukan file label_mapping.json di direktori model mana pun.")

def evaluate():
    # Ambil parameter input dari command line
    parser = argparse.ArgumentParser(description="Evaluasi 4 model CodeBERT pada dataset")
    parser.add_argument("--csv_path", type=str, default="data/final_dataset.csv", help="Path ke CSV dataset")
    parser.add_argument("--output_dir", type=str, default="results/evaluation", help="Folder output evaluasi")
    args, unknown = parser.parse_known_args()

    csv_path = args.csv_path
    output_dir = args.output_dir
    os.makedirs(output_dir, exist_ok=True)

    print("=" * 60)
    print("EVALUASI KOMPARASI 4 MODEL CODEBERT")
    print("=" * 60)
    print(f"Dataset: {csv_path}")
    print(f"Output:  {output_dir}\n")

    # Muat mapping label
    try:
        label_to_id, id_to_label = load_label_mapping()
        label_names = [id_to_label[i] for i in range(len(id_to_label))]
        num_labels = len(label_names)
        print(f"Mapping label berhasil dimuat ({num_labels} kelas): {label_names}\n")
    except Exception as e:
        print(f"ERROR: {e}")
        sys.exit(1)

    # Muat tokenizer
    tokenizer = AutoTokenizer.from_pretrained("microsoft/codebert-base")

    # Persiapkan dataset validasi
    CodeBERTDataset = dataset_loader.CodeBERTDataset
    is_test_set = "tes.csv" in csv_path or "unlabelled" in csv_path or "legacy" in csv_path

    if is_test_set:
        print("Mendeteksi file testing/legacy. Mengevaluasi di SELURUH dataset (tanpa split)...")
        df = pd.read_csv(csv_path)
        df = df.dropna(subset=['label', 'content'])
        df['label_id'] = df['label'].map(label_to_id)
        df = df.dropna(subset=['label_id'])
        df['label_id'] = df['label_id'].astype(int)

        texts = list(df['content'].values)
        eval_labels = list(df['label_id'].values)

        encodings = tokenizer(
            texts,
            truncation=True,
            padding=True,
            max_length=512
        )
        val_dataset = CodeBERTDataset(encodings, eval_labels)
        val_df = df.copy()
    else:
        print("Mengevaluasi menggunakan validation split (20% dari dataset)...")
        _, val_dataset, _, _ = prepare_dataset(csv_path)

        # Split dataframe agar barisnya cocok dengan val_dataset (menggunakan random_state yang sama)
        df = pd.read_csv(csv_path)
        df = df.dropna(subset=['label', 'content'])
        label_counts = df['label'].value_counts()
        if label_counts.min() >= 2:
            _, val_df = train_test_split(df, test_size=0.2, random_state=42, stratify=df['label'])
        else:
            _, val_df = train_test_split(df, test_size=0.2, random_state=42)

    # Jalankan evaluasi untuk masing-masing model
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device yang digunakan: {device}\n")

    comparison_results = []

    for config in MODEL_CONFIGS:
        model_name = config["name"]
        display_name = config["display_name"]
        model_path = config["model_path"]

        # Cek ketersediaan model lokal jika bukan pretrained
        if not config["is_pretrained"]:
            # Cari path alternatif untuk model standar jika models/codebert-finetuned tidak ada
            if model_name == "finetuned_standard" and not os.path.exists(model_path):
                if os.path.exists("models/new-codebert-finetuned"):
                    model_path = "models/new-codebert-finetuned"
                    config["model_path"] = model_path

            if not os.path.exists(model_path):
                print(f"WARNING: Model {display_name} tidak ditemukan di {model_path}. Dilewati.\n")
                continue

        print("-" * 60)
        print(f"Mengevaluasi: {display_name}")
        print(f"Path: {model_path}")
        print("-" * 60)

        # Muat model berdasarkan konfigurasinya
        try:
            if config["is_pretrained"]:
                if config["is_el"]:
                    model = ELCodeBERTForSequenceClassification.from_pretrained(
                        model_path, num_labels=num_labels
                    )
                else:
                    model = AutoModelForSequenceClassification.from_pretrained(
                        model_path, num_labels=num_labels
                    )
            else:
                if config["is_el"]:
                    model = ELCodeBERTForSequenceClassification.from_pretrained(model_path)
                else:
                    model = AutoModelForSequenceClassification.from_pretrained(model_path)
            
            model.to(device)
        except Exception as e:
            print(f"Gagal memuat model {display_name}: {e}\n")
            continue

        # Inisialisasi Trainer untuk melakukan prediksi
        trainer = Trainer(
            model=model,
            args=TrainingArguments(output_dir="./temp", report_to="none"),
        )

        print("  Menjalankan prediksi...")
        predictions = trainer.predict(val_dataset)
        preds_data = predictions.predictions[0] if isinstance(predictions.predictions, tuple) else predictions.predictions
        preds = np.argmax(preds_data, axis=-1)
        labels = predictions.label_ids

        # Hitung metrik performa
        class_indices = list(range(len(label_names)))
        report = classification_report(labels, preds, labels=class_indices, target_names=label_names, output_dict=True, zero_division=0)
        acc = accuracy_score(labels, preds)
        precision, recall, f1, _ = precision_recall_fscore_support(labels, preds, average="weighted", zero_division=0)
        cm = confusion_matrix(labels, preds, labels=class_indices)

        # Simpan classification report
        report_df = pd.DataFrame(report).transpose()
        report_df.to_csv(os.path.join(output_dir, f"classification_report_{model_name}.csv"))

        # Simpan confusion matrix
        cm_df = pd.DataFrame(cm, index=label_names, columns=label_names)
        cm_df.to_csv(os.path.join(output_dir, f"confusion_matrix_{model_name}.csv"))

        # Simpan sampel yang salah terprediksi (error analysis)
        temp_val_df = val_df.copy()
        temp_val_df['predicted_label'] = [id_to_label[p] for p in preds]
        errors = temp_val_df[temp_val_df['label'] != temp_val_df['predicted_label']]
        errors.to_csv(os.path.join(output_dir, f"misclassified_{model_name}.csv"), index=False)

        # Catat metrik ringkasan
        comparison_results.append({
            "model": model_name,
            "display_name": display_name,
            "accuracy": acc,
            "precision_weighted": precision,
            "recall_weighted": recall,
            "f1_weighted": f1,
            "total_errors": len(errors)
        })

        print(f"  Akurasi: {acc:.4f} | F1-Score: {f1:.4f} | Total Error: {len(errors)}\n")

        # Bersihkan memori GPU
        del model
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    # Simpan perbandingan semua model ke satu file CSV
    if comparison_results:
        comparison_df = pd.DataFrame(comparison_results)
        comparison_df.to_csv(os.path.join(output_dir, "summary_comparison.csv"), index=False)
        print("=" * 60)
        print("HASIL PERBANDINGAN EVALUASI")
        print("=" * 60)
        print(f"{'Nama Model':<35} {'Akurasi':>8} {'F1-Score':>8} {'Error':>8}")
        print("-" * 65)
        for r in comparison_results:
            print(f"{r['display_name']:<35} {r['accuracy']:>8.4f} {r['f1_weighted']:>8.4f} {r['total_errors']:>8d}")
        print("-" * 65)
        print(f"Laporan lengkap disimpan di folder: {output_dir}\n")
    else:
        print("Tidak ada model yang berhasil dievaluasi.")

if __name__ == "__main__":
    evaluate()

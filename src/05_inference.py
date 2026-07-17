"""
05_inference.py - Script Inferensi untuk Model Pre-trained EL-CodeBERT

Script ini menjalankan inferensi pada dataset test menggunakan model:
- microsoft/codebert-base + EL (pretrained, tanpa fine-tuning) -> kolom 'pretrained_el_label'

Output disimpan di folder terpisah agar tidak menimpa data sebelumnya:
- predictions.csv: CSV lengkap dengan kolom original + kolom prediksi
- classification_report_pretrained_el.csv: Laporan performa model
- confusion_matrix_pretrained_el.csv: Confusion matrix
- misclassified_pretrained_el.csv: Analisis kesalahan
- summary_comparison.csv: Ringkasan metrik model
"""

import os
import sys
import json
import torch
import argparse
import numpy as np
import pandas as pd
from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    accuracy_score,
    precision_recall_fscore_support
)
from transformers import (
    AutoTokenizer,
    AutoModelForSequenceClassification,
    Trainer,
    TrainingArguments
)

# Hubungkan ke folder src agar bisa meng-import el_codebert
sys.path.append(os.path.abspath(os.path.dirname(__file__)))
from el_codebert import ELCodeBERTForSequenceClassification

# Pengaturan path dan konstanta
CSV_PATH_DEFAULT = "data/tes.csv"
OUTPUT_DIR = "results/inference_pretrained_el"
TOKENIZER_NAME = "microsoft/codebert-base"
MAX_LENGTH = 512

# Konfigurasi model yang dijalankan (hanya Pre-trained EL-CodeBERT)
MODEL_CONFIGS = [
    {
        "name": "pretrained_el",
        "display_name": "Pre-trained EL-CodeBERT",
        "model_path": "microsoft/codebert-base",
        "is_pretrained": True,
        "is_el": True,
        "label_col": "pretrained_el_label",
    },
]


class CodeBERTDataset(torch.utils.data.Dataset):
    """Dataset wrapper khusus untuk kebutuhan inferensi."""
    def __init__(self, encodings, labels):
        self.encodings = encodings
        self.labels = labels

    def __getitem__(self, idx):
        item = {key: torch.tensor(val[idx]) for key, val in self.encodings.items()}
        item['labels'] = torch.tensor(self.labels[idx])
        return item

    def __len__(self):
        return len(self.labels)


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


def load_model(config, num_labels, device):
    """Memuat model sesuai jenisnya (pretrained/standard/EL)."""
    model_path = config["model_path"]

    if config["is_pretrained"]:
        print(f"  Loading pre-trained model: {model_path}")
        if config["is_el"]:
            model = ELCodeBERTForSequenceClassification.from_pretrained(
                model_path, num_labels=num_labels
            )
        else:
            model = AutoModelForSequenceClassification.from_pretrained(
                model_path, num_labels=num_labels
            )
    else:
        print(f"  Loading fine-tuned model dari: {model_path}")
        if config["is_el"]:
            model = ELCodeBERTForSequenceClassification.from_pretrained(model_path)
        else:
            model = AutoModelForSequenceClassification.from_pretrained(model_path)

    model.to(device)
    return model


def run_inference(model, dataset):
    """Proses inferensi menggunakan HuggingFace Trainer."""
    trainer = Trainer(
        model=model,
        args=TrainingArguments(
            output_dir="./temp",
            report_to="none",
            per_device_eval_batch_size=8,
        ),
    )

    predictions = trainer.predict(dataset)
    # Sesuaikan jika output bertipe tuple (model EL)
    preds_data = (
        predictions.predictions[0]
        if isinstance(predictions.predictions, tuple)
        else predictions.predictions
    )
    preds = np.argmax(preds_data, axis=-1)
    return preds, predictions.label_ids


def generate_reports(true_labels, pred_labels, label_names, model_name, output_dir):
    """Membuat classification report, confusion matrix, dan metrik lainnya."""
    class_indices = list(range(len(label_names)))

    # Buat classification report
    report_dict = classification_report(
        true_labels, pred_labels,
        labels=class_indices, target_names=label_names,
        output_dict=True, zero_division=0
    )
    report_df = pd.DataFrame(report_dict).transpose()
    report_path = os.path.join(output_dir, f"classification_report_{model_name}.csv")
    report_df.to_csv(report_path)

    # Buat confusion matrix
    cm = confusion_matrix(true_labels, pred_labels, labels=class_indices)
    cm_df = pd.DataFrame(cm, index=label_names, columns=label_names)
    cm_path = os.path.join(output_dir, f"confusion_matrix_{model_name}.csv")
    cm_df.to_csv(cm_path)

    # Hitung metrik performa
    acc = accuracy_score(true_labels, pred_labels)
    precision, recall, f1, _ = precision_recall_fscore_support(
        true_labels, pred_labels, average="weighted", zero_division=0
    )

    # Tampilkan classification report di terminal
    report_str = classification_report(
        true_labels, pred_labels,
        labels=class_indices, target_names=label_names,
        zero_division=0
    )
    print(report_str)

    return {
        "model": model_name,
        "accuracy": acc,
        "precision_weighted": precision,
        "recall_weighted": recall,
        "f1_weighted": f1,
        "total_samples": len(true_labels),
        "total_errors": int(np.sum(true_labels != pred_labels)),
    }


def main():
    # Ambil parameter input
    parser = argparse.ArgumentParser(
        description="Inferensi model Pre-trained EL-CodeBERT pada dataset test"
    )
    parser.add_argument(
        "--csv_path", type=str, default=CSV_PATH_DEFAULT,
        help="Path ke CSV dataset test (default: data/tes.csv)"
    )
    parser.add_argument(
        "--output_dir", type=str, default=OUTPUT_DIR,
        help="Direktori output hasil inferensi (default: results/inference_pretrained_el)"
    )
    args = parser.parse_args()

    csv_path = args.csv_path
    output_dir = args.output_dir
    os.makedirs(output_dir, exist_ok=True)

    # Muat data pengujian
    print("=" * 60)
    print("INFERENSI MODEL PRE-TRAINED EL-CODEBERT")
    print("=" * 60)
    print(f"Dataset: {csv_path}")
    print(f"Output:  {output_dir}\n")

    if not os.path.exists(csv_path):
        print(f"ERROR: File dataset {csv_path} tidak ditemukan.")
        sys.exit(1)

    df = pd.read_csv(csv_path)
    df = df.dropna(subset=["label", "content"])
    print(f"Total sampel (setelah drop NaN): {len(df)}")

    # Muat mapping label
    try:
        label_to_id, id_to_label = load_label_mapping()
        label_names = [id_to_label[i] for i in range(len(id_to_label))]
        num_labels = len(label_names)
        print(f"Jumlah label: {num_labels} -> {label_names}\n")
    except Exception as e:
        print(f"ERROR: {e}")
        sys.exit(1)

    # Konversi label asli ke ID
    df["label_id"] = df["label"].map(label_to_id)
    unmapped = df["label_id"].isna().sum()
    if unmapped > 0:
        print(f"WARNING: {unmapped} sampel memiliki label yang tidak ada di label_mapping.")
        print(f"  Label tidak dikenali: {df[df['label_id'].isna()]['label'].unique().tolist()}")
        df = df.dropna(subset=["label_id"])
    df["label_id"] = df["label_id"].astype(int)

    # Lakukan tokenisasi sekali
    print("Tokenizing dataset...")
    tokenizer = AutoTokenizer.from_pretrained(TOKENIZER_NAME)
    texts = list(df["content"].values)
    labels = list(df["label_id"].values)
    encodings = tokenizer(
        texts, truncation=True, padding=True, max_length=MAX_LENGTH
    )
    dataset = CodeBERTDataset(encodings, labels)
    print(f"Tokenisasi selesai. {len(dataset)} sampel siap.\n")

    # Jalankan inferensi
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}\n")

    comparison_results = []

    for config in MODEL_CONFIGS:
        # Muat model
        try:
            model = load_model(config, num_labels, device)
        except Exception as e:
            print(f"Gagal memuat model {config['display_name']}: {e}\n")
            continue

        # Jalankan prediksi
        print("  Running inference...")
        preds, true_label_ids = run_inference(model, dataset)

        # Simpan hasil prediksi ke DataFrame
        pred_labels = [id_to_label[p] for p in preds]
        df[config["label_col"]] = pred_labels

        # Buat laporan performa
        print(f"\n  Classification Report ({config['display_name']}):")
        print("  " + "-" * 56)
        metrics = generate_reports(
            true_label_ids, preds, label_names, config["name"], output_dir
        )
        comparison_results.append(metrics)

        # Simpan sampel yang gagal diprediksi dengan benar
        misclassified = df[df["label"] != df[config["label_col"]]].copy()
        misclassified_path = os.path.join(
            output_dir, f"misclassified_{config['name']}.csv"
        )
        misclassified.to_csv(misclassified_path, index=False)

        print(f"  Accuracy: {metrics['accuracy']:.4f}")
        print(f"  F1 (weighted): {metrics['f1_weighted']:.4f}")
        print(f"  Total Errors: {metrics['total_errors']}")
        print()

        # Hapus model dari VRAM GPU
        del model
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    # Simpan file output
    if comparison_results:
        # Simpan hasil prediksi lengkap ke CSV
        predictions_path = os.path.join(output_dir, "predictions.csv")
        df_output = df.drop(columns=["label_id"], errors="ignore")
        df_output.to_csv(predictions_path, index=False)
        print(f"Predictions saved: {predictions_path}")

        # Simpan tabel perbandingan performa
        comparison_df = pd.DataFrame(comparison_results)
        comparison_path = os.path.join(output_dir, "summary_comparison.csv")
        comparison_df.to_csv(comparison_path, index=False)
        print(f"Comparison saved: {comparison_path}")

        # Cetak hasil ke terminal
        print("\n" + "=" * 60)
        print("HASIL INFERENSI MODEL PRE-TRAINED EL-CODEBERT")
        print("=" * 60)
        print(f"{'Model':<40} {'Acc':>8} {'F1':>8} {'Prec':>8} {'Rec':>8} {'Errors':>8}")
        print("-" * 80)
        for r in comparison_results:
            print(
                f"{r['model']:<40} "
                f"{r['accuracy']:>8.4f} "
                f"{r['f1_weighted']:>8.4f} "
                f"{r['precision_weighted']:>8.4f} "
                f"{r['recall_weighted']:>8.4f} "
                f"{r['total_errors']:>8d}"
            )
        print("-" * 80)
        print(f"Total sampel: {comparison_results[0]['total_samples']}")
        print(f"\nSemua hasil disimpan di folder terpisah: {output_dir}/")
        print("Selesai!")
    else:
        print("Tidak ada hasil prediksi yang berhasil disimpan.")


if __name__ == "__main__":
    main()

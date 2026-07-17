import os
import torch
import numpy as np
import json
from sklearn.metrics import accuracy_score, precision_recall_fscore_support
import sys
from transformers import (
    AutoModelForSequenceClassification,
    TrainingArguments, 
    Trainer,
    DataCollatorWithPadding
)
import importlib.util

# Import modul dataset_loader secara dinamis
spec = importlib.util.spec_from_file_location("dataset_loader", "src/02_dataset_loader.py")
dataset_loader = importlib.util.module_from_spec(spec)
spec.loader.exec_module(dataset_loader)
prepare_dataset = dataset_loader.prepare_dataset

def compute_metrics(pred):
    labels = pred.label_ids
    preds_data = pred.predictions[0] if isinstance(pred.predictions, tuple) else pred.predictions
    preds = preds_data.argmax(-1)
    precision, recall, f1, _ = precision_recall_fscore_support(labels, preds, average='weighted')
    acc = accuracy_score(labels, preds)
    return {
        'accuracy': acc,
        'f1': f1,
        'precision': precision,
        'recall': recall
    }

def train():
    # Konfigurasi folder dan path file
    csv_path = "data/final_dataset.csv"
    output_dir = "models/new-codebert-finetuned"
    os.makedirs(output_dir, exist_ok=True)

    # Persiapkan data
    print("Mempersiapkan dataset...")
    train_dataset, val_dataset, label_to_id, id_to_label = prepare_dataset(csv_path)
    num_labels = len(label_to_id)
    
    # Simpan mapping label untuk kebutuhan evaluasi
    with open(os.path.join(output_dir, "label_mapping.json"), "w") as f:
        json.dump({"label_to_id": label_to_id, "id_to_label": id_to_label}, f)

    # Muat model pre-trained
    print(f"Loading EL-CodeBERT for {num_labels} classes...")
    model = AutoModelForSequenceClassification.from_pretrained(
        "microsoft/codebert-base", 
        num_labels=num_labels
    )
    
    # Tentukan device yang digunakan
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device)
    print(f"Device yang digunakan: {device}")

    # Pengaturan hyperparameter training
    training_args = TrainingArguments(
        output_dir=output_dir,
        num_train_epochs=5,
        eval_accumulation_steps=1,
        learning_rate=5e-5,
        per_device_train_batch_size=8,
        per_device_eval_batch_size=8,
        warmup_steps=50,
        weight_decay=0.01,
        logging_dir="./logs",
        logging_steps=50,
        eval_strategy="epoch",
        save_strategy="epoch",
        load_best_model_at_end=True,
        metric_for_best_model="f1",
        report_to="none" # Nonaktifkan logging eksternal
    )

    # Inisialisasi HuggingFace Trainer
    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=train_dataset,
        eval_dataset=val_dataset,
        compute_metrics=compute_metrics,
    )

    # Mulai proses training
    print("Memulai proses fine-tuning...")
    trainer.train()

    # Simpan model hasil fine-tuning
    print(f"Menyimpan model ke {output_dir}...")
    trainer.save_model(output_dir)
    print("Selesai!")

if __name__ == "__main__":
    train()

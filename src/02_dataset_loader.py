import torch
import pandas as pd
from sklearn.model_selection import train_test_split
from transformers import AutoTokenizer

class CodeBERTDataset(torch.utils.data.Dataset):
    def __init__(self, encodings, labels):
        self.encodings = encodings
        self.labels = labels

    def __getitem__(self, idx):
        item = {key: torch.tensor(val[idx]) for key, val in self.encodings.items()}
        item['labels'] = torch.tensor(self.labels[idx])
        return item

    def __len__(self):
        return len(self.labels)

def prepare_dataset(csv_path, tokenizer_name="microsoft/codebert-base", max_length=512):
    """
    Membaca CSV, melakukan label encoding, splitting, dan tokenization.
    """
    # Muat data
    df = pd.read_csv(csv_path)
    
    # Konversi label teks ke ID numerik
    labels_unique = sorted(df['label'].unique().tolist())
    label_to_id = {label: i for i, label in enumerate(labels_unique)}
    id_to_label = {i: label for label, i in label_to_id.items()}
    
    df['label_id'] = df['label'].map(label_to_id)
    
    # Pisahkan data menjadi 80% train dan 20% validation (gunakan stratifikasi jika memungkinkan)
    label_counts = df['label_id'].value_counts()
    if label_counts.min() >= 2:
        train_texts, val_texts, train_labels, val_labels = train_test_split(
            df['content'].values, 
            df['label_id'].values, 
            test_size=0.2, 
            random_state=42,
            stratify=df['label_id'].values
        )
    else:
        print("WARNING: Ada kelas dengan kurang dari 2 sampel. Stratifikasi dinonaktifkan.")
        train_texts, val_texts, train_labels, val_labels = train_test_split(
            df['content'].values, 
            df['label_id'].values, 
            test_size=0.2, 
            random_state=42
        )
    
    # Tokenisasi teks menggunakan tokenizer pre-trained
    tokenizer = AutoTokenizer.from_pretrained(tokenizer_name)
    
    train_encodings = tokenizer(
        list(train_texts), 
        truncation=True, 
        padding=True, 
        max_length=max_length
    )
    val_encodings = tokenizer(
        list(val_texts), 
        truncation=True, 
        padding=True, 
        max_length=max_length
    )
    
    # Buat objek PyTorch Dataset
    train_dataset = CodeBERTDataset(train_encodings, train_labels)
    val_dataset = CodeBERTDataset(val_encodings, val_labels)
    
    return train_dataset, val_dataset, label_to_id, id_to_label

if __name__ == "__main__":
    # Uji coba memuat dataset
    train_ds, val_ds, l2i, i2l = prepare_dataset("data/final_dataset.csv")
    print(f"Dataset prepared!")
    print(f"Train samples: {len(train_ds)}")
    print(f"Val samples: {len(val_ds)}")
    print(f"Labels: {l2i}")

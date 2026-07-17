import os
import pandas as pd
from openai import OpenAI
from dotenv import load_dotenv
import time

# Muat variabel lingkungan
load_dotenv()

# Konfigurasi client OpenRouter
client = OpenAI(
    base_url="https://openrouter.ai/api/v1",
    api_key=os.getenv("OPENROUTER_API_KEY"),
)

# Ambil contoh referensi dari dataset untuk few-shot prompting
def load_reference_examples(reference_path, n_examples=1):
    if not os.path.exists(reference_path):
        return ""
    
    try:
        df = pd.read_csv(reference_path)
        if df.empty or 'label' not in df.columns or 'content' not in df.columns:
            return ""
            
        examples_str = "\n### REFERENCE EXAMPLES:\n"
        
        # Ambil label unik
        available_labels = df['label'].dropna().unique()
        
        for label in available_labels:
            # Ambil n contoh untuk masing-masing label
            subset = df[df['label'] == label].head(n_examples)
            for _, row in subset.iterrows():
                # Potong kode agar tidak memakan terlalu banyak token
                content_preview = str(row['content'])[:800].replace('\n', ' ')
                examples_str += f"- Label: **{label}** | Code Preview: {content_preview}...\n"
        
        return examples_str + "\n"
    except Exception as e:
        print(f"Warning: Could not load reference examples: {e}")
        return ""

# Definisi detail tiap komponen arsitektur
DETAILED_DEFINITIONS = """
1. Entity: Objek dengan identifier unik yang bertahan selama siklus hidupnya. Memiliki peraturan bisnis unik, bersifat mutable (atribut dapat diubah sesuai aturan bisnis).
2. VO (Value Object): Pendeskripsi konsep bisnis tanpa identitas unik. Didefinisikan oleh atributnya, bersifat immutable (hanya bisa diganti dengan VO baru).
3. Repository: Penghubung Storage dan Domain. Mendefinisikan apa yang dilakukan sistem dengan data (what to do) menggunakan bahasa bisnis, memisahkan logika bisnis dari detail teknis.
4. DS (Domain Service): Operator stateless tanpa identitas. Menangani logika bisnis yang membutuhkan kooperasi antar beberapa Entity atau Aggregate.
5. AS (Application Service): Koordinator use case tanpa logika bisnis. Mengarahkan alur dari lapisan luar ke Domain, digunakan untuk operasi yang membutuhkan komponen Domain atau akses data.
6. Command: Instruksi pengguna untuk menjalankan use case yang mengubah status sistem (write operation). Hanya mengembalikan sukses/gagal.
7. Query: Pengambilan data bersifat read-only. Tidak mengubah data, dapat mengakses Storage langsung, dan biasanya mengembalikan struktur sederhana seperti DTO.
8. Controller: Mengubah permintaan client (misal HTTP) menjadi DTO untuk AS. Menentukan format output (JSON/HTML) dan status code.
9. Storage: Implementasi teknis pengambilan data (how it is done). Mengolah data database menjadi Entity, menyembunyikan detail teknikal dari Repository.
10. External: Gateway untuk API pihak ketiga. Mengubah data dari pihak ketiga menjadi format yang sesuai dengan bisnis/aplikasi.
"""

def get_label(code_snippet, reference_examples, model="deepseek/deepseek-v4-pro"):
    prompt = f"""
Analyze the following Java/C# code snippet and classify it into exactly ONE of these 10 Clean Architecture components based on these definitions:

{DETAILED_DEFINITIONS}

{reference_examples}

CODE TO CLASSIFY:
{code_snippet[:3000]}

Return ONLY the name of the component (e.g., 'Entity', 'VO', 'Repository', 'DS', 'AS', 'Command', 'Query', 'Controller', 'Storage', or 'External'). No other text.
"""
    # Logika retry jika koneksi error
    max_retries = 3
    for attempt in range(max_retries):
        try:
            completion = client.chat.completions.create(
                model=model,
                messages=[{"role": "user", "content": prompt}]
            )
            res = completion.choices[0].message.content.strip()
            # Bersihkan output jika model menambahkan tanda kutip atau titik
            for label in ["Entity", "VO", "Repository", "DS", "AS", "Command", "Query", "Controller", "Storage", "External"]:
                if label.lower() in res.lower():
                    return label
            return res
        except Exception as e:
            if attempt < max_retries - 1:
                print(f"  [Attempt {attempt+1}] Connection error, retrying in 2s... ({e})")
                time.sleep(2)
            else:
                print(f"  Error labeling snippet after {max_retries} attempts: {e}")
                return None

def main():
    input_path = "data/unlabelled.csv"
    reference_path = "data/final_dataset.csv" # Dataset referensi
    
    if not os.path.exists(input_path):
        print(f"Error: {input_path} not found.")
        return
    
    df_all = pd.read_csv(input_path)
    
    # Pastikan kolom label bertipe string
    if 'label' not in df_all.columns:
        df_all['label'] = ''
    else:
        df_all['label'] = df_all['label'].fillna('').astype(str)
    
    # Batasan sampel (set None untuk menjalankan semua)
    SAMPLE_LIMIT = None 
    labeled_count = 0
    
    print("Loading reference examples...")
    reference_examples = load_reference_examples(reference_path)
    
    print(f"Processing samples with DeepSeek V4 Pro (Limit: {SAMPLE_LIMIT})...")

    try:
        for i, row in df_all.iterrows():
            if SAMPLE_LIMIT is not None and labeled_count >= SAMPLE_LIMIT:
                print(f"\nReached test limit of {SAMPLE_LIMIT}. Stopping.")
                break

            # Lewati data yang sudah diberi label
            if pd.notna(row.get('label')) and str(row.get('label')).strip() != '':
                continue
            
            # Lewati jika konten kosong atau tidak valid
            content = row.get('content')
            if pd.isna(content) or str(content).strip() == '':
                print(f"[{i+1}/{len(df_all)}] Skipping {row['file_name']}: No content found.")
                continue
                
            label = get_label(str(content), reference_examples)
            
            if label:
                df_all.at[i, 'label'] = label
                labeled_count += 1
                print(f"[{i+1}/{len(df_all)}] Labeled: {row['file_name']} -> {label}")
                # Simpan progress pelabelan ke CSV
                df_all.to_csv(input_path, index=False)
                print(f"   -> Progress saved to {input_path}")
            else:
                print(f"[{i+1}/{len(df_all)}] Error labeling: {row['file_name']}")
                
    except KeyboardInterrupt:
        print("\nProcess interrupted by user. Progress saved.")
    except Exception as e:
        print(f"\nAn error occurred: {e}")
        df_all.to_csv(input_path, index=False) 

if __name__ == "__main__":
    main()

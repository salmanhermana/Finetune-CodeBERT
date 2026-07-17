import os
import pandas as pd
import re
from pathlib import Path

def clean_code(content):
    """
    Membersihkan noise dari kode seperti baris import, nama package, dan lisensi.
    """
    # Bersihkan komentar multi-baris di awal file
    content = re.sub(r'^\s*/\*.*?\*/', '', content, flags=re.DOTALL)
    
    lines = content.split('\n')
    cleaned_lines = []
    
    # Penanda untuk mulai mengambil isi kode
    start_collecting = False
    
    # Regex untuk mendeteksi deklarasi class/interface/enum/struct/record
    class_pattern = re.compile(r'\b(class|interface|enum|struct|record)\b')

    for line in lines:
        # Lewati baris import, package, atau using
        if line.strip().startswith(('package ', 'import ', 'using ')):
            continue
        
        # Mulai ambil kode jika sudah menemukan deklarasi kelas
        if not start_collecting:
            if class_pattern.search(line):
                start_collecting = True
        
        if start_collecting:
            cleaned_lines.append(line)
            
    return '\n'.join(cleaned_lines).strip()

def extract_code_files(raw_dir, output_file, repo_limit=5, project_filter=None):
    """
    Membaca file .java dan .cs dari repository, membersihkannya, lalu menyimpan hasilnya ke CSV.
    """
    data = []
    raw_path = Path(raw_dir)
    extensions = ['*.java', '*.cs']
    
    # Ambil semua sub-direktori repository
    all_repos = [d for d in raw_path.iterdir() if d.is_dir()]
    
    if project_filter:
        selected_repos = [d for d in all_repos if d.name == project_filter]
    else:
        selected_repos = all_repos[:repo_limit]
    
    print(f"Memulai Smart Extraction dari {len(selected_repos)} repository...")

    file_count = 0
    for repo_path in selected_repos:
        print(f"Processing Repo: {repo_path.name}")
        repo_file_count = 0
        
        for ext in extensions:
            for file_path in repo_path.rglob(ext):
                # Lewati folder atau file unit test
                path_str = str(file_path).lower()
                if 'test' in path_str or 'androidTest' in path_str:
                    continue
                    
                try:
                    with open(file_path, 'r', encoding='utf-8', errors='ignore') as f:
                        raw_content = f.read()
                    
                    # Lakukan pembersihan kode
                    cleaned_content = clean_code(raw_content)
                    
                    if not cleaned_content:
                        continue
                    
                    relative_path = file_path.relative_to(repo_path)
                    
                    data.append({
                        'project': repo_path.name,
                        'file_path': str(relative_path),
                        'file_name': file_path.name,
                        'content': cleaned_content,
                        'label': '' # Kolom kosong untuk label
                    })
                    file_count += 1
                    repo_file_count += 1
                    
                except Exception as e:
                    print(f"Gagal memproses {file_path}: {e}")
        
        print(f"   -> Extracted {repo_file_count} files.")

    df = pd.DataFrame(data)
    os.makedirs(os.path.dirname(output_file), exist_ok=True)
    df.to_csv(output_file, index=False)
    print(f"\nSelesai! Total {len(df)} file dari {len(selected_repos)} repo tersimpan di {output_file}")

if __name__ == "__main__":
    # Ekstrak kode dari 10 repository pertama
    extract_code_files("data/raw", "data/unlabelled.csv", repo_limit=10)

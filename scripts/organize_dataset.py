import os
import json
import shutil
from pathlib import Path
import sys

# Tenta importar tqdm, se não tiver, cria uma versão dummy para não dar erro
try:
    from tqdm import tqdm
except ImportError:
    def tqdm(iterator): return iterator
    print("Aviso: biblioteca 'tqdm' não instalada. Barra de progresso desativada.")

def organize_dataset(raw_root, output_root):
    raw_path = Path(raw_root)
    output_path = Path(output_root)
    
    # Criar pastas de destino
    hr_dir = output_path / 'HR'
    lr_dir = output_path / 'LR'
    hr_dir.mkdir(parents=True, exist_ok=True)
    lr_dir.mkdir(parents=True, exist_ok=True)
    
    labels = []
    
    # Encontrar todos os arquivos annotations.json
    print("Buscando arquivos annotations.json...")
    tracks = list(raw_path.rglob('annotations.json'))
    
    print(f"Encontrados {len(tracks)} tracks. Iniciando organização...")
    
    for json_file in tqdm(tracks):
        track_dir = json_file.parent
        
        try:
            parts = track_dir.parts
            # Ajuste para pegar Scenario / Type / Track independente da profundidade
            # Procura por "Scenario" no caminho para se localizar
            try:
                # Encontra onde começa o Scenario-X
                scen_idx = next(i for i, part in enumerate(parts) if "Scenario" in part)
                scenario = parts[scen_idx]      # Scenario-A
                plate_type = parts[scen_idx+1]  # Brazilian
                track_name = parts[scen_idx+2]  # track_00001
            except StopIteration:
                # Fallback simples se a estrutura for diferente
                scenario = parts[-3]
                plate_type = parts[-2]
                track_name = parts[-1]
                
        except Exception as e:
            print(f"Pular caminho estranho: {track_dir} ({e})")
            continue
        
        # Ler a anotação
        try:
            with open(json_file, 'r') as f:
                data = json.load(f)
                
            # --- CHAVE CORRETA ---
            plate_text = data.get('plate_text')
            
            if not plate_text:
                continue
                
        except Exception as e:
            print(f"ERRO ao ler {json_file}: {e}")
            continue
            
        # Processar as 5 imagens (001 a 005)
        for i in range(1, 6):
            suffix = f"{i:03d}.png"
            hr_name = f"hr-{suffix}"
            lr_name = f"lr-{suffix}"
            
            src_hr = track_dir / hr_name
            src_lr = track_dir / lr_name
            
            if src_hr.exists() and src_lr.exists():
                # Nome único
                unique_name = f"{scenario}_{plate_type}_{track_name}_{i:03d}.png"
                
                # Copiar arquivos
                shutil.copy2(src_hr, hr_dir / unique_name)
                shutil.copy2(src_lr, lr_dir / unique_name)
                
                labels.append(f"{unique_name}\t{plate_text}")

    # Salvar labels
    label_file = output_path / 'train_labels.txt'
    with open(label_file, 'w') as f:
        f.write('\n'.join(labels))
        
    print(f"\n--- Concluído ---")
    print(f"Total de pares processados: {len(labels)}")
    print(f"Labels salvos em: {label_file}")

if __name__ == "__main__":
    raw_data = 'data/raw/train' 
    processed_data = 'data/processed'
    organize_dataset(raw_data, processed_data)

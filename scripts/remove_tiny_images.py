import os
import cv2
import glob
from tqdm import tqdm

def remove_tiny_images(data_root, min_size=64):
    hr_dir = os.path.join(data_root, 'HR')
    lr_dir = os.path.join(data_root, 'LR')
    
    images = sorted(glob.glob(os.path.join(hr_dir, '*.png')))
    print(f"Analisando {len(images)} imagens. Critério: min(h, w) >= {min_size} px...")
    
    removed_count = 0
    
    for hr_path in tqdm(images):
        # Ler imagem HR
        img = cv2.imread(hr_path)
        if img is None: continue
        
        h, w = img.shape[:2]
        
        # Se for muito pequena (mesmo depois da correção anterior), deleta
        if h < min_size or w < min_size:
            basename = os.path.basename(hr_path)
            lr_path = os.path.join(lr_dir, basename)
            
            # Remover HR e LR
            try:
                os.remove(hr_path)
                if os.path.exists(lr_path):
                    os.remove(lr_path)
                removed_count += 1
            except OSError as e:
                print(f"Erro ao deletar {basename}: {e}")

    print(f"\nConcluído! {removed_count} imagens minúsculas foram removidas.")
    print(f"Restam {len(images) - removed_count} imagens para treino.")

if __name__ == "__main__":
    # Usa caminho absoluto
    remove_tiny_images('/workspace/data/processed', min_size=64)

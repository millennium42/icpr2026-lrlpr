import os
import lmdb
import cv2
import numpy as np
import random
from tqdm import tqdm

def write_lmdb(save_path, data_list, image_folder):
    """
    Cria um banco LMDB a partir de uma lista de (imagem_nome, texto).
    """
    # Aproximar o tamanho do mapa (1GB por 10k imagens é uma margem segura para imagens pequenas)
    map_size = len(data_list) * 50 * 1024 * 1024  
    
    env = lmdb.open(save_path, map_size=map_size)
    
    # Cache para escrita em lote
    cache = {}
    cnt = 1
    
    print(f"Escrevendo LMDB em: {save_path}...")
    
    with env.begin(write=True) as txn:
        for filename, label in tqdm(data_list):
            img_path = os.path.join(image_folder, filename)
            
            # Ler imagem em bytes puros (mais rápido e universal)
            with open(img_path, 'rb') as f:
                image_bin = f.read()
            
            # Checar se a imagem é válida (opcional, mas bom para garantir)
            # nparr = np.frombuffer(image_bin, np.uint8)
            # img = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
            # if img is None: 
            #     print(f"Erro ao ler: {filename}")
            #     continue

            # Chaves padrão do formato LSDL (Scene Text Recognition)
            imageKey = 'image-%09d' % cnt
            labelKey = 'label-%09d' % cnt
            
            cache[imageKey.encode()] = image_bin
            cache[labelKey.encode()] = label.encode()
            
            if cnt % 1000 == 0:
                # Escrever lote no disco
                for k, v in cache.items():
                    txn.put(k, v)
                cache = {}
                
            cnt += 1
            
        # Escrever o restante
        for k, v in cache.items():
            txn.put(k, v)
            
        # Escrever metadado de quantidade total
        txn.put('num-samples'.encode(), str(cnt-1).encode())
        
    print(f"Finalizado! Total de amostras: {cnt-1}")
    env.close()

def create_dataset_lmdb(data_root):
    # Caminhos
    labels_file = os.path.join(data_root, 'train_labels.txt')
    images_dir = os.path.join(data_root, 'HR') # Vamos criar o LMDB das imagens HR primeiro (para o PARSeq)
    output_lmdb_train = os.path.join(data_root, 'lmdb', 'train')
    output_lmdb_val = os.path.join(data_root, 'lmdb', 'val')
    
    # Criar pastas
    os.makedirs(output_lmdb_train, exist_ok=True)
    os.makedirs(output_lmdb_val, exist_ok=True)
    
    # 1. Ler todos os labels
    print("Lendo lista de labels...")
    with open(labels_file, 'r') as f:
        lines = [line.strip().split('\t') for line in f.readlines()]
    
    # lines é uma lista de ['nome_arquivo.png', 'PLACA123']
    
    # 2. Embaralhar e Dividir (Shuffle & Split)
    random.seed(42) # Seed fixa para reprodutibilidade
    random.shuffle(lines)
    
    split_idx = int(len(lines) * 0.95) # 95% Treino, 5% Validação
    train_data = lines[:split_idx]
    val_data = lines[split_idx:]
    
    print(f"Total: {len(lines)}")
    print(f"Treino: {len(train_data)}")
    print(f"Validação: {len(val_data)}")
    
    # 3. Gerar LMDBs
    # Gerar Treino
    write_lmdb(output_lmdb_train, train_data, images_dir)
    
    # Gerar Validação
    write_lmdb(output_lmdb_val, val_data, images_dir)

if __name__ == "__main__":
    create_dataset_lmdb('data/processed')

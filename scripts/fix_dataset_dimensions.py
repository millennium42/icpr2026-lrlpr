import os
import cv2
import glob
from tqdm import tqdm

def fix_dimensions(data_root, scale=4):
    hr_dir = os.path.join(data_root, 'HR')
    lr_dir = os.path.join(data_root, 'LR')
    images = sorted(glob.glob(os.path.join(hr_dir, '*.png')))
    print(f"Corrigindo dimensoes de {len(images)} imagens...")

    for hr_path in tqdm(images):
        basename = os.path.basename(hr_path)
        lr_path = os.path.join(lr_dir, basename)
        if not os.path.exists(lr_path): continue
            
        img_hr = cv2.imread(hr_path)
        img_lr = cv2.imread(lr_path)
        if img_hr is None or img_lr is None: continue
            
        h_hr, w_hr = img_hr.shape[:2]
        h_lr, w_lr = img_lr.shape[:2]
        
        # Ajustar HR para multiplo de 4
        new_h_hr = h_hr - (h_hr % scale)
        new_w_hr = w_hr - (w_hr % scale)
        
        if new_h_hr != h_hr or new_w_hr != w_hr:
            img_hr = img_hr[:new_h_hr, :new_w_hr]
            cv2.imwrite(hr_path, img_hr)
            
        # Ajustar LR para exatos HR/4
        target_h = new_h_hr // scale
        target_w = new_w_hr // scale
        
        if h_lr != target_h or w_lr != target_w:
            img_lr = cv2.resize(img_lr, (target_w, target_h), interpolation=cv2.INTER_CUBIC)
            cv2.imwrite(lr_path, img_lr)

if __name__ == "__main__":
    fix_dimensions('/workspace/data/processed')

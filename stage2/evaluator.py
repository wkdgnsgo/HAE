import argparse
import os
import tempfile
import numpy as np
from PIL import Image
from tqdm import tqdm
from cleanfid import fid
import torch_fidelity

def extract_npz_to_dir(npz_path, save_dir):
    """
    Extract the .npz array into PNG images in a temporary folder.
    This avoids running out of memory and a torch-fidelity dataset detection issue.
    """
    print(f"\n[{os.path.basename(npz_path)}] extracting images to a temporary folder...")
    data = np.load(npz_path)['arr_0']
    
    for i, img_array in enumerate(tqdm(data, desc="Extracting")):
        img = Image.fromarray(img_array)
        img.save(os.path.join(save_dir, f"{i}.png"))

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--ref_batch", default="/path/to/data_root/dinov3_autoencoder/VIRTUAL_imagenet256_labeled.npz")
    parser.add_argument("--sample_batch", default="/path/to/data_root/dinov3_autoencoder/fid_eval/550STEP.npz")
    parser.add_argument("--gpu", default="4,5,6,7")
    args = parser.parse_args()

    os.environ["CUDA_VISIBLE_DEVICES"] = args.gpu

    with tempfile.TemporaryDirectory() as ref_dir, tempfile.TemporaryDirectory() as sample_dir:
        
        extract_npz_to_dir(args.ref_batch, ref_dir)
        extract_npz_to_dir(args.sample_batch, sample_dir)

        print("\n[1/2] Computing FID with clean-fid...")
        clean_fid_score = fid.compute_fid(ref_dir, sample_dir)

        print("\n[2/2] Computing IS, precision and recall with torch-fidelity...")
        
        metrics_dict = torch_fidelity.calculate_metrics(
            input1=sample_dir,
            input2=ref_dir,
            cuda=True,
            isc=True,
            fid=False,
            prc=True,
            verbose=True
        )

        print("\n" + "="*45)
        print("              FINAL EVALUATION RESULTS")
        print("="*45)
        print(f"clean-FID:            {clean_fid_score:.4f}")
        print(f"Inception Score (IS): {metrics_dict['inception_score_mean']:.4f} ± {metrics_dict['inception_score_std']:.4f}")
        print(f"Precision:            {metrics_dict['precision']:.4f}")
        print(f"Recall:               {metrics_dict['recall']:.4f}")
        print("="*45)

if __name__ == "__main__":
    main()
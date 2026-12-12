import os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from paths import *  # edit paths.py or set environment variables to point to your data
import os
import json
from glob import glob

import numpy as np
import torch
import nibabel as nib
from nibabel.orientations import axcodes2ornt, ornt_transform, apply_orientation, aff2axcodes

from monai.transforms import (
    Compose,
    LoadImaged,
    EnsureChannelFirstd,
    Orientationd,
    CropForegroundd,
    EnsureTyped,
    MapTransform,
)
from monai.networks.nets import SwinUNETR
from monai.inferers import sliding_window_inference

EXPERIMENT_KEY = "dwi_adc"

EXPERIMENTS = {
    "dwi": {
        "dataset_name": "Dataset002_ISLES_DWI",
        "in_channels": 1,
        "channel_tags": ["dwi"],
        "save_dir": os.path.join(PROJECT_ROOT, 'checkpoints_swin_dwi_improved_v2'),
        "model_name": "swinunetr_dwi",
    },
    "dwi_adc": {
        "dataset_name": "Dataset001_ISLES_DWI_ADC",
        "in_channels": 2,
        "channel_tags": ["dwi", "adc"],
        "save_dir": os.path.join(PROJECT_ROOT, 'checkpoints_swin_dwi_adc_improved_v2'),
        "model_name": "swinunetr_dwi_adc",
    },
    "dwi_adc_edge": {
        "dataset_name": "Dataset003_ISLES_DWI_ADC_EDGE",
        "in_channels": 3,
        "channel_tags": ["dwi", "adc", "edge"],
        "save_dir": os.path.join(PROJECT_ROOT, 'checkpoints_swin_dwi_adc_edge_improved_v2'),
        "model_name": "swinunetr_dwi_adc_edge",
    },
    "dwi_adc_prior": {
        "dataset_name": "Dataset004_ISLES_DWI_ADC_PRIOR",
        "in_channels": 3,
        "channel_tags": ["dwi", "adc", "prior"],
        "save_dir": os.path.join(PROJECT_ROOT, 'checkpoints_swin_dwi_adc_prior_improved_v2'),
        "model_name": "swinunetr_dwi_adc_prior",
    },
    "dwi_adc_edge_prior": {
        "dataset_name": "Dataset005_ISLES_DWI_ADC_EDGE_PRIOR",
        "in_channels": 4,
        "channel_tags": ["dwi", "adc", "edge", "prior"],
        "save_dir": os.path.join(PROJECT_ROOT, 'checkpoints_swin_dwi_adc_edge_prior_improved_v2'),
        "model_name": "swinunetr_dwi_adc_edge_prior",
    },
}

CFG = EXPERIMENTS[EXPERIMENT_KEY]


ROOT        = os.path.join(NNUNET_RAW, CFG["dataset_name"])
IMAGES_TR   = os.path.join(ROOT, "imagesTr")
LABELS_TR   = os.path.join(ROOT, "labelsTr")
SPLITS_JSON = os.path.join(NNUNET_PREPROCESSED, CFG["dataset_name"], "splits_final.json")

SAVE_DIR = CFG["save_dir"]
DEVICE   = "cuda" if torch.cuda.is_available() else "cpu"

ROI_SIZE     = (64, 64, 64)
ROBUST_LOWER = 0.5
ROBUST_UPPER = 99.5
NUM_FOLDS    = 5

EMPTY_CASES = {"case_0150", "case_0151", "case_0170"}


class ChannelWiseNormalizeByTagd(MapTransform):
    def __init__(self, keys, channel_tags):
        super().__init__(keys)
        self.channel_tags = channel_tags

    @staticmethod
    def robust_minmax(x, lower_p=0.5, upper_p=99.5):
        x = x.astype(np.float32)
        valid = np.isfinite(x)
        if not np.any(valid):
            return np.zeros_like(x, dtype=np.float32)
        vals = x[valid]
        lo = np.percentile(vals, lower_p)
        hi = np.percentile(vals, upper_p)
        if hi <= lo:
            return np.zeros_like(x, dtype=np.float32)
        x = np.clip(x, lo, hi)
        return ((x - lo) / (hi - lo + 1e-8)).astype(np.float32)

    @staticmethod
    def simple_minmax(x):
        x = x.astype(np.float32)
        mn, mx = np.min(x), np.max(x)
        if mx <= mn:
            return np.zeros_like(x, dtype=np.float32)
        return ((x - mn) / (mx - mn + 1e-8)).astype(np.float32)

    def __call__(self, data):
        d = dict(data)
        for key in self.keys:
            img = d[key]
            out = []
            for c in range(img.shape[0]):
                tag = self.channel_tags[c]
                if tag in ["dwi", "adc"]:
                    out.append(self.robust_minmax(img[c], ROBUST_LOWER, ROBUST_UPPER))
                else:
                    out.append(self.simple_minmax(img[c]))
            d[key] = np.stack(out, axis=0).astype(np.float32)
        return d


def round32(x):
    return max(32, int(np.ceil(x / 32)) * 32)


def build_case_dicts(images_dir, labels_dir, in_channels):
    label_files = sorted(glob(os.path.join(labels_dir, "*.nii.gz")))
    cases = []
    for label_path in label_files:
        case_id = os.path.basename(label_path).replace(".nii.gz", "")
        if case_id in EMPTY_CASES:
            print(f"Atlandı (boş maske): {case_id}")
            continue
        image_paths = []
        for c in range(in_channels):
            img_path = os.path.join(images_dir, f"{case_id}_{c:04d}.nii.gz")
            if not os.path.exists(img_path):
                raise FileNotFoundError(f"Görüntü bulunamadı: {img_path}")
            image_paths.append(img_path)
        image_field = image_paths[0] if in_channels == 1 else image_paths
        cases.append({"case_id": case_id, "image": image_field, "label": label_path})
    return cases


def load_splits(path):
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def get_val_files(all_cases, splits, fold):
    case_map = {item["case_id"]: item for item in all_cases}
    return [case_map[cid] for cid in splits[fold]["val"] if cid in case_map]


def pred_ras_to_original(pred_np, gt_nib_orig):
    orig_axcodes = aff2axcodes(gt_nib_orig.affine)
    orig_ornt    = axcodes2ornt(orig_axcodes)
    ras_ornt     = axcodes2ornt(("R", "A", "S"))
    transform    = ornt_transform(ras_ornt, orig_ornt)
    return apply_orientation(pred_np, transform).astype(np.uint8)


def get_bbox_from_meta(cropped_img_meta):
    affine = cropped_img_meta["affine"]
    return (
        int(round(affine[0, 3].item())),
        int(round(affine[1, 3].item())),
        int(round(affine[2, 3].item())),
    )


def pad_to_roi(tensor, target_shape):
    """(B,C,H,W,D) → target_shape (H_t,W_t,D_t) boyutuna pad et."""
    pad = []
    for i in range(2, -1, -1):  # D, W, H
        diff = max(0, target_shape[i] - tensor.shape[i + 2])
        pad += [diff // 2, diff - diff // 2]
    return torch.nn.functional.pad(tensor, pad, mode='constant', value=0)


def run_inference_on_input(inputs, crop_shape, model):
    """
    Her boyutu 32'nin katına yuvarla → minimum padding → inference → crop geri al.
    İnce kesitler (z<64) için pad bölgesinde yanlış tahmin sorunu ortadan kalkar.
    """
    adaptive_roi = (
        round32(min(crop_shape[0], ROI_SIZE[0])),
        round32(min(crop_shape[1], ROI_SIZE[1])),
        round32(min(crop_shape[2], ROI_SIZE[2])),
    )

    thin_slice    = crop_shape[2] < ROI_SIZE[2]
    overlap       = 0.0 if thin_slice else 0.5
    inputs_padded = pad_to_roi(inputs, adaptive_roi)

    with torch.no_grad():
        raw = sliding_window_inference(
            inputs=inputs_padded,
            roi_size=adaptive_roi,
            sw_batch_size=1,
            predictor=model,
            overlap=overlap,
        )

    pred    = torch.softmax(raw, dim=1)[0, 1]
    pred_np = (pred > 0.5).cpu().numpy().astype(np.uint8)

    # Sadece gerçek crop boyutunu döndür
    pred_np = pred_np[:crop_shape[0], :crop_shape[1], :crop_shape[2]]
    return pred_np


def load_model(checkpoint_path, in_channels):
    model = SwinUNETR(
        in_channels=in_channels,
        out_channels=2,
        feature_size=48,
        use_checkpoint=False,
        spatial_dims=3,
    ).to(DEVICE)

    state = torch.load(checkpoint_path, map_location=DEVICE)
    if isinstance(state, dict):
        if "model_state_dict" in state:
            state = state["model_state_dict"]
        elif "state_dict" in state:
            state = state["state_dict"]
    model.load_state_dict(state)
    model.eval()
    print(f"Model yuklendi: {checkpoint_path}")
    return model


def run_inference_fold(fold, all_cases, splits):
    print("=" * 70)
    print(f"FOLD {fold} INFERENCE BASLIYOR")

    ckpt_path = os.path.join(SAVE_DIR, f"{CFG['model_name']}_fold{fold}_best.pth")
    if not os.path.exists(ckpt_path):
        print(f"Checkpoint bulunamadi, atlaniyor: {ckpt_path}")
        return

    pred_dir = os.path.join(SAVE_DIR, f"pred_fold{fold}")
    os.makedirs(pred_dir, exist_ok=True)

    val_files = get_val_files(all_cases, splits, fold)
    print(f"Val vaka sayisi: {len(val_files)}")

    pre_transforms = Compose([
        LoadImaged(keys=["image"]),
        EnsureChannelFirstd(keys=["image"]),
        Orientationd(keys=["image"], axcodes="RAS"),
        ChannelWiseNormalizeByTagd(keys=["image"], channel_tags=CFG["channel_tags"]),
        EnsureTyped(keys=["image"]),
    ])
    crop_transform = CropForegroundd(keys=["image"], source_key="image")
    model = load_model(ckpt_path, CFG["in_channels"])

    for idx, val_file in enumerate(val_files):
        case_id     = val_file["case_id"]
        gt_nib_orig = nib.load(val_file["label"])
        gt_shape    = gt_nib_orig.shape

        print(f"  [{idx+1}/{len(val_files)}] {case_id}  GT={gt_shape}")

        pre_data   = pre_transforms({"image": val_file["image"]})
        ras_shape  = tuple(pre_data["image"].shape[1:])

        crop_data  = crop_transform(pre_data)
        crop_shape = tuple(crop_data["image"].shape[1:])
        bbox_min   = get_bbox_from_meta(crop_data["image"].meta)
        bbox_max   = (
            bbox_min[0] + crop_shape[0],
            bbox_min[1] + crop_shape[1],
            bbox_min[2] + crop_shape[2],
        )

        inputs    = crop_data["image"].unsqueeze(0).to(DEVICE)
        pred_crop = run_inference_on_input(inputs, crop_shape, model)

        tag = "ince-kesit" if crop_shape[2] < ROI_SIZE[2] else "normal"
        print(f"    [{tag}] crop={crop_shape}  pred(crop)={pred_crop.sum()}")

        pred_ras = np.zeros(ras_shape, dtype=np.uint8)
        pred_ras[
            bbox_min[0]:bbox_max[0],
            bbox_min[1]:bbox_max[1],
            bbox_min[2]:bbox_max[2],
        ] = pred_crop

        pred_orig = pred_ras_to_original(pred_ras, gt_nib_orig)
        pred_orig = pred_orig[:gt_shape[0], :gt_shape[1], :gt_shape[2]]

        if pred_orig.shape == gt_shape:
            print(f"    Shape OK: {pred_orig.shape} | pred={pred_orig.sum()}")
        else:
            print(f"    Shape uyumsuz: pred={pred_orig.shape} GT={gt_shape}")

        pred_nib = nib.Nifti1Image(pred_orig, affine=gt_nib_orig.affine, header=gt_nib_orig.header)
        pred_nib.header['qform_code'] = 1
        pred_nib.header['sform_code'] = 1
        nib.save(pred_nib, os.path.join(pred_dir, f"{case_id}.nii.gz"))
        print(f"    Kaydedildi")

    print(f"Fold {fold} tamamlandi -> {pred_dir}")
    print("=" * 70)


def main():
    print("=" * 70)
    print(f"SWIN INFERENCE v8 - Experiment: {EXPERIMENT_KEY}")
    print(f"Save dir : {SAVE_DIR}")
    print(f"Device   : {DEVICE}")
    print("=" * 70)

    all_cases = build_case_dicts(IMAGES_TR, LABELS_TR, CFG["in_channels"])
    splits    = load_splits(SPLITS_JSON)

    for fold in range(NUM_FOLDS):
        run_inference_fold(fold, all_cases, splits)

    print("\nTum foldlar tamamlandi!")


if __name__ == "__main__":
    main()
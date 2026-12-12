import os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from paths import *  # edit paths.py or set environment variables to point to your data
import os
import json
from glob import glob
import multiprocessing
from typing import Dict, List, Any

import numpy as np
import torch
from torch.utils.data import DataLoader

from monai.data import CacheDataset, decollate_batch, list_data_collate
from monai.transforms import (
    Compose,
    LoadImaged,
    EnsureChannelFirstd,
    Orientationd,
    CropForegroundd,
    SpatialPadd,
    RandCropByPosNegLabeld,
    RandFlipd,
    RandRotate90d,
    EnsureTyped,
    Activations,
    AsDiscrete,
    MapTransform,
)
from monai.networks.nets import SwinUNETR
from monai.losses import DiceFocalLoss  # <-- DiceCELoss yerine DiceFocalLoss eklendi
from monai.metrics import DiceMetric
from monai.inferers import sliding_window_inference
EMPTY_CASES = {"case_0150", "case_0151", "case_0170"}
# =========================================================
# DENEY SEÇİMİ
# =========================================================
EXPERIMENT_KEY = "dwi_adc"
# seçenekler:
# "dwi"
# "dwi_adc"
# "dwi_adc_edge"
# "dwi_adc_prior"
# "dwi_adc_edge_prior"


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

# =========================================================
# GENEL AYARLAR
# =========================================================


ROOT = os.path.join(NNUNET_RAW, CFG["dataset_name"])
IMAGES_TR = os.path.join(ROOT, "imagesTr")
LABELS_TR = os.path.join(ROOT, "labelsTr")
SPLITS_JSON = os.path.join(NNUNET_PREPROCESSED, CFG["dataset_name"], "splits_final.json")

SAVE_DIR = CFG["save_dir"]
os.makedirs(SAVE_DIR, exist_ok=True)

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

NUM_WORKERS = 0
CACHE_RATE = 0.3
BATCH_SIZE = 1
ACCUMULATION_STEPS = 4  # <-- Gradient Accumulation için eklendi (Efektif batch size = 4)
NUM_FOLDS = 5

MAX_EPOCHS = 45
VAL_INTERVAL = 5

LR = 1e-5
WEIGHT_DECAY = 1e-5

ROI_SIZE = (64, 64, 64)

ROBUST_LOWER = 0.5
ROBUST_UPPER = 99.5


# =========================================================
# CHANNEL-WISE NORMALIZATION
# =========================================================
class ChannelWiseNormalizeByTagd(MapTransform):
    def __init__(self, keys, channel_tags):
        super().__init__(keys)
        self.channel_tags = channel_tags

    @staticmethod
    def robust_minmax(x: np.ndarray, lower_p=0.5, upper_p=99.5) -> np.ndarray:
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
        x = (x - lo) / (hi - lo + 1e-8)
        return x.astype(np.float32)

    @staticmethod
    def simple_minmax(x: np.ndarray) -> np.ndarray:
        x = x.astype(np.float32)
        mn = np.min(x)
        mx = np.max(x)
        if mx <= mn:
            return np.zeros_like(x, dtype=np.float32)
        return ((x - mn) / (mx - mn + 1e-8)).astype(np.float32)

    def __call__(self, data):
        d = dict(data)
        for key in self.keys:
            img = d[key]  # [C, H, W, D]
            out = []
            for c in range(img.shape[0]):
                tag = self.channel_tags[c]

                if tag in ["dwi", "adc"]:
                    out.append(self.robust_minmax(img[c], ROBUST_LOWER, ROBUST_UPPER))
                elif tag in ["edge", "prior"]:
                    out.append(self.simple_minmax(img[c]))
                else:
                    out.append(self.simple_minmax(img[c]))

            d[key] = np.stack(out, axis=0).astype(np.float32)
        return d


# =========================================================
# VERİ HAZIRLAMA
# =========================================================
def build_case_dicts(images_dir: str, labels_dir: str, in_channels: int) -> List[Dict[str, Any]]:
    label_files = sorted(glob(os.path.join(labels_dir, "*.nii.gz")))
    cases = []

    for label_path in label_files:
        case_id = os.path.basename(label_path).replace(".nii.gz", "")

        image_paths = []
        for c in range(in_channels):
            img_path = os.path.join(images_dir, f"{case_id}_{c:04d}.nii.gz")
            if not os.path.exists(img_path):
                raise FileNotFoundError(f"Görüntü bulunamadı: {img_path}")
            image_paths.append(img_path)

        image_field = image_paths[0] if in_channels == 1 else image_paths

        if case_id in EMPTY_CASES:
            print(f"Atlandı (boş maske): {case_id}")
            continue

        cases.append({
            "case_id": case_id,
            "image": image_field,
            "label": label_path,
        })

    return cases


def load_splits(split_json_path: str):
    if not os.path.exists(split_json_path):
        raise FileNotFoundError(f"splits_final.json bulunamadı: {split_json_path}")

    with open(split_json_path, "r", encoding="utf-8") as f:
        return json.load(f)


def get_train_val_files(all_cases, splits, fold: int):
    case_map = {item["case_id"]: item for item in all_cases}
    train_ids = splits[fold]["train"]
    val_ids = splits[fold]["val"]

    train_files = [case_map[cid] for cid in train_ids if cid in case_map]
    val_files = [case_map[cid] for cid in val_ids if cid in case_map]
    return train_files, val_files


# =========================================================
# TRANSFORMS
# =========================================================
def create_transforms(channel_tags: List[str]):
    train_transforms = Compose([
        LoadImaged(keys=["image", "label"]),
        EnsureChannelFirstd(keys=["image", "label"]),
        Orientationd(keys=["image", "label"], axcodes="RAS"),

        ChannelWiseNormalizeByTagd(keys=["image"], channel_tags=channel_tags),

        CropForegroundd(keys=["image", "label"], source_key="image"),
        SpatialPadd(keys=["image", "label"], spatial_size=ROI_SIZE),

        RandCropByPosNegLabeld(
            keys=["image", "label"],
            label_key="label",
            spatial_size=ROI_SIZE,
            pos=2,
            neg=1,
            num_samples=2,
            image_key="image",
            image_threshold=0,
            allow_smaller=False,
        ),

        RandFlipd(keys=["image", "label"], prob=0.5, spatial_axis=0),
        RandFlipd(keys=["image", "label"], prob=0.5, spatial_axis=1),
        RandFlipd(keys=["image", "label"], prob=0.5, spatial_axis=2),
        RandRotate90d(keys=["image", "label"], prob=0.5, max_k=3),

        EnsureTyped(keys=["image", "label"]),
    ])

    val_transforms = Compose([
        LoadImaged(keys=["image", "label"]),
        EnsureChannelFirstd(keys=["image", "label"]),
        Orientationd(keys=["image", "label"], axcodes="RAS"),

        ChannelWiseNormalizeByTagd(keys=["image"], channel_tags=channel_tags),

        CropForegroundd(keys=["image", "label"], source_key="image"),
        SpatialPadd(keys=["image", "label"], spatial_size=ROI_SIZE),

        EnsureTyped(keys=["image", "label"]),
    ])

    return train_transforms, val_transforms


# =========================================================
# DATALOADER
# =========================================================
def create_dataloaders(train_files, val_files, train_transforms, val_transforms):
    train_ds = CacheDataset(
        data=train_files,
        transform=train_transforms,
        cache_rate=CACHE_RATE,
        num_workers=NUM_WORKERS,
    )

    val_ds = CacheDataset(
        data=val_files,
        transform=val_transforms,
        cache_rate=CACHE_RATE,
        num_workers=NUM_WORKERS,
    )

    train_loader = DataLoader(
        train_ds,
        batch_size=BATCH_SIZE,
        shuffle=True,
        num_workers=NUM_WORKERS,
        pin_memory=torch.cuda.is_available(),
        collate_fn=list_data_collate,
    )

    val_loader = DataLoader(
        val_ds,
        batch_size=1,
        shuffle=False,
        num_workers=NUM_WORKERS,
        pin_memory=torch.cuda.is_available(),
        collate_fn=list_data_collate,
    )

    return train_loader, val_loader


# =========================================================
# MODEL
# =========================================================
def create_model(in_channels: int):
    model = SwinUNETR(
        in_channels=in_channels,
        out_channels=2,
        feature_size=48,
        use_checkpoint=True,
        spatial_dims=3,
    ).to(DEVICE)

    RESUME_CHECKPOINT = os.path.join(PROJECT_ROOT, 'checkpoints_swin_dwi_improved_v2', 'swinunetr_dwi_fold0_best.pth')

    if os.path.exists(RESUME_CHECKPOINT):
        checkpoint = torch.load(RESUME_CHECKPOINT, map_location=DEVICE)

        # Checkpoint'in yapısını kontrol et
        if isinstance(checkpoint, dict):
            if "model_state_dict" in checkpoint:
                model.load_state_dict(checkpoint["model_state_dict"])
            elif "state_dict" in checkpoint:
                model.load_state_dict(checkpoint["state_dict"])
            else:
                # Direkt state_dict olarak kaydedilmiş
                model.load_state_dict(checkpoint)
        else:
            model.load_state_dict(checkpoint)

        print(f"✅ Checkpoint yüklendi: {RESUME_CHECKPOINT}")
    else:
        print("⚠️  Checkpoint bulunamadı, sıfırdan başlıyor!")

    return model


# =========================================================
# VALIDATION
# =========================================================
def validate(model, val_loader, dice_metric, post_pred, post_label):
    model.eval()
    dice_metric.reset()

    with torch.no_grad():
        for val_data in val_loader:
            val_inputs = val_data["image"].to(DEVICE)
            val_labels = val_data["label"].to(DEVICE)

            val_outputs = sliding_window_inference(
                inputs=val_inputs,
                roi_size=ROI_SIZE,
                sw_batch_size=1,
                predictor=model,
                overlap=0.5,
            )

            val_outputs = [post_pred(i) for i in decollate_batch(val_outputs)]
            val_labels = [post_label(i) for i in decollate_batch(val_labels)]

            dice_metric(y_pred=val_outputs, y=val_labels)

    metric = dice_metric.aggregate().item()
    return metric


# =========================================================
# EĞİTİM
# =========================================================
def run_fold(fold: int, all_cases, splits):
    print("=" * 80)
    print(f"EXPERIMENT : {EXPERIMENT_KEY}")
    print(f"FOLD       : {fold}")
    print(f"DEVICE     : {DEVICE}")
    print(f"ROI_SIZE   : {ROI_SIZE}")
    print(f"CHANNELS   : {CFG['in_channels']} -> {CFG['channel_tags']}")
    print("=" * 80)

    train_files, val_files = get_train_val_files(all_cases, splits, fold)

    print(f"Toplam vaka : {len(all_cases)}")
    print(f"Train vaka  : {len(train_files)}")
    print(f"Val vaka    : {len(val_files)}")

    train_transforms, val_transforms = create_transforms(CFG["channel_tags"])
    train_loader, val_loader = create_dataloaders(
        train_files, val_files, train_transforms, val_transforms
    )

    model = create_model(CFG["in_channels"])

    # <-- DiceCELoss yerine DiceFocalLoss kullanılıyor.
    # gamma=2.0, modelin kendine güvendiği kolay arka plan piksellerini görmezden gelip
    # inme lezyonu gibi zor ve küçük alanlara odaklanmasını sağlar.
    loss_function = DiceFocalLoss(to_onehot_y=True, softmax=True, gamma=2.0)

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=LR,
        weight_decay=WEIGHT_DECAY
    )

    dice_metric = DiceMetric(include_background=False, reduction="mean")

    post_pred = Compose([
        Activations(softmax=True),
        AsDiscrete(argmax=True, to_onehot=2),
    ])

    post_label = Compose([
        AsDiscrete(to_onehot=2),
    ])

    best_model_path = os.path.join(SAVE_DIR, f"{CFG['model_name']}_fold{fold}_best.pth")
    last_model_path = os.path.join(SAVE_DIR, f"{CFG['model_name']}_fold{fold}_last.pth")

    best_metric = -1.0
    best_metric_epoch = -1

    for epoch in range(MAX_EPOCHS):
        print("-" * 80)
        print(f"Fold {fold} - Epoch {epoch + 1}/{MAX_EPOCHS}")

        model.train()
        epoch_loss = 0.0
        step_count = 0

        # <-- Her epoch başında gradyanları sıfırlıyoruz
        optimizer.zero_grad()

        for step, batch_data in enumerate(train_loader, start=1):
            inputs = batch_data["image"].to(DEVICE)
            labels = batch_data["label"].to(DEVICE)

            outputs = model(inputs)
            loss = loss_function(outputs, labels)

            # <-- Gradient Accumulation: Loss'u biriktirme adım sayısına bölüyoruz
            loss = loss / ACCUMULATION_STEPS
            loss.backward()

            # <-- Belirlenen adım sayısına (ACCUMULATION_STEPS) ulaştığımızda veya
            # loader'ın sonuna geldiğimizde ağırlıkları güncelliyoruz
            if step % ACCUMULATION_STEPS == 0 or step == len(train_loader):
                optimizer.step()
                optimizer.zero_grad()

            # Ekrana yazdırırken gerçek loss değerini görmek için geri çarpıyoruz
            epoch_loss += (loss.item() * ACCUMULATION_STEPS)
            step_count += 1

            print(f"  Step {step}/{len(train_loader)} - loss: {(loss.item() * ACCUMULATION_STEPS):.4f}")

        epoch_loss /= max(step_count, 1)
        print(f"Epoch average loss: {epoch_loss:.4f}")

        torch.save(model.state_dict(), last_model_path)

        if (epoch + 1) % VAL_INTERVAL == 0:
            metric = validate(model, val_loader, dice_metric, post_pred, post_label)
            print(f"Validation Dice: {metric:.4f}")

            if metric > best_metric:
                best_metric = metric
                best_metric_epoch = epoch + 1
                torch.save(model.state_dict(), best_model_path)
                print("Best model updated.")

    print("=" * 80)
    print(f"Fold {fold} finished.")
    print(f"Best Dice  : {best_metric:.4f}")
    print(f"Best Epoch : {best_metric_epoch}")
    print(f"Best Model : {best_model_path}")
    print("=" * 80)


# =========================================================
# ANA ÇALIŞMA
# =========================================================
def main():
    print("=" * 80)
    print("IMPROVED SWIN TRAINING STARTED - V2")
    print(f"Experiment : {EXPERIMENT_KEY}")
    print(f"Dataset    : {CFG['dataset_name']}")
    print(f"Save dir   : {SAVE_DIR}")
    print("=" * 80)

    all_cases = build_case_dicts(IMAGES_TR, LABELS_TR, CFG["in_channels"])
    splits = load_splits(SPLITS_JSON)

    for fold in range(NUM_FOLDS):
        run_fold(fold, all_cases, splits)


if __name__ == "__main__":
    multiprocessing.freeze_support()
    main()
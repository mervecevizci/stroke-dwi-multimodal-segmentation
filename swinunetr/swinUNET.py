import os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from paths import *  # edit paths.py or set environment variables to point to your data
import os
import json
from glob import glob
import multiprocessing

import torch
from torch.utils.data import DataLoader

from monai.data import CacheDataset, decollate_batch, list_data_collate
from monai.transforms import (
    Compose,
    LoadImaged,
    EnsureChannelFirstd,
    Orientationd,
    ScaleIntensityRanged,
    CropForegroundd,
    SpatialPadd,
    RandCropByPosNegLabeld,
    RandFlipd,
    RandRotate90d,
    EnsureTyped,
    Activations,
    AsDiscrete,
)
from monai.networks.nets import SwinUNETR
from monai.losses import DiceCELoss
from monai.metrics import DiceMetric
from monai.inferers import sliding_window_inference


# =========================================================
# AYARLAR
# =========================================================
ROOT = os.path.join(NNUNET_RAW, 'Dataset002_ISLES_DWI')
IMAGES_TR = os.path.join(ROOT, "imagesTr")
LABELS_TR = os.path.join(ROOT, "labelsTr")

SPLITS_JSON = os.path.join(NNUNET_PREPROCESSED, 'Dataset002_ISLES_DWI', 'splits_final.json')

FOLD = 4
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

NUM_WORKERS = 0
BATCH_SIZE = 1
MAX_EPOCHS = 100
VAL_INTERVAL = 5
LR = 1e-4

ROI_SIZE = (64, 64, 64)

INTENSITY_A_MIN = 0
INTENSITY_A_MAX = 3000

CACHE_RATE = 0.3

SAVE_DIR = os.path.join(PROJECT_ROOT, 'checkpoints_swin_dwi')
os.makedirs(SAVE_DIR, exist_ok=True)


# =========================================================
# YARDIMCI FONKSİYONLAR
# =========================================================
def build_case_dicts_dwi(images_dir, labels_dir):
    label_files = sorted(glob(os.path.join(labels_dir, "*.nii.gz")))
    cases = []

    for label_path in label_files:
        case_id = os.path.basename(label_path).replace(".nii.gz", "")
        image_path = os.path.join(images_dir, f"{case_id}_0000.nii.gz")

        if not os.path.exists(image_path):
            raise FileNotFoundError(f"Görüntü bulunamadı: {image_path}")

        cases.append({
            "case_id": case_id,
            "image": image_path,
            "label": label_path
        })

    return cases


def load_splits(split_json_path):
    if not os.path.exists(split_json_path):
        raise FileNotFoundError(f"splits_final.json bulunamadı: {split_json_path}")

    with open(split_json_path, "r", encoding="utf-8") as f:
        splits = json.load(f)

    return splits


def get_train_val_files(all_cases, splits, fold):
    case_map = {item["case_id"]: item for item in all_cases}

    train_ids = splits[fold]["train"]
    val_ids = splits[fold]["val"]

    train_files = [case_map[cid] for cid in train_ids]
    val_files = [case_map[cid] for cid in val_ids]

    return train_files, val_files


def create_transforms():
    train_transforms = Compose([
        LoadImaged(keys=["image", "label"]),
        EnsureChannelFirstd(keys=["image", "label"]),
        Orientationd(keys=["image", "label"], axcodes="RAS"),

        ScaleIntensityRanged(
            keys=["image"],
            a_min=INTENSITY_A_MIN,
            a_max=INTENSITY_A_MAX,
            b_min=0.0,
            b_max=1.0,
            clip=True,
        ),

        CropForegroundd(keys=["image", "label"], source_key="image"),

        # Küçük hacimleri ROI boyutuna kadar pad eder
        SpatialPadd(keys=["image", "label"], spatial_size=ROI_SIZE),

        RandCropByPosNegLabeld(
            keys=["image", "label"],
            label_key="label",
            spatial_size=ROI_SIZE,
            pos=1,
            neg=1,
            num_samples=1,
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

        ScaleIntensityRanged(
            keys=["image"],
            a_min=INTENSITY_A_MIN,
            a_max=INTENSITY_A_MAX,
            b_min=0.0,
            b_max=1.0,
            clip=True,
        ),

        CropForegroundd(keys=["image", "label"], source_key="image"),
        SpatialPadd(keys=["image", "label"], spatial_size=ROI_SIZE),
        EnsureTyped(keys=["image", "label"]),
    ])

    return train_transforms, val_transforms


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


def create_model():
    model = SwinUNETR(
        in_channels=1,
        out_channels=2,
        feature_size=48,
        use_checkpoint=True,
        spatial_dims=3,
    ).to(DEVICE)

    return model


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
# ANA ÇALIŞMA
# =========================================================
def main():
    print("=" * 70)
    print("SwinUNETR DWI Training Started")
    print(f"Device      : {DEVICE}")
    print(f"Fold        : {FOLD}")
    print(f"ROI_SIZE    : {ROI_SIZE}")
    print(f"NUM_WORKERS : {NUM_WORKERS}")
    print("=" * 70)

    all_cases = build_case_dicts_dwi(IMAGES_TR, LABELS_TR)
    splits = load_splits(SPLITS_JSON)
    train_files, val_files = get_train_val_files(all_cases, splits, FOLD)

    print(f"Toplam vaka : {len(all_cases)}")
    print(f"Train vaka  : {len(train_files)}")
    print(f"Val vaka    : {len(val_files)}")

    train_transforms, val_transforms = create_transforms()
    train_loader, val_loader = create_dataloaders(
        train_files, val_files, train_transforms, val_transforms
    )

    model = create_model()

    loss_function = DiceCELoss(to_onehot_y=True, softmax=True)
    optimizer = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=1e-5)
    dice_metric = DiceMetric(include_background=False, reduction="mean")

    post_pred = Compose([
        Activations(softmax=True),
        AsDiscrete(argmax=True, to_onehot=2),
    ])

    post_label = Compose([
        AsDiscrete(to_onehot=2),
    ])

    best_model_path = os.path.join(SAVE_DIR, f"swinunetr_dwi_fold{FOLD}_best.pth")
    last_model_path = os.path.join(SAVE_DIR, f"swinunetr_dwi_fold{FOLD}_last.pth")

    best_metric = -1.0
    best_metric_epoch = -1

    for epoch in range(MAX_EPOCHS):
        print("-" * 70)
        print(f"Epoch {epoch + 1}/{MAX_EPOCHS}")

        model.train()
        epoch_loss = 0.0
        step_count = 0

        for step, batch_data in enumerate(train_loader, start=1):
            inputs = batch_data["image"].to(DEVICE)
            labels = batch_data["label"].to(DEVICE)

            optimizer.zero_grad()
            outputs = model(inputs)
            loss = loss_function(outputs, labels)
            loss.backward()
            optimizer.step()

            epoch_loss += loss.item()
            step_count += 1

            print(f"  Step {step}/{len(train_loader)} - loss: {loss.item():.4f}")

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

    print("=" * 70)
    print("Training finished.")
    print(f"Best Dice  : {best_metric:.4f}")
    print(f"Best Epoch : {best_metric_epoch}")
    print(f"Best Model : {best_model_path}")
    print("=" * 70)


if __name__ == "__main__":
    multiprocessing.freeze_support()
    main()
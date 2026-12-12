import os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from paths import *  # edit paths.py or set environment variables to point to your data
import os
import random
import numpy as np
import torch
import nibabel as nib
from glob import glob
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingLR
from monai.transforms import (
    Compose, LoadImaged, EnsureChannelFirstd,
    Orientationd, CropForegroundd, EnsureTyped, MapTransform,
)
from monai.networks.nets import SwinUNETR
from monai.losses import DiceCELoss
from monai.inferers import sliding_window_inference
from nibabel.orientations import axcodes2ornt, ornt_transform, apply_orientation, aff2axcodes
import pandas as pandas_lib

# ===================== AYARLAR =====================
EXTERNAL_BASE = PROJECT_ROOT

EXPERIMENTS = {
    "dwi": {
        "in_channels":   1,
        "channel_tags":  ["dwi"],
        "checkpoint_dir": os.path.join(PROJECT_ROOT, 'checkpoints_swin_dwi_improved_v2'),
        "model_name":    "swinunetr_dwi",
        "best_fold":     2,
        "images_dir":    os.path.join(EXTERNAL_BASE, "external_dwi_resampled", "imagesTs"),
        "labels_dir":    os.path.join(EXTERNAL_BASE, "external_dwi_resampled", "labelsTs"),
        "finetune_dir":  os.path.join(EXTERNAL_BASE, "checkpoints_swin_dwi_finetuned"),
    },
    "dwi_adc": {
        "in_channels":   2,
        "channel_tags":  ["dwi", "adc"],
        "checkpoint_dir": os.path.join(PROJECT_ROOT, 'checkpoints_swin_dwi_adc_improved_v2'),
        "model_name":    "swinunetr_dwi_adc",
        "best_fold":     2,
        "images_dir":    os.path.join(EXTERNAL_BASE, "external_dwi_adc_resampled", "imagesTs"),
        "labels_dir":    os.path.join(EXTERNAL_BASE, "external_dwi_adc_resampled", "labelsTs"),
        "finetune_dir":  os.path.join(EXTERNAL_BASE, "checkpoints_swin_dwi_adc_finetuned"),
    },
    "dwi_adc_edge": {
        "in_channels":   3,
        "channel_tags":  ["dwi", "adc", "edge"],
        "checkpoint_dir": os.path.join(PROJECT_ROOT, 'checkpoints_swin_dwi_adc_edge_improved_v2'),
        "model_name":    "swinunetr_dwi_adc_edge",
        "best_fold":     3,
        "images_dir":    os.path.join(EXTERNAL_BASE, "external_dwi_adc_edge_resampled", "imagesTs"),
        "labels_dir":    os.path.join(EXTERNAL_BASE, "external_dwi_adc_edge_resampled", "labelsTs"),
        "finetune_dir":  os.path.join(EXTERNAL_BASE, "checkpoints_swin_dwi_adc_edge_finetuned"),
    },
    "dwi_adc_prior": {
        "in_channels":   3,
        "channel_tags":  ["dwi", "adc", "prior"],
        "checkpoint_dir": os.path.join(PROJECT_ROOT, 'checkpoints_swin_dwi_adc_prior_improved_v2'),
        "model_name":    "swinunetr_dwi_adc_prior",
        "best_fold":     3,
        "images_dir":    os.path.join(EXTERNAL_BASE, "external_dwi_adc_prior_resampled", "imagesTs"),
        "labels_dir":    os.path.join(EXTERNAL_BASE, "external_dwi_adc_prior_resampled", "labelsTs"),
        "finetune_dir":  os.path.join(EXTERNAL_BASE, "checkpoints_swin_dwi_adc_prior_finetuned"),
    },
    "dwi_adc_edge_prior": {
        "in_channels":   4,
        "channel_tags":  ["dwi", "adc", "edge", "prior"],
        "checkpoint_dir": os.path.join(PROJECT_ROOT, 'checkpoints_swin_dwi_adc_edge_prior_improved_v2'),
        "model_name":    "swinunetr_dwi_adc_edge_prior",
        "best_fold":     3,
        "images_dir":    os.path.join(EXTERNAL_BASE, "external_dwi_adc_edge_prior_resampled", "imagesTs"),
        "labels_dir":    os.path.join(EXTERNAL_BASE, "external_dwi_adc_edge_prior_resampled", "labelsTs"),
        "finetune_dir":  os.path.join(EXTERNAL_BASE, "checkpoints_swin_dwi_adc_edge_prior_finetuned"),
    },
}

SKIP_CASES   = set()       # boş — tüm 50 vaka kullanılır
DEVICE       = "cuda" if torch.cuda.is_available() else "cpu"
ROI_SIZE     = (64, 64, 64)
ROBUST_LOWER = 0.5
ROBUST_UPPER = 99.5
NUM_EPOCHS   = 100
LR           = 1e-5
TRAIN_SIZE   = 40          # 50 vaka → 40 train + 10 test
TEST_SIZE    = 10
RANDOM_SEED  = 42
EPS          = 1e-8
# ===================================================


# ── Normalize ──────────────────────────────────────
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


# ── Yardımcı ───────────────────────────────────────
def round32(x):
    return max(32, int(np.ceil(x / 32)) * 32)

def pad_to_roi(tensor, target_shape):
    pad = []
    for i in range(2, -1, -1):
        diff = max(0, target_shape[i] - tensor.shape[i + 2])
        pad += [diff // 2, diff - diff // 2]
    return torch.nn.functional.pad(tensor, pad, mode='constant', value=0)

def get_bbox_from_meta(cropped_img_meta):
    affine = cropped_img_meta["affine"]
    return (
        int(round(affine[0, 3].item())),
        int(round(affine[1, 3].item())),
        int(round(affine[2, 3].item())),
    )

def pred_ras_to_original(pred_np, gt_nib_orig):
    orig_axcodes = aff2axcodes(gt_nib_orig.affine)
    orig_ornt    = axcodes2ornt(orig_axcodes)
    ras_ornt     = axcodes2ornt(("R", "A", "S"))
    transform    = ornt_transform(ras_ornt, orig_ornt)
    return apply_orientation(pred_np, transform).astype(np.uint8)

def compute_metrics(gt, pr):
    gt = gt.astype(bool)
    pr = pr.astype(bool)
    TP = np.logical_and(gt,  pr).sum()
    FP = np.logical_and(~gt, pr).sum()
    FN = np.logical_and(gt, ~pr).sum()
    TN = np.logical_and(~gt, ~pr).sum()
    dice        = (2 * TP) / (2 * TP + FP + FN + EPS)
    iou         = TP / (TP + FP + FN + EPS)
    precision   = TP / (TP + FP + EPS)
    recall      = TP / (TP + FN + EPS)
    specificity = TN / (TN + FP + EPS)
    f1          = (2 * precision * recall) / (precision + recall + EPS)
    return dice, iou, precision, recall, specificity, f1, TP, FP, FN


# ── Case listesi + split ───────────────────────────
def build_cases(images_dir, labels_dir, in_channels):
    label_files = sorted(glob(os.path.join(labels_dir, "*.nii.gz")))
    cases = []
    for label_path in label_files:
        case_id = os.path.basename(label_path).replace(".nii.gz", "")
        if case_id in SKIP_CASES:
            print(f"  ⏭️  Atlandı: {case_id}")
            continue
        img_paths = [
            os.path.join(images_dir, f"{case_id}_{c:04d}.nii.gz")
            for c in range(in_channels)
        ]
        if any(not os.path.exists(p) for p in img_paths):
            print(f"  ⚠️  Eksik dosya, atlandı: {case_id}")
            continue
        image_field = img_paths[0] if in_channels == 1 else img_paths
        cases.append({"case_id": case_id, "image": image_field, "label": label_path})
    return cases

def split_cases(cases, train_size, test_size, seed=42):
    random.seed(seed)
    shuffled = cases.copy()
    random.shuffle(shuffled)
    return shuffled[:train_size], shuffled[train_size:train_size + test_size]


# ── Model yükle ────────────────────────────────────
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
    print(f"  Checkpoint yüklendi: {os.path.basename(checkpoint_path)}")
    return model


# ── Test inference + metrik ────────────────────────
def evaluate(model, test_cases, cfg, pre_transforms, crop_transform, pred_dir):
    model.eval()
    os.makedirs(pred_dir, exist_ok=True)

    dice_l, iou_l, prec_l, rec_l, spec_l, f1_l = [], [], [], [], [], []
    TP_w, FP_w, FN_w = 0, 0, 0
    lesion_total, lesion_detected = 0, 0

    for idx, case in enumerate(test_cases):
        case_id     = case["case_id"]
        gt_nib_orig = nib.load(case["label"])
        gt_np       = (gt_nib_orig.get_fdata() > 0).astype(np.uint8)
        gt_shape    = gt_nib_orig.shape

        print(f"  [{idx+1}/{len(test_cases)}] {case_id}", end="  ")

        try:
            pre_data   = pre_transforms({"image": case["image"]})
            ras_shape  = tuple(pre_data["image"].shape[1:])
            crop_data  = crop_transform(pre_data)
            crop_shape = tuple(crop_data["image"].shape[1:])
            bbox_min   = get_bbox_from_meta(crop_data["image"].meta)
            bbox_max   = (
                bbox_min[0] + crop_shape[0],
                bbox_min[1] + crop_shape[1],
                bbox_min[2] + crop_shape[2],
            )

            adaptive_roi = (
                round32(min(crop_shape[0], ROI_SIZE[0])),
                round32(min(crop_shape[1], ROI_SIZE[1])),
                round32(min(crop_shape[2], ROI_SIZE[2])),
            )
            thin_slice    = crop_shape[2] < ROI_SIZE[2]
            overlap       = 0.0 if thin_slice else 0.5
            inputs_padded = pad_to_roi(
                crop_data["image"].unsqueeze(0).to(DEVICE), adaptive_roi
            )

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
            pred_np = pred_np[:crop_shape[0], :crop_shape[1], :crop_shape[2]]

            pred_ras = np.zeros(ras_shape, dtype=np.uint8)
            pred_ras[
                bbox_min[0]:bbox_max[0],
                bbox_min[1]:bbox_max[1],
                bbox_min[2]:bbox_max[2],
            ] = pred_np

            pred_orig = pred_ras_to_original(pred_ras, gt_nib_orig)
            pred_orig = pred_orig[:gt_shape[0], :gt_shape[1], :gt_shape[2]]

            d, j, p, r, s, f1, tp, fp, fn = compute_metrics(gt_np, pred_orig)
            dice_l.append(d); iou_l.append(j); prec_l.append(p)
            rec_l.append(r);  spec_l.append(s); f1_l.append(f1)
            TP_w += tp; FP_w += fp; FN_w += fn

            if gt_np.sum() > 0:
                lesion_total += 1
                if pred_orig.sum() > 0:
                    lesion_detected += 1

            print(f"Dice={d:.4f}")

            pred_nib = nib.Nifti1Image(pred_orig, affine=gt_nib_orig.affine, header=gt_nib_orig.header)
            pred_nib.header['qform_code'] = 1
            pred_nib.header['sform_code'] = 1
            nib.save(pred_nib, os.path.join(pred_dir, f"{case_id}.nii.gz"))

            del inputs_padded, raw, pred
            torch.cuda.empty_cache()

        except Exception as e:
            torch.cuda.empty_cache()
            print(f"HATA: {e}")

    if not dice_l:
        return None

    vol_dice = (2 * TP_w) / (2 * TP_w + FP_w + FN_w + EPS)
    ldr      = lesion_detected / lesion_total if lesion_total > 0 else 0

    return {
        "Dice_mean":             np.mean(dice_l),
        "Dice_std":              np.std(dice_l),
        "IoU_mean":              np.mean(iou_l),
        "IoU_std":               np.std(iou_l),
        "Precision_mean":        np.mean(prec_l),
        "Precision_std":         np.std(prec_l),
        "Recall_mean":           np.mean(rec_l),
        "Recall_std":            np.std(rec_l),
        "Specificity_mean":      np.mean(spec_l),
        "Specificity_std":       np.std(spec_l),
        "F1_mean":               np.mean(f1_l),
        "F1_std":                np.std(f1_l),
        "Volumetric_Dice":       vol_dice,
        "Lesion_Detection_Rate": ldr,
    }


# ── Main ───────────────────────────────────────────
def main():
    print("=" * 70)
    print(f"SwinUNETR FINE-TUNE — {NUM_EPOCHS} Epoch | LR={LR}")
    print(f"Train: {TRAIN_SIZE} vaka  |  Test: {TEST_SIZE} vaka")
    print(f"Device: {DEVICE}")
    print("=" * 70)

    train_transforms = Compose([
        LoadImaged(keys=["image", "label"]),
        EnsureChannelFirstd(keys=["image", "label"]),
        Orientationd(keys=["image", "label"], axcodes="RAS"),
        EnsureTyped(keys=["image", "label"]),
    ])
    crop_train = CropForegroundd(keys=["image", "label"], source_key="image")
    crop_infer = CropForegroundd(keys=["image"], source_key="image")
    loss_fn    = DiceCELoss(to_onehot_y=True, softmax=True)

    summary_rows = []

    for exp_key, cfg in EXPERIMENTS.items():
        try:
            print(f"\n{'='*70}")
            print(f"DENEY: {exp_key}  |  Best Fold: {cfg['best_fold']}")
            print(f"{'='*70}")

            os.makedirs(cfg["finetune_dir"], exist_ok=True)

            all_cases = build_cases(cfg["images_dir"], cfg["labels_dir"], cfg["in_channels"])
            print(f"Toplam vaka: {len(all_cases)}")

            train_cases, test_cases = split_cases(all_cases, TRAIN_SIZE, TEST_SIZE, RANDOM_SEED)
            print(f"Train: {len(train_cases)}  Test: {len(test_cases)}")
            print(f"Test vakaları: {[c['case_id'] for c in test_cases]}")

            with open(os.path.join(cfg["finetune_dir"], "test_case_ids.txt"), "w") as f:
                f.write("\n".join([c["case_id"] for c in test_cases]))

            ckpt_path = os.path.join(
                cfg["checkpoint_dir"],
                f"{cfg['model_name']}_fold{cfg['best_fold']}_best.pth"
            )
            if not os.path.exists(ckpt_path):
                print(f"  ⚠️  Checkpoint bulunamadı: {ckpt_path}")
                continue

            model     = load_model(ckpt_path, cfg["in_channels"])
            optimizer = AdamW(model.parameters(), lr=LR, weight_decay=1e-5)
            scheduler = CosineAnnealingLR(optimizer, T_max=NUM_EPOCHS)
            normalize = ChannelWiseNormalizeByTagd(keys=["image"], channel_tags=cfg["channel_tags"])

            # ── Fine-tune ──────────────────────────
            print(f"\n  Fine-tune başlıyor ({NUM_EPOCHS} epoch)...")
            best_loss  = float("inf")
            best_state = None

            for epoch in range(NUM_EPOCHS):
                model.train()
                epoch_loss  = 0.0
                valid_count = 0
                random.shuffle(train_cases)

                for case in train_cases:
                    try:
                        pre_data   = train_transforms({"image": case["image"], "label": case["label"]})
                        pre_data   = normalize(pre_data)
                        crop_data  = crop_train(pre_data)
                        crop_shape = tuple(crop_data["image"].shape[1:])

                        H, W, D = crop_shape

                        rh = random.randint(0, max(0, H - ROI_SIZE[0]))
                        rw = random.randint(0, max(0, W - ROI_SIZE[1]))
                        rd = random.randint(0, max(0, D - ROI_SIZE[2]))

                        patch_h = min(H, ROI_SIZE[0])
                        patch_w = min(W, ROI_SIZE[1])
                        patch_d = min(D, ROI_SIZE[2])

                        img_np = crop_data["image"].numpy()
                        lbl_np = crop_data["label"].numpy()

                        img_patch = img_np[:, rh:rh+patch_h, rw:rw+patch_w, rd:rd+patch_d]
                        lbl_patch = lbl_np[:, rh:rh+patch_h, rw:rw+patch_w, rd:rd+patch_d]

                        target = (round32(patch_h), round32(patch_w), round32(patch_d))
                        inputs = pad_to_roi(
                            torch.from_numpy(img_patch).unsqueeze(0).to(DEVICE), target
                        )
                        labels = pad_to_roi(
                            torch.from_numpy(lbl_patch).unsqueeze(0).to(DEVICE), target
                        )

                        optimizer.zero_grad()
                        outputs = model(inputs)
                        outputs = outputs[:, :, :patch_h, :patch_w, :patch_d]
                        labels  = labels[:, :, :patch_h, :patch_w, :patch_d]

                        loss = loss_fn(outputs, labels.long())
                        loss.backward()
                        optimizer.step()

                        epoch_loss  += loss.item()
                        valid_count += 1

                        del inputs, labels, outputs
                        torch.cuda.empty_cache()

                    except Exception as e:
                        torch.cuda.empty_cache()
                        print(f"    ⚠️  {case['case_id']}: {e}")

                scheduler.step()
                avg_loss = epoch_loss / max(valid_count, 1)
                print(f"    Epoch [{epoch+1:3d}/{NUM_EPOCHS}]  Loss: {avg_loss:.4f}  ({valid_count}/{len(train_cases)} vaka)")

                if avg_loss < best_loss and valid_count > 0:
                    best_loss  = avg_loss
                    best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}

            ft_best = os.path.join(cfg["finetune_dir"], f"{cfg['model_name']}_finetuned_best.pth")
            ft_last = os.path.join(cfg["finetune_dir"], f"{cfg['model_name']}_finetuned_last.pth")
            if best_state is not None:
                torch.save({"model_state_dict": best_state}, ft_best)
                print(f"\n  ✅ Best model kaydedildi (loss={best_loss:.4f}): {ft_best}")
            torch.save({"model_state_dict": model.state_dict()}, ft_last)
            print(f"  ✅ Last model kaydedildi: {ft_last}")

            # ── Test ───────────────────────────────
            print(f"\n  Test başlıyor ({len(test_cases)} vaka)...")
            if best_state is not None:
                model.load_state_dict(best_state)

            test_pre = Compose([
                LoadImaged(keys=["image"]),
                EnsureChannelFirstd(keys=["image"]),
                Orientationd(keys=["image"], axcodes="RAS"),
                ChannelWiseNormalizeByTagd(keys=["image"], channel_tags=cfg["channel_tags"]),
                EnsureTyped(keys=["image"]),
            ])

            pred_dir = os.path.join(cfg["finetune_dir"], "pred_test")
            metrics  = evaluate(model, test_cases, cfg, test_pre, crop_infer, pred_dir)

            if metrics:
                print(f"\n  Test Sonuçları:")
                print(f"  Mean Dice : {metrics['Dice_mean']:.4f} ± {metrics['Dice_std']:.4f}")
                print(f"  Mean IoU  : {metrics['IoU_mean']:.4f}")
                print(f"  LDR       : {metrics['Lesion_Detection_Rate']:.4f}")

                summary_rows.append({"Experiment": exp_key, **metrics})

                out_xlsx = os.path.join(cfg["finetune_dir"], f"{cfg['model_name']}_finetuned_test_metrics.xlsx")
                metrics_df = pandas_lib.DataFrame([metrics])
                metrics_df.to_excel(out_xlsx, index=False)
                print(f"  Excel: {out_xlsx}")

        except Exception as e:
            print(f"\n  ❌ {exp_key} deneyinde beklenmedik hata: {e}")
            import traceback
            traceback.print_exc()
            continue

    if summary_rows:
        summary_df  = pandas_lib.DataFrame(summary_rows)
        summary_out = os.path.join(EXTERNAL_BASE, "swin_finetuned_all_summary.xlsx")
        summary_df.to_excel(summary_out, index=False)
        print(f"\n{'='*70}")
        print(f"✅ Genel özet: {summary_out}")
        print(summary_df[["Experiment", "Dice_mean", "IoU_mean", "Lesion_Detection_Rate"]].to_string(index=False))
        print("=" * 70)


if __name__ == "__main__":
    main()
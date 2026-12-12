import os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from paths import *  # edit paths.py or set environment variables to point to your data
import os
import json
import nibabel as nib
import numpy as np
import pandas as pd

# ================= PATHLER =================
SPLITS_PATH = os.path.join(NNUNET_PREPROCESSED, 'Dataset002_ISLES_DWI', 'splits_final.json')
GT_DIR = os.path.join(NNUNET_RAW, 'Dataset002_ISLES_DWI', 'labelsTr')
PRED_BASE = os.path.join(NNUNET_PREDICTIONS, 'DWI_ONLY')
OUT_XLSX = os.path.join(NNUNET_PREDICTIONS, 'DWI_ONLY', 'nnunet_fold_metrics.xlsx')
# ===========================================

EPS = 1e-8
NUM_FOLDS = 5

def compute_metrics(gt, pr):
    gt = gt.astype(bool)
    pr = pr.astype(bool)

    TP = np.logical_and(gt, pr).sum()
    FP = np.logical_and(~gt, pr).sum()
    FN = np.logical_and(gt, ~pr).sum()
    TN = np.logical_and(~gt, ~pr).sum()

    dice = (2*TP) / (2*TP + FP + FN + EPS)
    iou = TP / (TP + FP + FN + EPS)
    precision = TP / (TP + FP + EPS)
    recall = TP / (TP + FN + EPS)
    specificity = TN / (TN + FP + EPS)
    f1 = (2 * precision * recall) / (precision + recall + EPS)

    return dice, iou, precision, recall, specificity, f1, TP, FP, FN

# splitleri oku
with open(SPLITS_PATH, "r") as f:
    splits = json.load(f)

rows = []

for fold in range(NUM_FOLDS):
    val_cases = splits[fold]["val"]
    pred_dir = os.path.join(PRED_BASE, f"pred_fold{fold}")

    dice_l, iou_l, prec_l, rec_l, spec_l, f1_l = [], [], [], [], [], []
    TP_w, FP_w, FN_w = 0, 0, 0
    lesion_total, lesion_detected = 0, 0

    for case in val_cases:
        gt_path = os.path.join(GT_DIR, f"{case}.nii.gz")
        pr_path = os.path.join(pred_dir, f"{case}.nii.gz")

        if not (os.path.exists(gt_path) and os.path.exists(pr_path)):
            continue

        gt = nib.load(gt_path).get_fdata() > 0
        pr = nib.load(pr_path).get_fdata() > 0

        d, j, p, r, s, f1, tp, fp, fn = compute_metrics(gt, pr)

        dice_l.append(d)
        iou_l.append(j)
        prec_l.append(p)
        rec_l.append(r)
        spec_l.append(s)
        f1_l.append(f1)

        TP_w += tp
        FP_w += fp
        FN_w += fn

        if gt.sum() > 0:
            lesion_total += 1
            if pr.sum() > 0:
                lesion_detected += 1

    vol_dice = (2 * TP_w) / (2 * TP_w + FP_w + FN_w + EPS)
    ldr = lesion_detected / lesion_total if lesion_total > 0 else 0

    rows.append({
        "Fold": fold,
        "Dice_mean": np.mean(dice_l),
        "Dice_std": np.std(dice_l),
        "IoU_mean": np.mean(iou_l),
        "IoU_std": np.std(iou_l),
        "Precision_mean": np.mean(prec_l),
        "Precision_std": np.std(prec_l),
        "Recall_mean": np.mean(rec_l),
        "Recall_std": np.std(rec_l),
        "Specificity_mean": np.mean(spec_l),
        "Specificity_std": np.std(spec_l),
        "F1_mean": np.mean(f1_l),
        "F1_std": np.std(f1_l),
        "Volumetric_Dice": vol_dice,
        "Lesion_Detection_Rate": ldr
    })

df = pd.DataFrame(rows)

# Mean ± Std satırları
mean_row = {"Fold": "Mean"}
std_row = {"Fold": "Std"}

for col in df.columns[1:]:
    mean_row[col] = df[col].mean()
    std_row[col] = df[col].std()

df = pd.concat([df, pd.DataFrame([mean_row, std_row])], ignore_index=True)

# Excel'e yaz
df.to_excel(OUT_XLSX, index=False)

print(f"✅ Excel dosyası oluşturuldu: {OUT_XLSX}")

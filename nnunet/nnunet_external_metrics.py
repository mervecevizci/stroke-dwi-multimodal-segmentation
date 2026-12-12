import os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from paths import *  # edit paths.py or set environment variables to point to your data
import os
import nibabel as nib
import numpy as np
import pandas as pandas_lib
from nibabel.processing import resample_from_to

# ===================== PATHLER =====================
EXPERIMENTS = {
    "dwi": {
        "pred_dir":   os.path.join(PROJECT_ROOT, 'external_results_nnunet_dwi_finetuned', 'pred'),
        "labels_dir": os.path.join(NNUNET_RAW, 'Dataset006_EXTERNAL_DWI', 'labelsTs'),
        "out_xlsx":   os.path.join(PROJECT_ROOT, 'external_results_nnunet_dwi_finetuned', 'nnunet_dwi_finetuned_metrics.xlsx'),
    },
    "dwi_adc": {
        "pred_dir":   os.path.join(PROJECT_ROOT, 'external_results_nnunet_dwi_adc_finetuned', 'pred'),
        "labels_dir": os.path.join(NNUNET_RAW, 'Dataset007_EXTERNAL_DWI_ADC', 'labelsTs'),
        "out_xlsx":   os.path.join(PROJECT_ROOT, 'external_results_nnunet_dwi_adc_finetuned', 'nnunet_dwi_adc_finetuned_metrics.xlsx'),
    },
    "dwi_adc_edge": {
        "pred_dir":   os.path.join(PROJECT_ROOT, 'external_results_nnunet_dwi_adc_edge_finetuned', 'pred'),
        "labels_dir": os.path.join(NNUNET_RAW, 'Dataset008_EXTERNAL_DWI_ADC_EDGE', 'labelsTs'),
        "out_xlsx":   os.path.join(PROJECT_ROOT, 'external_results_nnunet_dwi_adc_edge_finetuned', 'nnunet_dwi_adc_edge_finetuned_metrics.xlsx'),
    },
    "dwi_adc_prior": {
        "pred_dir":   os.path.join(PROJECT_ROOT, 'external_results_nnunet_dwi_adc_prior_finetuned', 'pred'),
        "labels_dir": os.path.join(NNUNET_RAW, 'Dataset009_EXTERNAL_DWI_ADC_PRIOR', 'labelsTs'),
        "out_xlsx":   os.path.join(PROJECT_ROOT, 'external_results_nnunet_dwi_adc_prior_finetuned', 'nnunet_dwi_adc_prior_finetuned_metrics.xlsx'),
    },
    "dwi_adc_edge_prior": {
        "pred_dir":   os.path.join(PROJECT_ROOT, 'external_results_nnunet_dwi_adc_edge_prior_finetuned', 'pred'),
        "labels_dir": os.path.join(NNUNET_RAW, 'Dataset010_EXTERNAL_DWI_ADC_EDGE_PRIOR', 'labelsTs'),
        "out_xlsx":   os.path.join(PROJECT_ROOT, 'external_results_nnunet_dwi_adc_edge_prior_finetuned', 'nnunet_dwi_adc_edge_prior_finetuned_metrics.xlsx'),
    },
}

EPS = 1e-8
# ===================================================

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

def load_pred_resampled_to_gt(pr_path, gt_nib):
    pr_nib = nib.load(pr_path)
    if pr_nib.shape == gt_nib.shape and np.allclose(pr_nib.affine, gt_nib.affine, atol=1e-3):
        return (pr_nib.get_fdata() > 0).astype(bool)
    pr_resampled = resample_from_to(pr_nib, gt_nib, order=0)
    return (pr_resampled.get_fdata() > 0).astype(bool)

def evaluate_experiment(exp_key, cfg):
    print(f"\n{'='*60}")
    print(f"DENEY: {exp_key}")
    print(f"{'='*60}")

    pred_dir   = cfg["pred_dir"]
    labels_dir = cfg["labels_dir"]

    if not os.path.isdir(pred_dir):
        print(f"⚠️  Pred dizini bulunamadı: {pred_dir}")
        return None

    case_ids = sorted([
        f.replace(".nii.gz", "")
        for f in os.listdir(labels_dir)
        if f.endswith(".nii.gz")
    ])
    print(f"Test vaka sayısı: {len(case_ids)}")

    dice_l, iou_l, prec_l, rec_l, spec_l, f1_l = [], [], [], [], [], []
    TP_w, FP_w, FN_w = 0, 0, 0
    lesion_total, lesion_detected = 0, 0
    skipped = 0

    for case_id in case_ids:
        gt_path = os.path.join(labels_dir, f"{case_id}.nii.gz")
        pr_path = os.path.join(pred_dir,   f"{case_id}.nii.gz")

        if not os.path.exists(gt_path):
            print(f"  ⚠️  GT bulunamadı: {case_id}")
            skipped += 1
            continue
        if not os.path.exists(pr_path):
            print(f"  ⚠️  Pred bulunamadı: {case_id}")
            skipped += 1
            continue

        gt_nib = nib.load(gt_path)
        gt     = (gt_nib.get_fdata() > 0).astype(bool)

        try:
            pr = load_pred_resampled_to_gt(pr_path, gt_nib)
        except Exception as e:
            print(f"  ❌ {case_id}: {e}")
            skipped += 1
            continue

        d, j, p, r, s, f1, tp, fp, fn = compute_metrics(gt, pr)
        dice_l.append(d); iou_l.append(j); prec_l.append(p)
        rec_l.append(r);  spec_l.append(s); f1_l.append(f1)
        TP_w += tp; FP_w += fp; FN_w += fn

        if gt.sum() > 0:
            lesion_total += 1
            if pr.sum() > 0:
                lesion_detected += 1

        print(f"  {case_id}  Dice={d:.4f}")

    if not dice_l:
        print("⚠️  Hiç vaka işlenemedi!")
        return None

    vol_dice = (2 * TP_w) / (2 * TP_w + FP_w + FN_w + EPS)
    ldr      = lesion_detected / lesion_total if lesion_total > 0 else 0

    metrics = {
        "Experiment":            exp_key,
        "N_cases":               len(dice_l),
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

    print(f"\n  Mean Dice : {metrics['Dice_mean']:.4f} ± {metrics['Dice_std']:.4f}")
    print(f"  Mean IoU  : {metrics['IoU_mean']:.4f}")
    print(f"  LDR       : {metrics['Lesion_Detection_Rate']:.4f}")
    print(f"  Skipped   : {skipped}")

    os.makedirs(os.path.dirname(cfg["out_xlsx"]), exist_ok=True)
    metrics_df = pandas_lib.DataFrame([metrics])
    metrics_df.to_excel(cfg["out_xlsx"], index=False)
    print(f"  ✅ Excel: {cfg['out_xlsx']}")

    return metrics


def main():
    print("=" * 60)
    print("nnUNet FINE-TUNE — METRİK HESAPLAMA")
    print("=" * 60)

    summary_rows = []
    for exp_key, cfg in EXPERIMENTS.items():
        result = evaluate_experiment(exp_key, cfg)
        if result:
            summary_rows.append(result)

    if summary_rows:
        summary_df  = pandas_lib.DataFrame(summary_rows)
        summary_out = os.path.join(PROJECT_ROOT, 'nnunet_finetuned_all_summary.xlsx')
        summary_df.to_excel(summary_out, index=False)
        print(f"\n{'='*60}")
        print(f"✅ Genel özet: {summary_out}")
        print(summary_df[["Experiment", "Dice_mean", "IoU_mean", "Lesion_Detection_Rate"]].to_string(index=False))
        print("=" * 60)


if __name__ == "__main__":
    main()
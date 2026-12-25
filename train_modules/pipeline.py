import os, json, gc, torch
import torch.nn as nn
import torch.optim as optim
from torch.optim.lr_scheduler import LinearLR, CosineAnnealingLR, SequentialLR

from train_modules.configs import CONFIG
from train_modules.utils import safe_atomic_save
from train_modules.trainer import train_one_epoch, evaluate
from train_modules.loss import compute_class_weights, build_loss_criterion
from architectures.DWTMamba import DWTMamba
from fine_tuning.peft_wrapper import apply_peft, CONV_TARGET_MODULES

def build_optimizer_and_scheduler(model, effective_lr, weight_decay, warmup_epochs, max_epochs, lr_conv_ratio=0.1, from_scratch=False):
    if from_scratch:
        all_params = [p for p in model.parameters() if p.requires_grad]
        all_count = sum(p.numel() for p in all_params)
        optimizer_grouped_parameters = [
            {
                "params": all_params,
                "lr": effective_lr,
                "weight_decay": weight_decay,
                "name": "all_from_scratch",
            }
        ]
        optimizer = optim.AdamW(optimizer_grouped_parameters, eps=1e-6)
        print("⚙️ [From Scratch AdamW Optimizer Setup]")
        print(
            " 🎯 Total Parameter Dilatih (Optimized):"
            f" {all_count:,} params across 1 uniform group"
        )
        print(
            f" └─ 1. All Parameters (From Scratch)    : {len(all_params):>3d} tensors |"
            f" {all_count:>10,} params | LR: {effective_lr:.6f} (1.00x)"
        )
        scheduler_warmup = LinearLR(optimizer, start_factor=0.1, end_factor=1.0, total_iters=warmup_epochs)
        scheduler_decay = CosineAnnealingLR(optimizer, T_max=max_epochs - warmup_epochs, eta_min=effective_lr * 0.01)
        scheduler = SequentialLR(optimizer, schedulers=[scheduler_warmup, scheduler_decay], milestones=[warmup_epochs])
        return optimizer, scheduler, []

    conv_params = []
    dora_magnitude_params = []
    peft_params = []

    for name, param in model.named_parameters():
        if param.requires_grad:
            if "lora_magnitude_vector" in name:
                dora_magnitude_params.append(param)
            elif any(k in name for k in CONV_TARGET_MODULES):
                conv_params.append(param)
            else:
                peft_params.append(param)

    conv_lr = effective_lr * lr_conv_ratio

    optimizer_grouped_parameters = [
        {'params': conv_params, 'lr': conv_lr, 'weight_decay': weight_decay},
        {'params': peft_params, 'lr': effective_lr, 'weight_decay': weight_decay},
        {'params': dora_magnitude_params, 'lr': effective_lr, 'weight_decay': 0.0} # Proteksi DoRA WD=0
    ]

    optimizer = optim.AdamW(optimizer_grouped_parameters, eps=1e-6)

    print(f"⚙️ [Optimizer Grouping Aktif]")
    print(f"   └─ Conv Layers ({lr_conv_ratio}x LR) : {len(conv_params)} tensor params | LR: {effective_lr * lr_conv_ratio:.6f}")
    print(f"   └─ PEFT/Head   (1.0x LR) : {len(peft_params)} tensor params | LR: {effective_lr:.6f}")
    print(f"   └─ DoRA Mag    (WD=0.0)  : {len(dora_magnitude_params)} tensor params | LR: {effective_lr:.6f}")

    scheduler_warmup = LinearLR(optimizer, start_factor=0.1, end_factor=1.0, total_iters=warmup_epochs)
    scheduler_decay = CosineAnnealingLR(optimizer, T_max=max_epochs - warmup_epochs, eta_min=effective_lr * 0.01)
    scheduler = SequentialLR(optimizer, schedulers=[scheduler_warmup, scheduler_decay], milestones=[warmup_epochs])

    return optimizer, scheduler, dora_magnitude_params

def evaluate_best_checkpoints(
    model,  # 💡 Terima instance model yang sudah ada dari train.py
    logger,
    device,
    criterion,
    class_counts,
    class_weights,
    best_mcc_epoch,
    best_loss_epoch,
    best_val_mcc,
    best_val_loss,
    path_best_val_mcc,
    path_best_val_loss,
    train_eval_loader,
    val_loader,
    test_loader,
    gpu_eval_transform,
):
    print(
        "\n🧪 Mengevaluasi Performance (Train, Val, Test Set) untuk Kedua Model"
        " Terbaik..."
    )

    def wrap_eval_results(eval_tuple):
        if eval_tuple is None or eval_tuple[0] is None:
            return None, None
        metrics_dict, cm = logger.compute_metrics(*eval_tuple)
        res_dict = {
            "confusion_matrix": cm.tolist() if hasattr(cm, "tolist") else cm,
            "global_metrics": metrics_dict["global_metrics"],
            "per_class_metrics": metrics_dict["per_class_metrics"],
        }
        return res_dict, cm

    def eval_single_checkpoint(ckpt_path, desc_tag):
        if not os.path.exists(ckpt_path):
            print(f"⚠️ Checkpoint tidak ditemukan: {ckpt_path}")
            return None, None, None, None, None

        print(f"  --> Evaluasi Model '{desc_tag}'...")
        gc.collect()
        torch.cuda.empty_cache()

        checkpoint = torch.load(ckpt_path, map_location=device)
        if isinstance(checkpoint, dict) and "model_state" in checkpoint:
            model_state = checkpoint["model_state"]
            ckpt_weights = checkpoint.get("class_weights", None)
        else:
            model_state = checkpoint
        ckpt_weights = None

        model.load_state_dict(model_state)

        if ckpt_weights is not None:
            if hasattr(criterion, "weight"):
                setattr(criterion, "weight", ckpt_weights.to(device))
            elif hasattr(criterion, "loss_fn") and hasattr(getattr(criterion, "loss_fn"), "weight"):
                setattr(criterion.loss_fn, "weight", ckpt_weights.to(device))

        model.eval()

        with torch.no_grad():
            tr_eval = evaluate(model, train_eval_loader, criterion, device, 
                               gpu_eval_transform, desc=f"Eval Train ({desc_tag})")
            va_eval = evaluate(model, val_loader, criterion, device, 
                               gpu_eval_transform,desc=f"Eval Val ({desc_tag})",)
            te_eval = None
            if test_loader is not None:
                te_eval = evaluate(model, test_loader, criterion, device, 
                                   gpu_eval_transform, desc=f"Testing ({desc_tag})",)
                
        def extract_raw_tuple(res):
            if res is None:
                return None
            return res[2] if len(res) == 3 else res

        tr_raw = extract_raw_tuple(tr_eval)
        va_raw = extract_raw_tuple(va_eval)
        te_raw = extract_raw_tuple(te_eval)

        tr_res, _ = wrap_eval_results(tr_raw)
        va_res, _ = wrap_eval_results(va_raw)
        te_res, cm_te = wrap_eval_results(te_raw)

        del tr_raw, va_raw, tr_eval, va_eval, checkpoint, model_state
        gc.collect()

        return tr_res, va_res, te_res, cm_te, te_raw

    same_best_epoch = best_mcc_epoch == best_loss_epoch

    tr_mcc_res, va_mcc_res, te_mcc_res, cm_mcc, te_raw_mcc = (
        eval_single_checkpoint(
            path_best_val_mcc, f"Best MCC (Ep {best_mcc_epoch})"
        )
    )

    # Paksa pembersihan RAM sebelum masuk checkpoint 2
    gc.collect()
    torch.cuda.empty_cache()

    # Evaluasi Checkpoint 2 (Best Val Loss)
    if same_best_epoch:
        print(
            "💡 Epoch terbaik MCC dan Loss sama! Menggunakan hasil evaluasi yang"
            " sama."
        )
        tr_loss_res, va_loss_res, te_loss_res, cm_loss, te_raw_loss = (
            tr_mcc_res,
            va_mcc_res,
            te_mcc_res,
            cm_mcc,
            te_raw_mcc,
        )
    else:
        tr_loss_res, va_loss_res, te_loss_res, cm_loss, te_raw_loss = (
            eval_single_checkpoint(
                path_best_val_loss, f"Best Loss (Ep {best_loss_epoch})"
            )
        )

    logger.export_csv()
    if te_raw_mcc is not None:
        logger.plot_learning_curves(
            test_eval=te_raw_mcc, filename="training_dashboard.png"
        )

    summary_json_path = os.path.join(logger.save_dir, "best_model_metrics.json")
    with open(summary_json_path, "w", encoding="utf-8") as f:
        json.dump(
            {
                "dataset_info": {
                    "num_classes": CONFIG["num_classes"],
                    "class_labels": (
                        logger.class_names
                        if hasattr(logger, "class_names")
                        else ["Normal", "Ischemia", "Bleeding"]
                    ),
                    "train_class_counts": class_counts.tolist(),
                    "initial_class_weights": class_weights.cpu().tolist(),
                },
                "hyperparameters": (
                    logger.hparams if hasattr(logger, "hparams") else CONFIG
                ),
                "model_by_val_mcc": {
                    "criterion": "best_val_mcc",
                    "best_epoch": best_mcc_epoch,
                    "best_metric_value": best_val_mcc,
                    "train_results": tr_mcc_res,
                    "val_results": va_mcc_res,
                    "test_results": te_mcc_res,
                },
                "model_by_val_loss": {
                    "criterion": "best_val_loss",
                    "best_epoch": best_loss_epoch,
                    "best_metric_value": best_val_loss,
                    "train_results": tr_loss_res,
                    "val_results": va_loss_res,
                    "test_results": te_loss_res,
                },
            },
            f,
            indent=4,
        )

    if cm_mcc is not None:
        logger.plot_confusion_matrix(
            cm_mcc, filename="test_confusion_matrix_by_mcc.png"
        )
    if cm_loss is not None:
        logger.plot_confusion_matrix(
            cm_loss, filename="test_confusion_matrix_by_loss.png"
        )

    print(
        f"✨ Eksperimen Selesai! Seluruh metrik disimpan di: {summary_json_path}"
    )

def run_training_pipeline(model, raw_model, loaders, transforms, amp_params, logger, device, train_eval_loader):
    train_loader, val_loader, test_loader = loaders
    gpu_train_transform, gpu_eval_transform = transforms
    amp_dtype, use_bf16, scaler = amp_params

    class_weights, class_counts = compute_class_weights(
        train_loader=train_loader,
        num_classes=CONFIG["num_classes"],
        device=device,
        use_class_weights=CONFIG["use_class_weights"],
        weight_mode=CONFIG["weight_mode"],
        beta=CONFIG["weight_beta"],
        delta=CONFIG["weight_delta"],
        per_class_mcc=None,
        per_class_acc=None,
        class_counts=None
    )
    original_weights = class_weights.clone()
    criterion = build_loss_criterion(CONFIG, class_weights=class_weights)

    from_scratch = bool(CONFIG.get("from_scratch", False))
    optimizer, scheduler, dora_magnitude_params = build_optimizer_and_scheduler(
        model, CONFIG["effective_lr"], CONFIG["weight_decay"], CONFIG["warmup_epochs"],
        CONFIG["max_epochs"], CONFIG["lr_conv_ratio"], from_scratch=from_scratch
    )

    start_epoch, best_val_mcc, best_val_loss = 1, -1.0, float("inf")
    best_mcc_epoch, best_loss_epoch, patience_counter = -1, -1, 0

    checkpoint_path = os.path.join(logger.save_dir, "last_checkpoint.pth")
    path_best_val_mcc = os.path.join(logger.save_dir, "best_model_val_mcc.pth")
    path_best_val_loss = os.path.join(logger.save_dir, "best_model_val_loss.pth")

    # 4. Auto-Resume Logic
    if os.path.exists(checkpoint_path):
        print(f"🔄 Checkpoint terputus ditemukan! Memuat state dari: {checkpoint_path}")
        checkpoint = torch.load(checkpoint_path, map_location=device)
        raw_model.load_state_dict(checkpoint["model_state"])
        optimizer.load_state_dict(checkpoint["optimizer_state"])
        if "scheduler_state" in checkpoint:
            scheduler.load_state_dict(checkpoint["scheduler_state"])
        if scaler and checkpoint.get("scaler_state"):
            scaler.load_state_dict(checkpoint["scaler_state"])
        if (
            "class_weights" in checkpoint
            and checkpoint["class_weights"] is not None
        ):
            class_weights = checkpoint["class_weights"].to(device)
            if hasattr(criterion, "weight"):
                setattr(criterion, "weight", class_weights)
            elif hasattr(criterion, "loss_fn") and hasattr(
                getattr(criterion, "loss_fn"), "weight"
            ):
                setattr(criterion.loss_fn, "weight", class_weights)
        
        start_epoch = checkpoint["epoch"] + 1
        best_val_mcc = checkpoint.get("best_val_mcc", -1.0)
        best_val_loss = checkpoint.get("best_val_loss", float("inf"))
        best_mcc_epoch = checkpoint.get("best_mcc_epoch", -1)
        best_loss_epoch = checkpoint.get("best_loss_epoch", -1)
        patience_counter = checkpoint.get("patience_counter", 0)
        logger.load_history_from_csv()
        print(f"✅ Auto-resume sukses! Melanjutkan dari Epoch {start_epoch}")

    # 5. Training Loop Utama
    try:
        run_title = "DWT-Mamba (From Scratch)" if from_scratch else "DWT-Mamba"
        print(f"🔥 Memulai Pelatihan Aktif {run_title}...")
        for epoch in range(start_epoch, CONFIG["max_epochs"] + 1):
            train_loss, train_acc = train_one_epoch(
                model, train_loader, criterion, optimizer, device, 
                gpu_train_transform, amp_dtype, use_bf16, scaler, 
                dora_magnitude_params, accumulation_steps=CONFIG["accumulation_steps"]
            )
            val_loss, val_acc, val_eval = evaluate(model, val_loader, criterion, device, gpu_eval_transform, desc="Validation")

            scheduler.step()
            val_metrics, _ = logger.compute_metrics(*val_eval)
            val_f1, val_mcc = val_metrics["global_metrics"]["f1_score_macro"], val_metrics["global_metrics"]["mcc"]
            current_lr = (
                optimizer.param_groups[0]['lr']
                if (from_scratch or len(optimizer.param_groups) < 2)
                else optimizer.param_groups[1]['lr']
            )
            
            # ... pengambilan checkpoint dan mekanisme early stopping di bawahnya
            if (CONFIG["use_class_weights"]
                and CONFIG["weight_mode"] in ["d-b-mcc", "d-b-acc"]
                and "per_class_metrics" in val_metrics
            ):
                # 🌟 Pilih key metrik: 'mcc' atau 'recall' langsung dari logger yang sudah ada
                metric_key = "mcc" if CONFIG["weight_mode"] == "d-b-mcc" else "recall"

                # Ambil sinyal feedback per-kelas dari dictionary logger
                per_class_signal_list = [
                    val_metrics["per_class_metrics"][logger.class_names[cls_idx]][metric_key]
                    for cls_idx in range(CONFIG["num_classes"])
                ]

                # Hitung vektor bobot baru untuk Epoch berikutnya
                class_weights, _ = compute_class_weights(
                    train_loader=train_loader,
                    num_classes=CONFIG["num_classes"],
                    device=device,
                    use_class_weights=True,
                    weight_mode=CONFIG["weight_mode"],
                    beta=CONFIG["weight_beta"],
                    delta=CONFIG["weight_delta"],
                    per_class_mcc=per_class_signal_list if CONFIG["weight_mode"] == "d-b-mcc" else None,
                    per_class_acc=per_class_signal_list if CONFIG["weight_mode"] == "d-b-acc" else None,
                    class_counts=class_counts,  # Fast caching
                )
                # Perbarui bobot pada Loss Criterion
                if hasattr(criterion, "weight"):
                    setattr(criterion, "weight", class_weights)
                elif hasattr(criterion, "loss_fn") and hasattr(
                    getattr(criterion, "loss_fn"), "weight"
                ):
                    setattr(criterion.loss_fn, "weight", class_weights)

            is_mcc_improved = val_mcc > (best_val_mcc + CONFIG["early_stop_delta"])
            is_loss_improved = val_loss < (best_val_loss - CONFIG["early_stop_delta"])

            status_notes = []
            if is_mcc_improved:
                best_val_mcc, best_mcc_epoch = val_mcc, epoch
                safe_atomic_save({
                    "model_state": raw_model.state_dict(),
                    "class_weights": class_weights,
                }, path_best_val_mcc)
                status_notes.append(f"🎯 Best Val MCC Saved ({val_mcc:.4f})")

            if is_loss_improved:
                best_val_loss, best_loss_epoch = val_loss, epoch
                safe_atomic_save(
                    {
                        "model_state": raw_model.state_dict(),
                        "class_weights": class_weights,
                    },
                    path_best_val_loss,
                )
                status_notes.append(f"📉 Best Val Loss Saved ({val_loss:.4f})")

            if is_mcc_improved or is_loss_improved:
                patience_counter = 0
                status_msg = "  --> " + " | ".join(status_notes)
            else:
                patience_counter += 1
                status_msg = f"  --> ⏳ Patience: [{patience_counter}/{CONFIG['early_stop_patience']}]"

            cw_to_log = (
                class_weights
                if (
                    CONFIG["use_class_weights"]
                    and CONFIG["weight_mode"] in ["d-b-mcc", "d-b-acc"]
                )
                else None
            )

            logger.log_epoch(epoch, train_loss, val_loss, train_acc, val_acc, val_f1, val_mcc, current_lr, patience_counter, class_weights=cw_to_log)
            logger.export_csv()

            print(f"Epoch [{epoch:03d}/{CONFIG['max_epochs']}] | LR: {current_lr:.6f} | "
                  f"Train Loss: {train_loss:.4f} - Acc: {train_acc:.4f} | "
                  f"Val Loss: {val_loss:.4f} - Acc: {val_acc:.4f} - F1: {val_f1:.4f} - MCC: {val_mcc:.4f}{status_msg}")

            safe_atomic_save({
                "epoch": epoch, "model_state": raw_model.state_dict(),
                "optimizer_state": optimizer.state_dict(), "scheduler_state": scheduler.state_dict(),
                "scaler_state": scaler.state_dict() if scaler else None, "class_weights": class_weights,
                "best_val_mcc": best_val_mcc, "best_val_loss": best_val_loss,
                "best_mcc_epoch": best_mcc_epoch, "best_loss_epoch": best_loss_epoch,
                "patience_counter": patience_counter,
            }, checkpoint_path)

            if patience_counter >= CONFIG["early_stop_patience"]:
                print(f"\n🛑 Early stopping dipicu pada epoch {epoch}.")
                break

    except KeyboardInterrupt:
        print("\n⚠️ Pelatihan dihentikan secara manual (Ctrl + C)!")
        logger.log_error("Pelatihan dihentikan paksa oleh user (KeyboardInterrupt).", context="USER_INTERRUPT")
        logger.export_csv()
        logger.plot_learning_curves()
        return

    except Exception as e:
        print(f"\n🚨 Pelatihan mengalami crash/error: {e}")
        logger.log_error(e, context="TRAINING_CRASH")
        logger.export_csv()
        logger.plot_learning_curves()
        raise e
    
    gc.collect()
    torch.cuda.empty_cache()

    # 6. Eksekusi Evaluasi Akhir
    evaluate_best_checkpoints(
        model, logger, device, criterion, class_counts, original_weights,
        best_mcc_epoch, best_loss_epoch, best_val_mcc, best_val_loss,
        path_best_val_mcc, path_best_val_loss,
        train_eval_loader, val_loader, test_loader, gpu_eval_transform
    )   
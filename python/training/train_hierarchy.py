import os
import sys
import argparse
import time
import json

# Ensure Zero2CAD root and python/ dir are in sys.path
py_root = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
project_root = os.path.abspath(os.path.join(py_root, ".."))
for _p in (project_root, py_root):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import torch
from torch.utils.data import DataLoader

from training.dataset_hierarchy import CADHierarchyDataset, OnTheFlyTriangleDataset
from training.model_hierarchy import CADHierarchyCorrespondenceModel
from training.loss_hierarchy import SymmetryAwareInfoNCELoss, TriangleAwareTopologyLoss, compute_matching_recall

def parse_args():
    parser = argparse.ArgumentParser(description="Train CAD-Aware Hierarchical Correspondence Model")
    parser.add_argument("--cad-name", type=str, default="TABLE-DEMO", help="CAD model name")
    parser.add_argument("--dataset-dir", type=str, default="", help="Path to dataset directory")
    parser.add_argument("--cad-dir", type=str, default="", help="Path to CAD data directory")
    parser.add_argument("--epochs", type=int, default=25, help="Number of epochs")
    parser.add_argument("--batch-size", type=int, default=8, help="Batch size")
    parser.add_argument("--lr", type=float, default=1e-3, help="Learning rate")
    parser.add_argument("--weight-decay", type=float, default=1e-4, help="Weight decay")
    parser.add_argument("--num-cad-samples", type=int, default=512, help="Number of CAD key primitives")
    parser.add_argument("--num-obs-samples", type=int, default=1024, help="Number of observation points")
    parser.add_argument("--descriptor-dim", type=int, default=128, help="Descriptor dimensionality")
    parser.add_argument("--temperature", type=float, default=0.07, help="InfoNCE temperature")
    parser.add_argument("--checkpoint-dir", type=str, default="", help="Output checkpoint directory")
    parser.add_argument("--reset-data", action="store_true", help="Reset existing checkpoint")
    parser.add_argument("--on-the-fly", action="store_true",
                        help="Sinh mẫu trực tiếp trên lưới tam giác trong RAM (0 MB ổ cứng)")
    parser.add_argument("--samples-per-epoch", type=int, default=2400,
                        help="Số góc nhìn sinh mới mỗi epoch ở chế độ --on-the-fly")
    return parser.parse_args()

def main():
    args = parse_args()
    py_root = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
    project_root = os.path.abspath(os.path.join(py_root, ".."))

    if not args.dataset_dir:
        args.dataset_dir = os.path.join(project_root, "dataset", args.cad_name)
    if not args.cad_dir:
        args.cad_dir = os.path.join(project_root, "CAD_DATA")
    if os.path.isdir(os.path.join(args.cad_dir, args.cad_name)):
        args.cad_dir = os.path.join(args.cad_dir, args.cad_name)
    if not args.checkpoint_dir:
        args.checkpoint_dir = os.path.join(project_root, "checkpoints", args.cad_name)

    os.makedirs(args.checkpoint_dir, exist_ok=True)
    best_model_path = os.path.join(args.checkpoint_dir, "best_hierarchy_model.pth")

    if args.reset_data and os.path.exists(best_model_path):
        os.remove(best_model_path)
        print(f"[RESET] Removed previous checkpoint: {best_model_path}")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"============================================================")
    print(f" TRAINING CAD-AWARE HIERARCHICAL CORRESPONDENCE MODEL")
    print(f" Object: {args.cad_name} | Device: {device}")
    print(f" Epochs: {args.epochs} | Batch size: {args.batch_size} | LR: {args.lr}")
    print(f" CAD key primitives: {args.num_cad_samples} | Obs points: {args.num_obs_samples}")
    print(f"============================================================")

    # 1. Datasets & DataLoaders
    norm_ds = os.path.normpath(args.dataset_dir)
    dataset_root = os.path.dirname(norm_ds) if os.path.basename(norm_ds) == args.cad_name else norm_ds
    use_on_the_fly = args.on_the_fly or (not os.path.isdir(os.path.join(dataset_root, args.cad_name)))

    if use_on_the_fly:
        print(f"[DATASET] OnTheFlyTriangleDataset ({args.samples_per_epoch} views/epoch, 0 MB disk)")
        train_dataset = OnTheFlyTriangleDataset(
            cad_data_dir=args.cad_dir,
            cad_name=args.cad_name,
            split="train",
            samples_per_epoch=args.samples_per_epoch,
            num_obs_points=args.num_obs_samples,
            num_cad_samples=args.num_cad_samples,
            enable_sim2real_noise=True,
        )
        val_dataset = OnTheFlyTriangleDataset(
            cad_data_dir=args.cad_dir,
            cad_name=args.cad_name,
            split="val",
            samples_per_epoch=256,
            num_obs_points=args.num_obs_samples,
            num_cad_samples=args.num_cad_samples,
            enable_sim2real_noise=False,
        )
    else:
        train_dataset = CADHierarchyDataset(
            dataset_root=dataset_root,
            cad_data_dir=args.cad_dir,
            cad_name=args.cad_name,
            split="train",
            num_obs_points=args.num_obs_samples,
            num_cad_samples=args.num_cad_samples,
            enable_sim2real_noise=True,
        )
        val_dataset = CADHierarchyDataset(
            dataset_root=dataset_root,
            cad_data_dir=args.cad_dir,
            cad_name=args.cad_name,
            split="val",
            num_obs_points=args.num_obs_samples,
            num_cad_samples=args.num_cad_samples,
            enable_sim2real_noise=False,
        )

    key_indices_np = train_dataset.cad_key_indices
    patch_hops_const = torch.from_numpy(train_dataset.patch_hops).to(device)
    in_channels = int(train_dataset.patch_features.shape[-1])

    def prepare_batch(batch):
        obs_cam = batch["obs_points_norm"].to(device, non_blocking=True)
        patch_feat = batch["patch_features"].to(device, non_blocking=True)
        patch_centers = batch["patch_centers"].to(device, non_blocking=True)
        B = obs_cam.shape[0]
        patch_rel = patch_feat[..., 0:3] - patch_centers.unsqueeze(2)
        patch_hops = patch_hops_const.unsqueeze(0).expand(B, -1, -1)

        if use_on_the_fly:
            return obs_cam, patch_feat, patch_rel, patch_hops, None

        gt_cad = batch["gt_cad_points"].to(device, non_blocking=True)
        sym_mats = batch["symmetry_matrices"].to(device, non_blocking=True)
        K_sym = sym_mats.shape[1]
        pos_list = []
        for s_idx in range(K_sym):
            rot_cad = torch.bmm(gt_cad, sym_mats[:, s_idx].transpose(1, 2))
            dists = torch.cdist(rot_cad, patch_centers)
            pos_list.append(dists.argmin(dim=-1))
        targets = torch.stack(pos_list, dim=-1)
        return obs_cam, patch_feat, patch_rel, patch_hops, targets

    train_loader = DataLoader(train_dataset, batch_size=args.batch_size, shuffle=True,
                              num_workers=4, persistent_workers=True, pin_memory=True, drop_last=True)
    val_loader = DataLoader(val_dataset, batch_size=args.batch_size, shuffle=False,
                            num_workers=2, persistent_workers=True, pin_memory=True)

    # 2. Model, Loss, Optimizer
    model = CADHierarchyCorrespondenceModel(
        descriptor_dim=args.descriptor_dim,
        patch_k=32,
        obs_k=20,
        temperature=args.temperature,
        in_channels=in_channels,
    ).to(device)

    topo_criterion = TriangleAwareTopologyLoss(
        temperature=args.temperature,
        lambda_plane=2.0,
        lambda_topo=1.0,
        lambda_conf=0.5,
        topo_k=4,
        pos_radius_ratio=0.06,
    )
    criterion = SymmetryAwareInfoNCELoss(temperature=args.temperature)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs, eta_min=1e-5)

    best_val_recall = -1.0
    start_time = time.time()

    for epoch in range(1, args.epochs + 1):
        model.train()
        total_train_loss = 0.0
        train_recall1_sum = 0.0
        train_recall5_sum = 0.0
        num_train_batches = len(train_loader)

        for batch in train_loader:
            obs_cam, patch_feat, patch_rel, patch_hops, targets = prepare_batch(batch)

            optimizer.zero_grad()
            if use_on_the_fly:
                obs_desc, conf_logits = model.obs_encoder(obs_cam, return_confidence=True)
                cad_desc = model.cad_encoder(patch_feat, patch_rel, patch_hops)
                loss, metrics = topo_criterion(
                    obs_desc=obs_desc,
                    cad_desc=cad_desc,
                    patch_centers=batch["patch_centers"].to(device, non_blocking=True),
                    patch_normals=batch["patch_normals"].to(device, non_blocking=True),
                    obs_points_cad=batch["obs_points_cad"].to(device, non_blocking=True),
                    obs_points_cam=batch["obs_points_cam"].to(device, non_blocking=True),
                    obs_patch_targets=batch["obs_patch_targets"].to(device, non_blocking=True),
                    obs_region_ids=batch["obs_region_ids"].to(device, non_blocking=True),
                    inlier_mask=batch["inlier_mask"].to(device, non_blocking=True),
                    conf_logits=conf_logits,
                    sym_matrices=batch["symmetry_matrices"].to(device, non_blocking=True),
                    cad_diag=train_dataset.real_bounding_diag_m,
                )
                r1, r5 = metrics["recall_at_1"], metrics["recall_at_5"]
            else:
                sim, _, _ = model(obs_cam, patch_feat, patch_rel, patch_hops)
                loss = criterion(sim, targets)
                r1 = compute_matching_recall(sim, targets, topk=1)
                r5 = compute_matching_recall(sim, targets, topk=5)

            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()

            total_train_loss += loss.item()
            train_recall1_sum += r1
            train_recall5_sum += r5

        scheduler.step()

        avg_train_loss = total_train_loss / max(1, num_train_batches)
        avg_train_recall1 = train_recall1_sum / max(1, num_train_batches)
        avg_train_recall5 = train_recall5_sum / max(1, num_train_batches)

        # Validation
        model.eval()
        total_val_loss = 0.0
        val_recall1_sum = 0.0
        val_recall5_sum = 0.0
        num_val_batches = len(val_loader)

        with torch.no_grad():
            for batch in val_loader:
                obs_cam, patch_feat, patch_rel, patch_hops, targets = prepare_batch(batch)

                if use_on_the_fly:
                    obs_desc, conf_logits = model.obs_encoder(obs_cam, return_confidence=True)
                    cad_desc = model.cad_encoder(patch_feat, patch_rel, patch_hops)
                    val_loss, metrics = topo_criterion(
                        obs_desc=obs_desc,
                        cad_desc=cad_desc,
                        patch_centers=batch["patch_centers"].to(device, non_blocking=True),
                        patch_normals=batch["patch_normals"].to(device, non_blocking=True),
                        obs_points_cad=batch["obs_points_cad"].to(device, non_blocking=True),
                        obs_points_cam=batch["obs_points_cam"].to(device, non_blocking=True),
                        obs_patch_targets=batch["obs_patch_targets"].to(device, non_blocking=True),
                        obs_region_ids=batch["obs_region_ids"].to(device, non_blocking=True),
                        inlier_mask=batch["inlier_mask"].to(device, non_blocking=True),
                        conf_logits=conf_logits,
                        sym_matrices=batch["symmetry_matrices"].to(device, non_blocking=True),
                        cad_diag=val_dataset.real_bounding_diag_m,
                    )
                    r1, r5 = metrics["recall_at_1"], metrics["recall_at_5"]
                else:
                    sim, _, _ = model(obs_cam, patch_feat, patch_rel, patch_hops)
                    val_loss = criterion(sim, targets)
                    r1 = compute_matching_recall(sim, targets, topk=1)
                    r5 = compute_matching_recall(sim, targets, topk=5)

                total_val_loss += val_loss.item()
                val_recall1_sum += r1
                val_recall5_sum += r5

        avg_val_loss = total_val_loss / max(1, num_val_batches)
        avg_val_recall1 = val_recall1_sum / max(1, num_val_batches)
        avg_val_recall5 = val_recall5_sum / max(1, num_val_batches)

        # Print structured progress for GUI & log
        print(f"PROGRESS:epoch={epoch},total_epochs={args.epochs},"
              f"loss={avg_train_loss:.4f},val_loss={avg_val_loss:.4f},"
              f"recall1={avg_val_recall1:.2f},recall5={avg_val_recall5:.2f}")
        sys.stdout.flush()

        # Save best model
        if avg_val_recall1 > best_val_recall:
            best_val_recall = avg_val_recall1
            torch.save({
                "epoch": epoch,
                "cad_name": args.cad_name,
                "model_state_dict": model.state_dict(),
                "optimizer_state_dict": optimizer.state_dict(),
                "val_loss": avg_val_loss,
                "val_recall1": avg_val_recall1,
                "val_recall5": avg_val_recall5,
                "num_cad_samples": args.num_cad_samples,
                "descriptor_dim": args.descriptor_dim,
                "temperature": args.temperature,
                "symmetry_type": getattr(train_dataset, "symmetry_type", "auto"),
                "cad_key_indices": getattr(train_dataset, "cad_key_indices", key_indices_np)
            }, best_model_path)
            print(f"  --> Best model saved to {best_model_path} (Val Recall@1: {best_val_recall:.2f}%)")
            sys.stdout.flush()

    elapsed = time.time() - start_time
    print(f"============================================================")
    print(f" TRAINING COMPLETED in {elapsed:.1f}s")
    print(f" Best Validation Recall@1: {best_val_recall:.2f}%")
    print(f" Model saved at: {best_model_path}")
    print(f"============================================================")

if __name__ == "__main__":
    main()

"""Train SGASR on one source/validation/held-out target split."""
import argparse
import json
import random
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import (
    accuracy_score, balanced_accuracy_score, cohen_kappa_score, f1_score, roc_auc_score,
)

from data import compute_class_weights, prepare_dataloaders
from sgasr import SGASR, sgasr_loss


@torch.inference_mode()
def evaluate(model, loader, device):
    model.eval()
    labels, scores = [], []
    for images, target in loader:
        logits = model(images.to(device))["cls_logits"]
        scores.append(logits.softmax(dim=1).cpu())
        labels.append(target)
    y = torch.cat(labels).numpy()
    prob = torch.cat(scores).numpy()
    pred = prob.argmax(axis=1)
    auc = [roc_auc_score(y == i, prob[:, i]) for i in range(5)
           if 0 < (y == i).sum() < len(y)]
    return {
        "accuracy": float(accuracy_score(y, pred)),
        "macro_f1": float(f1_score(y, pred, average="macro", zero_division=0)),
        "balanced_accuracy": float(balanced_accuracy_score(y, pred)),
        "qwk": float(cohen_kappa_score(y, pred, weights="quadratic")),
        "macro_auc_ovr": float(np.mean(auc)) if auc else None,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fold-csv", required=True)
    parser.add_argument("--data-root", required=True)
    parser.add_argument("--checkpoint", type=Path, default=Path("best.pt"))
    parser.add_argument("--config", type=Path, help="JSON overrides for experiment.json")
    for key in ("epochs", "patience", "img-size", "batch-size", "workers", "seed"):
        parser.add_argument("--" + key, type=int)
    parser.add_argument("--no-pretrained", action="store_true")
    parser.add_argument("--eval-only", action="store_true")
    known, _ = parser.parse_known_args()
    config = json.loads(known.config.read_text()) if known.config else {}
    defaults = json.loads(Path(__file__).with_name("experiment.json").read_text())
    if set(config) - set(defaults):
        parser.error(f"Unknown configuration fields: {sorted(set(config) - set(defaults))}")
    parser.set_defaults(**{**defaults, **config})
    args = parser.parse_args()
    if min(args.epochs, args.patience, args.batch_size) < 1:
        parser.error("epochs, patience and batch size must be positive")

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    train, val, test, df = prepare_dataloaders(
        args.fold_csv, args.data_root, args.img_size, args.batch_size, args.workers
    )
    model = SGASR(
        pretrained=args.pretrained and not (args.no_pretrained or args.eval_only),
        prompt_tau=args.prompt_tau, max_style_scale=args.max_style_scale,
    ).to(device)
    if not args.eval_only:
        args.checkpoint.parent.mkdir(parents=True, exist_ok=True)
        weights = compute_class_weights(df, 5, device)
        optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
        scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
            optimizer, mode="max", factor=args.scheduler_factor, patience=args.scheduler_patience
        )
        amp = args.use_amp and device.type == "cuda"
        scaler = torch.amp.GradScaler("cuda", enabled=amp)
        best, stale = -1.0, 0
        for epoch in range(1, args.epochs + 1):
            model.train()
            for images, labels in train:
                optimizer.zero_grad(set_to_none=True)
                with torch.autocast(device.type, enabled=amp):
                    loss = sgasr_loss(model(images.to(device)), labels.to(device), weights,
                                      budget_weight=args.budget_weight, target=args.target)
                scaler.scale(loss).backward()
                scaler.step(optimizer)
                scaler.update()

            score = evaluate(model, val, device)["macro_f1"]
            print(f"Epoch {epoch} | validation macro-F1 {score:.4f}")
            scheduler.step(score)
            if score > best:
                best, stale = score, 0
                torch.save(model.state_dict(), args.checkpoint)
            else:
                stale += 1
                if stale >= args.patience:
                    break

    model.load_state_dict(torch.load(args.checkpoint, map_location=device, weights_only=True))
    print("Held-out test:", evaluate(model, test, device))


if __name__ == "__main__":
    main()

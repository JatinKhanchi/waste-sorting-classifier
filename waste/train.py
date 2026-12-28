"""Fine-tune one network.  Example: python -m waste.train --arch efficientnet_b0"""
import argparse
import time

import torch
from sklearn.metrics import accuracy_score, f1_score
from torch import nn
from torch.utils.data import DataLoader

from waste.data import CLASSES, WasteDataset, eval_transform, make_splits, train_transform
from waste.model import BUILDERS, build_model, get_device, save_checkpoint


@torch.no_grad()
def predict(model, loader, device):
    model.eval()
    probs, labels = [], []
    for x, y in loader:
        probs.append(model(x.to(device)).softmax(1).cpu())
        labels.append(y)
    return torch.cat(probs), torch.cat(labels)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--arch", choices=BUILDERS, default="efficientnet_b0")
    parser.add_argument("--epochs", type=int, default=12)
    parser.add_argument("--lr", type=float, default=5e-4)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    torch.manual_seed(args.seed)
    device = get_device()
    splits = make_splits()
    train_ds = WasteDataset(splits["train"], train_transform())
    val_ds = WasteDataset(splits["val"], eval_transform())
    train_loader = DataLoader(train_ds, args.batch_size, shuffle=True, drop_last=True)
    val_loader = DataLoader(val_ds, 64)

    # "trash" has about a quarter of the images of "paper", so rare classes weigh more.
    counts = torch.bincount(torch.tensor(train_ds.labels), minlength=len(CLASSES)).float()
    loss_fn = nn.CrossEntropyLoss(weight=(counts.sum() / (len(CLASSES) * counts)).to(device))

    model = build_model(args.arch).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.01)
    scheduler = torch.optim.lr_scheduler.OneCycleLR(
        optimizer, max_lr=args.lr, total_steps=args.epochs * len(train_loader))

    best = -1.0
    for epoch in range(1, args.epochs + 1):
        start, total = time.time(), 0.0
        model.train()
        for x, y in train_loader:
            optimizer.zero_grad()
            loss = loss_fn(model(x.to(device)), y.to(device))
            loss.backward()
            optimizer.step()
            scheduler.step()
            total += loss.item()
        probs, labels = predict(model, val_loader, device)
        pred = probs.argmax(1)
        f1 = f1_score(labels, pred, average="macro")
        print(f"epoch {epoch:2d}  loss {total / len(train_loader):.3f}  "
              f"val acc {accuracy_score(labels, pred):.3f}  val macro-F1 {f1:.3f}  "
              f"{time.time() - start:.0f}s", flush=True)
        if f1 > best:  # keep the best epoch, judged on validation data only
            best = f1
            save_checkpoint(model, args.arch, val_macro_f1=float(f1), epoch=epoch, seed=args.seed)
    print(f"best val macro-F1 {best:.3f}")


if __name__ == "__main__":
    main()

import torch
from torch.optim import AdamW
from transformers import get_linear_schedule_with_warmup
from tqdm import tqdm
import json
from pathlib import Path

from config import Config
from evaluate import evaluate


def train(model, train_loader, val_loader, config: Config, device):
    model.to(device)

    optimizer = AdamW(
        model.parameters(),
        lr=config.learning_rate,
        weight_decay=config.weight_decay,
    )

    total_steps = len(train_loader) * config.num_epochs // config.gradient_accumulation_steps
    warmup_steps = int(total_steps * config.warmup_ratio)

    scheduler = get_linear_schedule_with_warmup(
        optimizer,
        num_warmup_steps=warmup_steps,
        num_training_steps=total_steps,
    )

    scaler = torch.cuda.amp.GradScaler(enabled=config.fp16 and device.type == "cuda")

    best_val_f1 = 0.0
    history = []

    for epoch in range(1, config.num_epochs + 1):
        model.train()
        train_loss = 0.0
        optimizer.zero_grad()

        pbar = tqdm(train_loader, desc=f"Epoch {epoch}/{config.num_epochs}")
        for step, batch in enumerate(pbar, 1):
            input_ids = batch["input_ids"].to(device)
            attention_mask = batch["attention_mask"].to(device)
            labels = batch["labels"].to(device)
            token_type_ids = batch.get("token_type_ids")
            if token_type_ids is not None:
                token_type_ids = token_type_ids.to(device)

            with torch.cuda.amp.autocast(enabled=config.fp16 and device.type == "cuda"):
                loss, _ = model(
                    input_ids=input_ids,
                    attention_mask=attention_mask,
                    token_type_ids=token_type_ids,
                    labels=labels,
                )
                loss = loss / config.gradient_accumulation_steps

            scaler.scale(loss).backward()

            if step % config.gradient_accumulation_steps == 0:
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                scaler.step(optimizer)
                scaler.update()
                scheduler.step()
                optimizer.zero_grad()

            train_loss += loss.item() * config.gradient_accumulation_steps
            pbar.set_postfix(loss=f"{train_loss / step:.4f}")

        avg_train_loss = train_loss / len(train_loader)
        val_metrics, _, _ = evaluate(model, val_loader, device)

        print(
            f"Epoch {epoch} | Train Loss: {avg_train_loss:.4f} | "
            f"Val Loss: {val_metrics['loss']:.4f} | "
            f"Val Acc: {val_metrics['accuracy']:.4f} | "
            f"Val F1: {val_metrics['f1']:.4f}"
        )

        history.append({"epoch": epoch, "train_loss": avg_train_loss, **val_metrics})

        if val_metrics["f1"] > best_val_f1:
            best_val_f1 = val_metrics["f1"]
            save_path = config.model_save_path
            torch.save(model.state_dict(), save_path / "model.pt")
            print(f"  ✓ Best model saved (F1={best_val_f1:.4f})")

    log_path = config.log_dir / "training_history.json"
    with open(log_path, "w") as f:
        json.dump(history, f, indent=2)

    print(f"\nTraining complete. Best Val F1: {best_val_f1:.4f}")
    return history

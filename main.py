import argparse
import random
import numpy as np
import torch
from transformers import AutoTokenizer

from config import Config
from data_loader import load_and_prepare_data
from model import FakeNewsClassifier
from train import train
from evaluate import evaluate, print_report
from predict import FakeNewsPredictor


SUPPORTED_MODELS = {
    "distilbert": "distilbert-base-uncased",
    "bert": "bert-base-uncased",
    "roberta": "roberta-base",
    "albert": "albert-base-v2",
    "deberta": "microsoft/deberta-v3-small",
}


def set_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def get_device():
    if torch.cuda.is_available():
        device = torch.device("cuda")
        print(f"Using GPU: {torch.cuda.get_device_name(0)}")
    else:
        device = torch.device("cpu")
        print("Using CPU")
    return device


def run_training(args):
    config = Config()
    model_key = args.model.lower()
    if model_key not in SUPPORTED_MODELS:
        raise ValueError(f"Unknown model '{model_key}'. Choose from: {list(SUPPORTED_MODELS)}")
    config.model_name = SUPPORTED_MODELS[model_key]

    if args.epochs:
        config.num_epochs = args.epochs
    if args.batch_size:
        config.batch_size = args.batch_size
    if args.lr:
        config.learning_rate = args.lr

    set_seed(config.seed)
    device = get_device()

    print(f"\n=== Fake News Detector — {config.model_name} ===")
    print(f"Epochs: {config.num_epochs} | Batch: {config.batch_size} | LR: {config.learning_rate}\n")

    tokenizer = AutoTokenizer.from_pretrained(config.model_name)
    train_loader, val_loader, test_loader = load_and_prepare_data(config, tokenizer)

    model = FakeNewsClassifier(config.model_name, num_labels=config.num_labels)
    print(f"Model parameters: {sum(p.numel() for p in model.parameters()):,}\n")

    train(model, train_loader, val_loader, config, device)

    # Load best model and test
    print("\n=== Final Test Evaluation ===")
    state = torch.load(config.model_save_path / "model.pt", map_location=device)
    model.load_state_dict(state)
    test_metrics, preds, labels = evaluate(model, test_loader, device)
    print_report(labels, preds)
    for k, v in test_metrics.items():
        print(f"  {k}: {v:.4f}")

    # Save tokenizer alongside model
    tokenizer.save_pretrained(config.model_save_path)
    print(f"\nModel & tokenizer saved to: {config.model_save_path}")


def run_predict(args):
    predictor = FakeNewsPredictor(
        model_path=args.model_path,
        model_name=args.model_name,
    )
    text = args.text or input("Enter news text: ")
    result = predictor.predict_one(text)
    print(f"\nResult  : {result['label']}")
    print(f"Confidence : {result['confidence']:.2%}")
    print(f"Real prob  : {result['real_prob']:.2%}")
    print(f"Fake prob  : {result['fake_prob']:.2%}")


def run_compare(args):
    """Train and compare multiple models."""
    config = Config()
    set_seed(config.seed)
    device = get_device()

    models_to_compare = args.models.split(",") if args.models else list(SUPPORTED_MODELS.keys())
    results = {}

    for model_key in models_to_compare:
        model_key = model_key.strip().lower()
        if model_key not in SUPPORTED_MODELS:
            print(f"Skipping unknown model: {model_key}")
            continue

        model_name = SUPPORTED_MODELS[model_key]
        print(f"\n{'='*50}")
        print(f"Training: {model_key} ({model_name})")
        print("=" * 50)

        cfg = Config()
        cfg.model_name = model_name
        cfg.model_save_path = cfg.output_dir / f"model_{model_key}"
        cfg.model_save_path.mkdir(parents=True, exist_ok=True)

        tokenizer = AutoTokenizer.from_pretrained(model_name)
        train_loader, val_loader, test_loader = load_and_prepare_data(cfg, tokenizer)

        model = FakeNewsClassifier(model_name, num_labels=cfg.num_labels)
        train(model, train_loader, val_loader, cfg, device)

        state = torch.load(cfg.model_save_path / "model.pt", map_location=device)
        model.load_state_dict(state)
        test_metrics, _, _ = evaluate(model, test_loader, device)
        results[model_key] = test_metrics

        del model
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    print("\n" + "=" * 50)
    print("Model Comparison Results")
    print("=" * 50)
    header = f"{'Model':<12} {'Accuracy':>10} {'F1':>10} {'Precision':>10} {'Recall':>10}"
    print(header)
    print("-" * len(header))
    for name, m in results.items():
        print(
            f"{name:<12} {m['accuracy']:>10.4f} {m['f1']:>10.4f} "
            f"{m['precision']:>10.4f} {m['recall']:>10.4f}"
        )


def main():
    parser = argparse.ArgumentParser(description="Fake News Detector")
    subparsers = parser.add_subparsers(dest="command", required=True)

    # train
    train_parser = subparsers.add_parser("train", help="Train a model")
    train_parser.add_argument(
        "--model", default="distilbert",
        choices=list(SUPPORTED_MODELS.keys()),
        help="Model to train",
    )
    train_parser.add_argument("--epochs", type=int)
    train_parser.add_argument("--batch-size", type=int, dest="batch_size")
    train_parser.add_argument("--lr", type=float)

    # predict
    pred_parser = subparsers.add_parser("predict", help="Predict on a single text")
    pred_parser.add_argument("--model-path", default="output/best_model", dest="model_path")
    pred_parser.add_argument("--model-name", default="distilbert-base-uncased", dest="model_name")
    pred_parser.add_argument("--text", type=str)

    # compare
    cmp_parser = subparsers.add_parser("compare", help="Compare multiple models")
    cmp_parser.add_argument(
        "--models",
        help="Comma-separated model keys, e.g. distilbert,roberta,bert",
    )

    args = parser.parse_args()

    if args.command == "train":
        run_training(args)
    elif args.command == "predict":
        run_predict(args)
    elif args.command == "compare":
        run_compare(args)


if __name__ == "__main__":
    main()

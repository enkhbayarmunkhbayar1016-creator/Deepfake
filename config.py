from dataclasses import dataclass, field
from pathlib import Path


@dataclass
class Config:
    # Model
    model_name: str = "distilbert-base-uncased"
    num_labels: int = 2
    max_length: int = 512

    # Training
    batch_size: int = 16
    eval_batch_size: int = 32
    learning_rate: float = 2e-5
    num_epochs: int = 3
    warmup_ratio: float = 0.1
    weight_decay: float = 0.01
    gradient_accumulation_steps: int = 1

    # Data
    dataset_name: str = "GonzaloA/fake_news"
    train_split: str = "train"
    val_split: str = "validation"
    test_split: str = "test"
    text_column: str = "text"
    label_column: str = "label"

    # Paths
    output_dir: Path = Path("output")
    model_save_path: Path = Path("output/best_model")
    log_dir: Path = Path("output/logs")

    # Misc
    seed: int = 42
    fp16: bool = True
    dataloader_num_workers: int = 4

    def __post_init__(self):
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.model_save_path.mkdir(parents=True, exist_ok=True)
        self.log_dir.mkdir(parents=True, exist_ok=True)

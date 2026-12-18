"""Central project configuration."""
from pathlib import Path
import torch

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data" / "fashion_mnist"
MODEL_DIR = ROOT / "models"
RESULTS_DIR = ROOT / "results"
FIGURES_DIR = RESULTS_DIR / "figures"
METRICS_DIR = RESULTS_DIR / "metrics"
PREDICTIONS_DIR = RESULTS_DIR / "predictions"
SEED = 42
BATCH_SIZE = 128
VALIDATION_SIZE = 6000
EPOCHS = 10
LEARNING_RATE = 1e-3
PATIENCE = 3
NUM_WORKERS = 0  # Safe default for Windows/Jupyter.
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
CLASS_NAMES = ["T-shirt/top", "Trouser", "Pullover", "Dress", "Coat", "Sandal", "Shirt", "Sneaker", "Bag", "Ankle boot"]

# DeepFashion resources and artifacts are deliberately isolated from the completed
# Fashion-MNIST experiment above.
DEEPFASHION_DIR = ROOT / "data" / "deepfashion"
DEEPFASHION_RAW_DIR = ROOT / "data" / "raw" / "DeepFashion"
DEEPFASHION_ANNOTATIONS_DIR = DEEPFASHION_RAW_DIR / "Anno_coarse"
DEEPFASHION_PARTITION_FILE = DEEPFASHION_RAW_DIR / "list_eval_partition.txt"
DEEPFASHION_PATH_OVERRIDES = DEEPFASHION_RAW_DIR / "windows_path_overrides.json"
DEEPFASHION_PATH_OVERRIDES = DEEPFASHION_RAW_DIR / "windows_path_overrides.json"
DEEPFASHION_CHECKPOINT_DIR = MODEL_DIR / "deepfashion"
DEEPFASHION_RESULTS_DIR = RESULTS_DIR / "deepfashion"

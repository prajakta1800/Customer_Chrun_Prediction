from pathlib import Path
from generate_data import generate_dataset
from train_model import run_training

PROJECT_DIR = Path(__file__).resolve().parent.parent

if __name__ == "__main__":
    generate_dataset(PROJECT_DIR / "data" / "customer_churn.csv")
    run_training(PROJECT_DIR)
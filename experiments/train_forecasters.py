"""Compatibility entry point for real-trace model training."""

from models.training.train_forecasters import main, train

__all__ = ["main", "train"]

if __name__ == "__main__":
    main()

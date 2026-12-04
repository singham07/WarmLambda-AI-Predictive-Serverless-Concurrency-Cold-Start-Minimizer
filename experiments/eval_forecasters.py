"""Compatibility entry point for real-trace model evaluation."""

from models.training.eval_forecasters import evaluate, main

__all__ = ["evaluate", "main"]

if __name__ == "__main__":
    main()

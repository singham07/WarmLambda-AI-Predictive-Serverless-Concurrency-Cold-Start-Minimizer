"""Compatibility entry point for Azure trace conversion."""

from models.training.convert_azure_feather import convert_archive, main

__all__ = ["convert_archive", "main"]

if __name__ == "__main__":
    raise SystemExit(main())

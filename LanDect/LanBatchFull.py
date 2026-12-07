"""Parallel entry point using the shared language detector."""
from detector import main

if __name__ == "__main__":
    main(default_workers=4)

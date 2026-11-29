import os

os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

from dataset_recorder.cli import main

if __name__ == "__main__":
    raise SystemExit(main())

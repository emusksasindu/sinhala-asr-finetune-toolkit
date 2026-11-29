#!/usr/bin/env python
from dataset_recorder.gui import run_record_gui
from dataset_recorder.config import DatasetPaths, default_dataset_dir

if __name__ == "__main__":
    run_record_gui(DatasetPaths(default_dataset_dir().resolve()))

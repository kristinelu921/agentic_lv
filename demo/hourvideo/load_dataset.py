#!/usr/bin/env python3
"""
Load HourVideo dataset, working around schema mismatch in samples split.
The samples split has a 'correct_answer_label' column that causes issues.
"""
import pyarrow.parquet as pq
import pandas as pd
import glob
from pathlib import Path

def load_hourvideo(data_dir='data'):
    """Load HourVideo dataset from local parquet files"""

    # Find the local parquet files
    script_dir = Path(__file__).parent
    local_data_dir = script_dir / data_dir
    parquet_files = glob.glob(str(local_data_dir / '*.parquet'))

    if not parquet_files:
        raise FileNotFoundError(
            f"HourVideo dataset not found in {local_data_dir}. "
            "Dataset files should be in the 'data' subdirectory."
        )

    dataset = {}

    for file_path in parquet_files:
        # Determine split name from filename
        filename = Path(file_path).stem  # e.g., 'test_v1.0'
        split_name = filename.split('_')[0]  # e.g., 'test'

        # Read parquet file directly
        table = pq.read_table(file_path)
        df = table.to_pandas()

        dataset[split_name] = df
        print(f"Loaded {split_name}: {len(df)} examples")

    return dataset

if __name__ == "__main__":
    ds = load_hourvideo()

    print("\n=== Dataset Summary ===")
    for split_name, df in ds.items():
        print(f"\n{split_name.upper()} ({len(df)} examples)")
        print(f"Columns: {list(df.columns)}")
        print(f"\nSample question:")
        print(f"  Q: {df.iloc[0]['question']}")
        if 'correct_answer_label' in df.columns:
            print(f"  A: {df.iloc[0]['correct_answer_label']}")

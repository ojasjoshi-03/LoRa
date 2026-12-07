from datasets import load_dataset, Dataset, DownloadConfig
from typing import Callable

from data.formatters import alpaca_formatter

class DatasetManager:
    def __init__(self, dataset_name: str, split: str = "train[:100]", *, local_files_only: bool = False,
                 revision: str | None = None):
        """
        Manager for loading and formatting datasets.
        
        Args:
            dataset_name (str): Hugging Face dataset identifier.
            split (str): The split to load. Defaults to deterministic first 100 examples.
        """
        self.dataset_name = dataset_name
        self.split = split
        self.local_files_only = local_files_only
        self.revision = revision
        self.dataset = None

    def load(self) -> Dataset:
        """Loads the dataset from Hugging Face."""
        download_config = DownloadConfig(local_files_only=True) if self.local_files_only else None
        options = {"revision": self.revision} if self.revision is not None else {}
        self.dataset = load_dataset(self.dataset_name, split=self.split, download_config=download_config, **options)
        return self.dataset

    def format_dataset(self, formatter_fn: Callable) -> Dataset:
        """
        Applies a model-independent formatter function to the dataset.
        
        Args:
            formatter_fn: A function that takes an example dict and returns a formatted dict.
            
        Returns:
            Dataset: The formatted dataset.
        """
        if self.dataset is None:
            self.load()
            
        formatted_dataset = self.dataset.map(formatter_fn)
        return formatted_dataset


def load_alpaca_holdout(
    num_clients: int, validation_count: int, local_datasets: list[list[str]] | None = None,
    *, revision: str | None = None, parquet_path=None,
) -> tuple[list[list[str]], list[str], list[int]]:
    """Keep the M2 prefix and all current client partitions out of validation."""
    examples_per_client = 5
    if num_clients < 1 or validation_count < 1:
        raise ValueError("Held-out evaluation requires clients and at least one validation example.")
    training_count = num_clients * examples_per_client
    validation_start = max(100, training_count)
    validation_end = validation_start + validation_count
    options = {"revision": revision} if revision is not None else {}
    if parquet_path is None:
        rows = DatasetManager("tatsu-lab/alpaca", split=f"train[:{validation_end}]", local_files_only=True, **options).load()
    else:
        from itertools import islice

        from pyarrow.parquet import ParquetFile

        batches = ParquetFile(parquet_path).iter_batches(
            batch_size=validation_end, columns=["instruction", "input", "output"], use_threads=False,
        )
        rows = list(islice((row for batch in batches for row in batch.to_pylist()), validation_end))
    if len(rows) < validation_end:
        raise ValueError("Cached Alpaca does not contain enough rows for the requested held-out split.")

    texts = [alpaca_formatter(row)["text"] for row in rows]
    if local_datasets is None:
        local_datasets = [
            texts[start:start + examples_per_client]
            for start in range(0, training_count, examples_per_client)
        ]
    if len(local_datasets) != num_clients or any(not shard for shard in local_datasets):
        raise ValueError("Held-out evaluation requires one non-empty training partition per client.")

    validation = texts[validation_start:validation_end]
    training = {text.strip() for text in texts[:validation_start]}
    training.update(text.strip() for shard in local_datasets for text in shard)
    if training.intersection(validation):
        raise ValueError("Held-out Alpaca examples overlap with training data.")
    return local_datasets, validation, list(range(validation_start, validation_end))

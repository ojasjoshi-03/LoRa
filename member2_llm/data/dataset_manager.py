from datasets import load_dataset, Dataset
from typing import Callable

class DatasetManager:
    def __init__(self, dataset_name: str, split: str = "train[:100]"):
        """
        Manager for loading and formatting datasets.
        
        Args:
            dataset_name (str): Hugging Face dataset identifier.
            split (str): The split to load. Defaults to deterministic first 100 examples.
        """
        self.dataset_name = dataset_name
        self.split = split
        self.dataset = None

    def load(self) -> Dataset:
        """Loads the dataset from Hugging Face."""
        self.dataset = load_dataset(self.dataset_name, split=self.split)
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

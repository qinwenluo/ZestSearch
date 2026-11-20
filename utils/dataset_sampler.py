import torch
from typing import List
from verl.utils.dataset.rl_dataset import RLHFDataset
from verl.utils.dataset.rl_dataset import collate_fn
from verl import DataProto

class ValidQuestionSampler:
    def __init__(self, dataset: RLHFDataset, seed: int = None):
        self.dataset = dataset
        self.total = len(dataset)
        self.generator = torch.Generator()
        if seed is not None:
            self.generator.manual_seed(seed)

    def sample(self, N: int) -> List[dict]:
        if N == 0:
            return None
        
        indices = torch.randperm(self.total, generator=self.generator)[:N]
        data_dict = collate_fn([self.dataset[i.item()] for i in indices])

        return DataProto.from_single_dict(data_dict)

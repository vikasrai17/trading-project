import numpy as np
import torch
from torch.utils.data import Dataset


class SequenceDataset(Dataset):
    def __init__(self, features: np.ndarray, targets: np.ndarray) -> None:
        self.features = torch.tensor(features, dtype=torch.float32)
        self.targets = torch.tensor(targets, dtype=torch.float32).view(-1, 1)

    def __len__(self) -> int:
        return len(self.targets)

    def __getitem__(self, index: int) -> tuple[torch.Tensor, torch.Tensor]:
        return self.features[index], self.targets[index]


def create_sequences(
    frame,
    feature_columns: list[str],
    target_column: str,
    sequence_length: int,
) -> tuple[np.ndarray, np.ndarray]:
    values = frame[feature_columns].to_numpy(dtype=np.float32)
    targets = frame[target_column].to_numpy(dtype=np.float32)

    sequences, labels = [], []
    for end_idx in range(sequence_length, len(frame)):
        start_idx = end_idx - sequence_length
        sequences.append(values[start_idx:end_idx])
        labels.append(targets[end_idx])

    return np.asarray(sequences, dtype=np.float32), np.asarray(labels, dtype=np.float32)


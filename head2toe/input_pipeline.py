from pathlib import Path
from torch.utils.data import Dataset, DataLoader, random_split, Subset
from ml_collections import ConfigDict
import gdown
import zipfile
import os
from PIL import Image


def input_pipeline(data_config: ConfigDict, transform, root_dir: str = "./data") -> tuple[DataLoader, DataLoader]:
    """
    Prepare a dataset for training and evaluation.

    Args:
        data_config (config dict): A dictionary containing the configuration parameters of the dataset.
        transform: data augmentation for the dataset.
        root_dir: path to the root folder for the downloaded data

    Returns:
        Two dataloaders.
    """
    root = Path(root_dir)
    if not root.exists() or not any(root.iterdir()):
        download_datasets(root_dir)

    train_samples, eval_samples = get_dataset(data_config.dataset_name, root=root_dir)

    wrapped_train_data = VTABDataset(
        data_config.dataset_name, train_samples, root_dir=root_dir, transform=transform
    )
    wrapped_eval_data = VTABDataset(
        data_config.dataset_name, eval_samples, root_dir=root_dir, transform=transform
    )

    train_loader = DataLoader(
        wrapped_train_data,
        batch_size=data_config.learning_params.train_batch_size,
        shuffle=True,
    )
    eval_loader = DataLoader(
        wrapped_eval_data,
        batch_size=data_config.learning_params.eval_batch_size,
        shuffle=False,
    )

    return train_loader, eval_loader


def download_datasets(root: str = "./data") -> None:
    """
    Download the datasets from vtab-1k

    Args:
        root: path to the root folder for the downloaded data
    """
    root = Path(root)

    root.mkdir(parents=True)
    gdown.download(
        id="1yZKwiKdsBzTfBgnStRveYMokc7GMMd5p",
        output=(root / "vtab-1k.zip").as_posix(),
        quiet=False,
    )

    with zipfile.ZipFile(root / "vtab-1k.zip", "r") as z:
        z.extractall(root)


def get_dataset(
    dataset_name: str,
    split_ratio: tuple[float, float] = (0.8, 0.2),
    root: str = "./data",
) -> tuple[Subset, Subset]:
    """
    Fetch downloaded dataset and split it for training and evaluation.

    Args:
         dataset_name (str): name of the dataset.
         split_ratio (tuple[float, float], optional): ratio of splits. Defaults to (0.2, 0.2).
         root (str, optional): path to the root folder for the downloaded data. Defaults to "./data".

    Returns:
        Two sets of images and labels.
    """
    label_file = os.path.join(root, "vtab-1k", dataset_name, "test.txt")
    with open(label_file, "r") as f:
        lines = f.readlines()

    total = len(lines)
    train_len = int(total * split_ratio[0])
    val_len = total - train_len

    samples = [
        (line.strip().split()[0], int(line.strip().split()[1])) for line in lines
    ]

    return random_split(samples, [train_len, val_len])


class VTABDataset(Dataset):
    """
    Dataset wrapper for the VTAB datasets

    This class implements lazy data loading into memory and applies transformations when objects get accessed.

    Attributes:
        dataset_name (str): name of the dataset.
        root_dir (str): path to the root folder where the downloaded data is stored.
        transform: data augmentation for the dataset.
    """
    def __init__(self, dataset_name, samples, root_dir="data", transform=None):
        self.dataset_name = dataset_name
        self.root_dir = os.path.join(root_dir, "vtab-1k", dataset_name)
        self.transform = transform
        self.samples = samples

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx: int):
        """
        Load an item into memory and apply transformations when objects get accessed.
        """
        img_name, label = self.samples[idx]
        img_path = os.path.join(self.root_dir, img_name)
        image = Image.open(img_path).convert("RGB")

        if self.transform:
            image = self.transform(image)

        return image, label

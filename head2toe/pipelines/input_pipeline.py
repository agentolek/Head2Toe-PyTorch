import torch
from torch.utils.data import Dataset, DataLoader, random_split
import torchvision.datasets as datasets
from pathlib import Path
from torchvision.datasets.sun397 import SUN397

# 6/7 simple tasks Caltech 101 internal library error
vtab_simple_tasks = {
    "CIFAR": "CIFAR100",
    "SVHN": "SVHN",
    # "Caltech": "Caltech101",
    "DTD": "DTD",
    "Flowers": "Flowers102",
    "Pets": "OxfordIIITPet",
    "Sun397": "sun397"
}

# 1/4 specialized tasks
vtab_specialized_tasks = {
    "Resisc45": "",
    "EuroSAT": "EuroSAT",
    "Patch Camelyon": "",
    "Diabetic Retinopathy": ""
}

# 1/8 structured tasks
vtab_structured_tasks = {
    "Clevr counting": "",
    "Clevr depth": "",
    "dSprites location prediction": "",
    "dSprites orientation prediction": "",
    "SmallNORB azimuth prediction": "",
    "SmallNORB elevation prediction": "",
    "DMLab": "",
    "KITTI": "Kitti"
}


class VTABDataset(Dataset):
    """
    Dataset wrapper that applies resizing and normalization
    """

    def __init__(self, dataset, image_size, transform):
        self.dataset = dataset
        self.transform = transform

    def __len__(self):
        return len(self.dataset)

    def __getitem__(self, idx):
        image, label = self.dataset[idx]
        image = self.transform(image)
        return image, label


def fetch_set(name, root="./data"):
    """
    Fetch dataset by simple name.
    Returns (torchvision dataset, num_classes)
    """
    dataset_name = vtab_simple_tasks[name]

    if dataset_name == "sun397":
        dataset_class = SUN397
    else:
        dataset_class = getattr(datasets, dataset_name)

    data_dir = Path(root)
    if not data_dir.exists() or [f for f in data_dir.iterdir() if f.is_file() and dataset_name.lower() in f.name.lower()]:
        dataset = dataset_class(root=root, download=True)
    else:
        dataset = dataset_class(root=root, download=False)

    labels = [label for _, label in dataset]
    labels = torch.tensor(labels).numpy()
    num_classes = len(set(labels.tolist()))
    return dataset, num_classes


def split_set(dataset, split_ratio):
    """
    Randomly splits dataset into train and val sets.
    """
    total = len(dataset)
    train_len = int(total * split_ratio[0])
    val_len = total - train_len
    return random_split(dataset, [train_len, val_len])


def create_vtab_dataset(
    name, transform, image_size, train_batch, test_batch, split
):
    """
    Create standard VTAB DataLoaders (not balanced).
    """
    raw_dataset, num_classes = fetch_set(name)
    wrapped_dataset = VTABDataset(raw_dataset, image_size, transform)

    train_set, val_set = split_set(wrapped_dataset, split)

    train_loader = DataLoader(
        train_set, batch_size=train_batch, shuffle=True, num_workers=4
    )
    test_loader = DataLoader(
        val_set, batch_size=test_batch, shuffle=False, num_workers=4
    )

    return train_loader, test_loader


def input_pipeline(data_config, transform):
    train_loader, test_loader = create_vtab_dataset(
        data_config.dataset,
        transform,
        data_config.input_size,
        data_config.learning_params.train_batch_size,
        data_config.learning_params.eval_batch_size,
        split=[0.8, 0.2]
    )
    return train_loader, test_loader

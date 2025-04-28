import torch
from torch.utils.data import Dataset, DataLoader, random_split
import torchvision.datasets as datasets
import torchvision.transforms as T
import numpy as np


VTAB_SIMPLE_NAME_MAP = {
    'CIFAR': 'CIFAR100',
    'SVHN': 'SVHN',
    'Caltech': 'Caltech101',
    'DTD': 'DTD',
    'Flowers': 'Flowers102',
    'Pets': 'OxfordIIITPet',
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


def fetch_set(name, root='./data', download=True):
    """
    Fetch dataset by simple name.
    Returns (torchvision dataset, num_classes)
    """
    assert name in VTAB_SIMPLE_NAME_MAP, f"Unknown dataset {name}"
    dataset_name = VTAB_SIMPLE_NAME_MAP[name]

    transform = None

    if dataset_name == 'SVHN':
        dataset = datasets.SVHN(root=root, split='train', download=download, transform=transform)
    else:
        dataset_class = getattr(datasets, dataset_name)
        dataset = dataset_class(root=root, train=True, download=download, transform=transform)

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


def create_vtab_dataset(name, transform, image_size, train_batch, test_batch, split, download=True):
    """
    Create standard VTAB DataLoaders (not balanced).
    """
    raw_dataset, num_classes = fetch_set(name, download=download)
    wrapped_dataset = VTABDataset(raw_dataset, image_size, transform)

    train_set, val_set = split_set(wrapped_dataset, split)

    train_loader = DataLoader(train_set, batch_size=train_batch, shuffle=True, num_workers=4)
    test_loader = DataLoader(val_set, batch_size=test_batch, shuffle=False, num_workers=4)

    return train_loader, test_loader


def create_vtab_dataset_balanced(name, image_size, batch_size, split, data_fraction=1.0, download=True):
    """
    Create balanced k-shot VTAB DataLoaders.
    """
    raw_dataset, num_classes = fetch_set(name, download=download)
    wrapped_dataset = VTABDataset(raw_dataset, image_size=image_size)

    train_set, val_set = split_set(wrapped_dataset, split)


    k = max(int(1000 * data_fraction / num_classes), 1)

    class_counts = np.zeros(num_classes, dtype=np.int32)
    filtered_images = []
    filtered_labels = []

    for img, label in train_set:
        label = label.item() if isinstance(label, torch.Tensor) else label
        if class_counts[label] < k:
            filtered_images.append(img)
            filtered_labels.append(label)
            class_counts[label] += 1
        if (class_counts == k).all():
            break

    balanced_train_dataset = torch.utils.data.TensorDataset(
        torch.stack(filtered_images),
        torch.tensor(filtered_labels)
    )

    train_loader = DataLoader(balanced_train_dataset, batch_size=batch_size, shuffle=True, num_workers=4)
    val_loader = DataLoader(val_set, batch_size=batch_size, shuffle=False, num_workers=4)

    return train_loader, val_loader


def input_pipeline(data_config, transform):
    train_loader, test_loader =  create_vtab_dataset(data_config.dataset,
                                                     transform, data_config.input_size,
                                                     data_config.learning_params.train_batch_size,
                                                     data_config.learning_params.eval_batch_size,
                                                     split=[0.8, 0.2],
                                                     download=True)
    return train_loader, test_loader



if __name__ == '__main__':
    train_loader, val_loader = create_vtab_dataset_balanced(
        name='SVHN',
        image_size=224,
        batch_size=32,
        split=[0.8, 0.2]
    )

    # Fetch a batch
    images, labels = next(iter(train_loader))

    print(f"Images batch shape: {images.shape}")
    print(f"Labels batch shape: {labels.shape}")

    # Check pixel range
    print(f"Image min: {images.min().item()}, max: {images.max().item()}")

    # Check unique labels
    print(f"Unique labels: {labels.unique()}")

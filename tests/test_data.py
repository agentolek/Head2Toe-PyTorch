import pytest
from pathlib import Path
import shutil
from head2toe.pipelines.input_pipeline import fetch_set

# Currently used torchvision version has a broken link for Caltech dataset
@pytest.mark.parametrize("data_set", [
    "CIFAR",
    #"SVHN",
    #"Caltech",
    #"DTD",
    #"Flowers",
    #"Pets",
    #"Sun397"
])
def test_fetch_data_set_with_download(data_set, test_dir="./test_data"):
    test_dir = Path(test_dir)
    fetch_set(data_set, root=test_dir)
    assert test_dir.exists() and test_dir.is_dir()

    matching_files = [f for f in test_dir.iterdir() if f.is_file() and data_set.lower() in f.name.lower()]
    assert matching_files

    if test_dir.exists():
        shutil.rmtree(test_dir)

@pytest.mark.parametrize("data_set", [
    "CIFAR",
    #"SVHN",
    #"Caltech",
    #"DTD",
    #"Flowers",
    #"Pets",
    #"Sun397"
])
def test_fetch_data_set_no_download(data_set, test_dir="./test_data"):
    test_dir = Path(test_dir)

    fetch_set(data_set, root=test_dir)
    data, num_classes =fetch_set(data_set, root=test_dir)
    assert data is not None
    assert num_classes is not None

    if test_dir.exists():
        shutil.rmtree(test_dir)
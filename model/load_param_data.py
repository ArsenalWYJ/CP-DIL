from pathlib import Path


def _read_ids(txt_path):
    if not txt_path.exists():
        raise FileNotFoundError(f"Split file not found: {txt_path}")
    return [
        x.strip()
        for x in txt_path.read_text(encoding="utf-8").splitlines()
        if x.strip()
    ]

def load_dataset(root, dataset, split_method):
    dataset_dir = Path(root) / dataset
    split_dir = dataset_dir / split_method
    if not split_dir.is_dir():
        # Also accept split files directly below the domain directory.
        split_dir = dataset_dir

    train_txt = split_dir / "train.txt"
    valid_txt = split_dir / "val.txt"
    test_txt  = split_dir / "test.txt"

    train_img_ids = _read_ids(train_txt)
    valid_img_ids = _read_ids(valid_txt)
    test_img_ids  = _read_ids(test_txt)

    return train_img_ids, valid_img_ids, test_img_ids, str(valid_txt), str(test_txt)

def load_param(channel_size, backbone):
    if channel_size == 'one':
        nb_filter = [4, 8, 16, 32, 64]
    elif channel_size == 'two':
        nb_filter = [8, 16, 32, 64, 128]
    elif channel_size == 'three':
        nb_filter = [16, 32, 64, 128, 256]
    elif channel_size == 'four':
        nb_filter = [32, 64, 128, 256, 512]
    else:
        raise ValueError(f"Unsupported channel_size: {channel_size}")

    if   backbone == 'resnet_10':
        num_blocks = [1, 1, 1, 1]
    elif backbone == 'resnet_18':
        num_blocks = [2, 2, 2, 2]
    elif backbone == 'resnet_34':
        num_blocks = [3, 4, 6, 3]
    elif backbone == 'vgg_10':
        num_blocks = [1, 1, 1, 1]
    else:
        raise ValueError(f"Unsupported backbone: {backbone}")
    return nb_filter, num_blocks

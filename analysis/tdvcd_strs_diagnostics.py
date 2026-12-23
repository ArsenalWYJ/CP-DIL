
"""Export and plot evidence for DVCD selectivity and STRS target protection.

The script has six independent subcommands:

1. ``export`` runs two real checkpoints on the same held-out samples and saves
   a traceable ``.npz`` evidence pack.  It never creates synthetic predictions.
2. ``plot-concept`` draws a clearly labelled schematic V/I/P/W mechanism inset.
3. ``plot-matrices`` draws the real full V/I/P/W matrices from an evidence pack.
4. ``plot-response`` draws matched probability-response maps from real outputs.
5. ``plot`` retains the original three-panel layout for backward compatibility.
6. ``plot-framework-matrices`` writes the four PNG-only matrix assets used by
   the T-DVCD / STRS method schematic.

The recommended paper workflow uses ``plot-concept`` in the method overview and
``plot-response`` after the module-ablation table.  ``plot-matrices`` is a
data-driven alternative for mechanism analysis.
"""

from __future__ import print_function

import argparse
import csv
import sys
from pathlib import Path

import numpy as np
from PIL import Image


DOMAIN_ORDER = ("land", "space", "air")
DOMAIN_LABELS = {
    "land": "Land",
    "space": "Space",
    "air": "Air",
}
DOMAIN_FIGURE_LABELS = {
    "land": "Ground-based (Land)",
    "space": "Spaceborne (Space)",
    "air": "Aerial (Air)",
}


def parse_bool(value):
    normalized = str(value).strip().lower()
    if normalized in ("1", "true", "yes", "y"):
        return True
    if normalized in ("0", "false", "no", "n"):
        return False
    raise argparse.ArgumentTypeError("Expected true/false.")


def read_split_ids(data_root, domains, split_file, suffix, max_samples):
    records = []
    for domain_id, domain in enumerate(domains):
        split_path = Path(data_root) / domain / split_file
        if not split_path.exists():
            raise FileNotFoundError("Split file not found: {}".format(split_path))
        with open(str(split_path), "r", encoding="utf-8-sig") as handle:
            sample_ids = [line.strip() for line in handle if line.strip()]
        sample_ids = [Path(item).stem if item.endswith(suffix) else item for item in sample_ids]
        if max_samples > 0:
            sample_ids = sample_ids[:max_samples]
        records.extend((domain_id, domain, sample_id) for sample_id in sample_ids)
    if not records:
        raise ValueError("No evaluation samples were found in the requested split files.")
    return records


def read_showcase_manifest(path, valid_records):
    valid = {(domain, sample_id) for _, domain, sample_id in valid_records}
    with open(str(path), "r", encoding="utf-8-sig", newline="") as handle:
        rows = list(csv.DictReader(handle))
    if not rows or not {"domain", "sample_id"}.issubset(rows[0]):
        raise ValueError("Showcase CSV must contain domain and sample_id columns.")
    showcase = []
    for row in rows:
        key = (row["domain"].strip(), row["sample_id"].strip())
        if key not in valid:
            raise ValueError("Showcase sample is not in the evaluation split: {}".format(key))
        showcase.append(key)
    if not showcase:
        raise ValueError("Showcase CSV is empty.")
    return showcase


def load_checkpoint_model(
    repo_root, checkpoint_path, device, channel_size, backbone, deep_supervision
):
    import torch

    repo_root = Path(repo_root).resolve()
    sys.path.insert(0, str(repo_root))
    from model.load_param_data import load_param
    from model.model_DNANet import DNANet, Res_CBAM_block

    nb_filter, num_blocks = load_param(channel_size, backbone)
    model = DNANet(
        num_classes=1,
        input_channels=3,
        block=Res_CBAM_block,
        num_blocks=num_blocks,
        nb_filter=nb_filter,
        deep_supervision=deep_supervision,
    ).to(device)
    checkpoint = torch.load(str(checkpoint_path), map_location="cpu")
    state_dict = checkpoint.get("state_dict", checkpoint)
    if state_dict and all(key.startswith("module.") for key in state_dict):
        state_dict = {key[7:]: value for key, value in state_dict.items()}
    model.load_state_dict(state_dict, strict=True)
    model.eval()
    return model


def load_sample(data_root, domain, sample_id, suffix):
    image_path = Path(data_root) / domain / "images" / (sample_id + suffix)
    mask_path = Path(data_root) / domain / "masks" / (sample_id + suffix)
    if not image_path.exists() or not mask_path.exists():
        raise FileNotFoundError("Missing image/mask pair: {} | {}".format(image_path, mask_path))

    image = np.asarray(Image.open(str(image_path)).convert("RGB"), dtype=np.uint8)
    mask = np.asarray(Image.open(str(mask_path)).convert("L"), dtype=np.uint8) > 0
    if image.shape[:2] != mask.shape:
        raise ValueError("Image/mask shape mismatch for {} / {}".format(domain, sample_id))
    return image, mask


def preprocess_for_dnanet(image):
    height, width = image.shape[:2]
    padded_h = ((height - 1) // 32 + 1) * 32
    padded_w = ((width - 1) // 32 + 1) * 32
    padded = np.zeros((padded_h, padded_w, 3), dtype=np.float32)
    padded[:height, :width] = image.astype(np.float32) / 255.0
    mean = np.asarray([0.485, 0.456, 0.406], dtype=np.float32)
    std = np.asarray([0.229, 0.224, 0.225], dtype=np.float32)
    padded = (padded - mean) / std
    return np.transpose(padded, (2, 0, 1))[None, ...]


def forward_probability(model, tensor, original_shape, feature_layer=None):
    import torch

    height, width = original_shape
    with torch.no_grad():
        if feature_layer is None:
            output = model(tensor)
            features = None
        else:
            output, feature_dict = model(tensor, return_features=True)
            if feature_layer not in feature_dict:
                raise KeyError(
                    "Feature layer '{}' not returned; available={}".format(
                        feature_layer, sorted(feature_dict)
                    )
                )
            feature_tensor = feature_dict[feature_layer][0]
            valid_height = int(np.ceil(height * feature_tensor.shape[-2] / tensor.shape[-2]))
            valid_width = int(np.ceil(width * feature_tensor.shape[-1] / tensor.shape[-1]))
            features = (
                feature_tensor[:, :valid_height, :valid_width]
                .detach()
                .float()
                .cpu()
                .numpy()
            )
        if isinstance(output, (list, tuple)):
            output = output[-1]
        probability = torch.sigmoid(output)[0, 0, :height, :width]
    return probability.detach().float().cpu().numpy(), features


def normalized_channel_statistics(feature, eps):
    channels = feature.reshape(feature.shape[0], -1).astype(np.float64)
    channels -= channels.mean(axis=1, keepdims=True)
    channels /= np.sqrt(channels.var(axis=1, keepdims=True) + eps)
    covariance = np.matmul(channels, channels.T) / max(channels.shape[1], 1)
    absolute = np.abs(channels)
    peakiness = absolute.max(axis=1) / (absolute.mean(axis=1) + eps)
    return covariance, peakiness


def exact_top_ratio_mask(variation, off_diagonal, ratio):
    selected = np.zeros_like(variation, dtype=np.float32)
    candidate_count = int(off_diagonal.sum())
    if candidate_count == 0:
        return selected
    count = max(1, min(candidate_count, int(np.ceil(candidate_count * ratio))))
    flattened = variation.copy()
    flattened[~off_diagonal] = -np.inf
    indices = np.argpartition(flattened.ravel(), -count)[-count:]
    selected.ravel()[indices] = 1.0
    return selected


def kmeans_high_variation_mask(variation, k, fallback_ratio, eps):
    channels = variation.shape[0]
    off_diagonal = ~np.eye(channels, dtype=bool)
    values = variation[off_diagonal]
    if values.size == 0:
        return np.zeros_like(variation, dtype=np.float32)

    unique = np.unique(values[np.isfinite(values)])
    if k < 2 or unique.size < k:
        return exact_top_ratio_mask(variation, off_diagonal, fallback_ratio)

    positions = np.rint(np.linspace(0, unique.size - 1, k)).astype(int)
    centers = unique[positions].astype(np.float64)
    for _ in range(25):
        assignments = np.abs(values[:, None] - centers[None, :]).argmin(axis=1)
        new_centers = centers.copy()
        for cluster_id in range(k):
            members = values[assignments == cluster_id]
            if members.size == 0:
                return exact_top_ratio_mask(variation, off_diagonal, fallback_ratio)
            new_centers[cluster_id] = members.mean()
        if np.allclose(new_centers, centers, rtol=0.0, atol=eps):
            centers = new_centers
            break
        centers = new_centers

    assignments = np.abs(values[:, None] - centers[None, :]).argmin(axis=1)
    selected_values = assignments == int(np.argmax(centers))
    selected = np.zeros_like(variation, dtype=np.float32)
    selected[off_diagonal] = selected_values.astype(np.float32)
    return selected


def dilate_binary(mask, radius):
    if radius <= 0:
        return mask.copy()
    height, width = mask.shape
    padded = np.pad(mask.astype(bool), radius, mode="constant", constant_values=False)
    output = np.zeros_like(mask, dtype=bool)
    for dy in range(2 * radius + 1):
        for dx in range(2 * radius + 1):
            output |= padded[dy : dy + height, dx : dx + width]
    return output


def probability_metrics(probability, target_mask, ring_radius):
    target_mask = target_mask.astype(bool)
    if not target_mask.any():
        return None
    expanded = dilate_binary(target_mask, ring_radius)
    ring = expanded & ~target_mask
    if not ring.any():
        ring = ~target_mask
    background = ~expanded
    if not background.any():
        background = ~target_mask
    margin = float(probability[target_mask].mean() - probability[ring].mean())
    false_response = float(np.quantile(probability[background], 0.999))
    return margin, false_response


def select_largest_target_component(mask):
    """Return the largest 8-connected GT component without extra dependencies."""
    mask = np.asarray(mask, dtype=bool)
    ys, xs = np.nonzero(mask)
    if not len(xs):
        raise ValueError("Cannot select a target component from an empty mask.")

    height, width = mask.shape
    visited = np.zeros_like(mask, dtype=bool)
    largest_component = []

    for seed_y, seed_x in zip(ys, xs):
        if visited[seed_y, seed_x]:
            continue
        stack = [(int(seed_y), int(seed_x))]
        visited[seed_y, seed_x] = True
        component = []
        while stack:
            y, x = stack.pop()
            component.append((y, x))
            for dy in (-1, 0, 1):
                for dx in (-1, 0, 1):
                    if dy == 0 and dx == 0:
                        continue
                    ny, nx = y + dy, x + dx
                    if (
                        0 <= ny < height
                        and 0 <= nx < width
                        and mask[ny, nx]
                        and not visited[ny, nx]
                    ):
                        visited[ny, nx] = True
                        stack.append((ny, nx))
        if len(component) > len(largest_component):
            largest_component = component

    selected = np.zeros_like(mask, dtype=bool)
    component_y, component_x = zip(*largest_component)
    selected[np.asarray(component_y), np.asarray(component_x)] = True
    return selected


def crop_around_target(array, mask, size, fill_value=0):
    ys, xs = np.nonzero(mask)
    if not len(xs):
        raise ValueError("Cannot create a target crop from an empty mask.")
    center_x = int(round(float(xs.mean())))
    center_y = int(round(float(ys.mean())))
    half = size // 2
    left = center_x - half
    top = center_y - half
    right = left + size
    bottom = top + size

    output_shape = (size, size) + array.shape[2:]
    output = np.full(output_shape, fill_value, dtype=array.dtype)
    src_left, src_top = max(left, 0), max(top, 0)
    src_right, src_bottom = min(right, array.shape[1]), min(bottom, array.shape[0])
    dst_left, dst_top = src_left - left, src_top - top
    output[
        dst_top : dst_top + (src_bottom - src_top),
        dst_left : dst_left + (src_right - src_left),
    ] = array[src_top:src_bottom, src_left:src_right]
    return output


def command_export(args):
    import torch

    if args.roi_size <= 0 or args.roi_size % 2:
        raise ValueError("roi_size must be a positive even integer.")
    if args.ring_radius < 1:
        raise ValueError("ring_radius must be >= 1.")
    if args.kmeans_k < 2:
        raise ValueError("kmeans_k must be >= 2.")
    if not 0.0 < args.fallback_ratio <= 1.0:
        raise ValueError("fallback_ratio must be in (0, 1].")
    if args.eps <= 0:
        raise ValueError("eps must be positive.")
    if args.progress_every < 1:
        raise ValueError("progress_every must be >= 1.")

    for path in (args.dvcd_checkpoint, args.tdvcd_checkpoint):
        if not Path(path).exists():
            raise FileNotFoundError("Checkpoint not found: {}".format(path))

    device_name = args.device
    if device_name == "auto":
        device_name = "cuda" if torch.cuda.is_available() else "cpu"
    device = torch.device(device_name)
    print("Using device: {}".format(device))

    records = read_split_ids(
        args.data_root,
        args.domains,
        args.split_file,
        args.suffix,
        args.max_samples_per_domain,
    )
    showcase = read_showcase_manifest(args.showcase_manifest, records)
    if len(showcase) > 3:
        raise ValueError("The main-paper layout supports at most three showcase samples.")
    showcase_set = set(showcase)

    dvcd_model = load_checkpoint_model(
        args.repo_root,
        args.dvcd_checkpoint,
        device,
        args.channel_size,
        args.backbone,
        args.deep_supervision,
    )
    tdvcd_model = load_checkpoint_model(
        args.repo_root,
        args.tdvcd_checkpoint,
        device,
        args.channel_size,
        args.backbone,
        args.deep_supervision,
    )

    covariance_sums = {}
    covariance_counts = {}
    peakiness_sum = None
    feature_count = 0

    metric_domains = []
    metric_ids = []
    margin_dvcd, margin_tdvcd = [], []
    false_dvcd, false_tdvcd = [], []
    showcase_data = {}

    for index, (_, domain, sample_id) in enumerate(records):
        image, target_mask = load_sample(args.data_root, domain, sample_id, args.suffix)
        tensor = torch.from_numpy(preprocess_for_dnanet(image)).to(device)
        dvcd_probability, _ = forward_probability(
            dvcd_model, tensor, target_mask.shape, feature_layer=None
        )
        tdvcd_probability, feature = forward_probability(
            tdvcd_model, tensor, target_mask.shape, feature_layer=args.feature_layer
        )

        covariance, peakiness = normalized_channel_statistics(feature, args.eps)
        covariance_sums[domain] = covariance_sums.get(domain, 0.0) + covariance
        covariance_counts[domain] = covariance_counts.get(domain, 0) + 1
        peakiness_sum = peakiness if peakiness_sum is None else peakiness_sum + peakiness
        feature_count += 1

        dvcd_metrics = probability_metrics(dvcd_probability, target_mask, args.ring_radius)
        tdvcd_metrics = probability_metrics(tdvcd_probability, target_mask, args.ring_radius)
        if dvcd_metrics is not None and tdvcd_metrics is not None:
            metric_domains.append(domain)
            metric_ids.append(sample_id)
            margin_dvcd.append(dvcd_metrics[0])
            false_dvcd.append(dvcd_metrics[1])
            margin_tdvcd.append(tdvcd_metrics[0])
            false_tdvcd.append(tdvcd_metrics[1])

        key = (domain, sample_id)
        if key in showcase_set:
            anchor_mask = select_largest_target_component(target_mask)
            cropped_gt = crop_around_target(
                target_mask.astype(np.uint8), anchor_mask, args.roi_size
            )
            cropped_anchor = crop_around_target(
                anchor_mask.astype(np.uint8), anchor_mask, args.roi_size
            )
            if not cropped_anchor.any():
                raise RuntimeError(
                    "Selected target disappeared from showcase crop: {}".format(key)
                )
            showcase_data[key] = {
                "input": crop_around_target(image[..., 0], anchor_mask, args.roi_size),
                "gt": cropped_gt,
                "anchor_gt": cropped_anchor,
                "dvcd": crop_around_target(
                    dvcd_probability, anchor_mask, args.roi_size
                ),
                "tdvcd": crop_around_target(
                    tdvcd_probability, anchor_mask, args.roi_size
                ),
            }
            print(
                "Showcase {} / {}: image={}x{}, all_GT_pixels={}, "
                "anchor_pixels={}, crop_GT_pixels={}".format(
                    domain,
                    sample_id,
                    image.shape[1],
                    image.shape[0],
                    int(target_mask.sum()),
                    int(anchor_mask.sum()),
                    int(cropped_gt.sum()),
                )
            )

        if (index + 1) % args.progress_every == 0 or index + 1 == len(records):
            print("Processed {}/{} samples".format(index + 1, len(records)))

    missing_showcase = [key for key in showcase if key not in showcase_data]
    if missing_showcase:
        raise RuntimeError("Failed to export showcase samples: {}".format(missing_showcase))
    missing_domains = [domain for domain in args.domains if covariance_counts.get(domain, 0) == 0]
    if missing_domains:
        raise RuntimeError("No usable feature statistics for domains: {}".format(missing_domains))
    if not metric_domains:
        raise RuntimeError("No target-containing samples were available for probability metrics.")

    domain_covariances = np.stack(
        [covariance_sums[domain] / covariance_counts[domain] for domain in args.domains], axis=0
    )
    covariance_mean = domain_covariances.mean(axis=0)
    variation = ((domain_covariances - covariance_mean) ** 2).mean(axis=0)
    selection = kmeans_high_variation_mask(
        variation, args.kmeans_k, args.fallback_ratio, args.eps
    )

    raw_strs = peakiness_sum / max(feature_count, 1)
    strs = (raw_strs - raw_strs.min()) / (raw_strs.max() - raw_strs.min() + args.eps)
    preserve_vector = np.clip(1.0 - strs, 0.0, 1.0)
    protection = preserve_vector[:, None] * preserve_vector[None, :]
    final_weight = selection * protection

    show_input = np.stack([showcase_data[key]["input"] for key in showcase])
    show_gt = np.stack([showcase_data[key]["gt"] for key in showcase])
    show_anchor_gt = np.stack([showcase_data[key]["anchor_gt"] for key in showcase])
    show_dvcd = np.stack([showcase_data[key]["dvcd"] for key in showcase])
    show_tdvcd = np.stack([showcase_data[key]["tdvcd"] for key in showcase])

    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        str(output_path),
        variation=variation.astype(np.float32),
        selection=selection.astype(np.float32),
        domain_covariances=domain_covariances.astype(np.float32),
        covariance_domains=np.asarray(args.domains, dtype="U32"),
        strs=strs.astype(np.float32),
        protection=protection.astype(np.float32),
        final_weight=final_weight.astype(np.float32),
        metric_domains=np.asarray(metric_domains, dtype="U32"),
        metric_ids=np.asarray(metric_ids, dtype="U128"),
        margin_dvcd=np.asarray(margin_dvcd, dtype=np.float32),
        margin_tdvcd=np.asarray(margin_tdvcd, dtype=np.float32),
        false_dvcd=np.asarray(false_dvcd, dtype=np.float32),
        false_tdvcd=np.asarray(false_tdvcd, dtype=np.float32),
        show_domains=np.asarray([key[0] for key in showcase], dtype="U32"),
        show_ids=np.asarray([key[1] for key in showcase], dtype="U128"),
        show_input=show_input,
        show_gt=show_gt,
        show_anchor_gt=show_anchor_gt,
        show_dvcd=show_dvcd.astype(np.float32),
        show_tdvcd=show_tdvcd.astype(np.float32),
        feature_layer=np.asarray(args.feature_layer),
        split_file=np.asarray(args.split_file),
        analysis_scope=np.asarray("post_hoc_heldout_aggregate"),
        ci_scope=np.asarray("image_level_descriptive_bootstrap_one_checkpoint_pair"),
        channel_size=np.asarray(args.channel_size),
        backbone=np.asarray(args.backbone),
        deep_supervision=np.asarray(bool(args.deep_supervision)),
        dvcd_checkpoint=np.asarray(Path(args.dvcd_checkpoint).name),
        tdvcd_checkpoint=np.asarray(Path(args.tdvcd_checkpoint).name),
    )
    print("Saved real evidence pack: {}".format(output_path))


def require_arrays(pack, names):
    missing = [name for name in names if name not in pack]
    if missing:
        raise ValueError("Evidence pack is missing arrays: {}".format(", ".join(missing)))


def validate_evidence_pack(pack):
    required = (
        "variation",
        "selection",
        "metric_domains",
        "margin_dvcd",
        "margin_tdvcd",
        "false_dvcd",
        "false_tdvcd",
        "show_domains",
        "show_ids",
        "show_gt",
        "show_dvcd",
        "show_tdvcd",
    )
    require_arrays(pack, required)
    variation = pack["variation"]
    selection = pack["selection"]
    if variation.ndim != 2 or variation.shape[0] != variation.shape[1]:
        raise ValueError("variation must be a square C x C matrix.")
    if selection.shape != variation.shape:
        raise ValueError("selection must have the same shape as variation.")
    if not np.isfinite(variation).all() or (variation < 0).any():
        raise ValueError("variation must contain finite non-negative values.")

    metric_size = len(pack["metric_domains"])
    for name in ("margin_dvcd", "margin_tdvcd", "false_dvcd", "false_tdvcd"):
        values = pack[name]
        if values.ndim != 1 or len(values) != metric_size or not np.isfinite(values).all():
            raise ValueError("{} must be a finite vector of length {}.".format(name, metric_size))

    show_shape = pack["show_gt"].shape
    if len(show_shape) != 3 or show_shape[0] == 0:
        raise ValueError("show_gt must have shape N x H x W with N > 0.")
    for name in ("show_dvcd", "show_tdvcd"):
        values = pack[name]
        if values.shape != show_shape:
            raise ValueError("{} must match show_gt shape.".format(name))
        if not np.isfinite(values).all() or values.min() < 0 or values.max() > 1:
            raise ValueError("{} must contain probabilities in [0, 1].".format(name))


def select_heatmap_channels(variation, max_channels):
    channels = variation.shape[0]
    if max_channels <= 0 or channels <= max_channels:
        return np.arange(channels)
    off_diagonal = variation.copy()
    np.fill_diagonal(off_diagonal, 0.0)
    scores = off_diagonal.mean(axis=1)
    selected = np.argsort(scores)[-max_channels:]
    return np.sort(selected)


def bootstrap_ci(paired_difference, repetitions, seed):
    paired_difference = np.asarray(paired_difference, dtype=np.float64)
    if paired_difference.size == 0:
        return np.nan, np.nan, np.nan
    center = float(paired_difference.mean())
    if paired_difference.size == 1 or repetitions <= 0:
        return center, np.nan, np.nan
    rng = np.random.default_rng(seed)
    indices = rng.integers(0, paired_difference.size, size=(repetitions, paired_difference.size))
    samples = paired_difference[indices].mean(axis=1)
    low, high = np.quantile(samples, [0.025, 0.975])
    return center, float(low), float(high)


def add_panel_label(ax, label):
    ax.text(
        -0.12,
        1.06,
        label,
        transform=ax.transAxes,
        fontsize=8.5,
        fontweight="bold",
        ha="left",
        va="bottom",
    )


def configure_plot_style():
    import matplotlib as mpl

    mpl.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans", "sans-serif"],
            "font.size": 6.5,
            "axes.linewidth": 0.65,
            "legend.frameon": False,
            "savefig.facecolor": "white",
        }
    )


def save_png(fig, output, dpi):
    import matplotlib.pyplot as plt

    output_path = Path(output)
    if output_path.suffix.lower() != ".png":
        raise ValueError("Only PNG output is supported; use an output path ending in .png.")
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(
        str(output_path),
        dpi=dpi,
        bbox_inches="tight",
        pad_inches=0.035,
        facecolor="white",
    )
    plt.close(fig)
    print("Saved PNG figure: {}".format(output_path))


def configure_aaai_matrix_style():
    """AAAI 2027-compliant physical text sizing for the matrix assets."""
    import matplotlib as mpl

    mpl.rcParams.update(
        {
            "font.family": "serif",
            "font.serif": [
                "Times New Roman",
                "Times",
                "Nimbus Roman No9 L",
                "DejaVu Serif",
            ],
            "font.size": 9.0,
            "axes.titlesize": 10.0,
            "axes.labelsize": 9.0,
            "xtick.labelsize": 9.0,
            "ytick.labelsize": 9.0,
            "axes.linewidth": 0.65,
            "lines.linewidth": 0.8,
            "legend.frameon": False,
            "figure.facecolor": "white",
            "axes.facecolor": "white",
            "savefig.facecolor": "white",
            "savefig.dpi": 600,
            "axes.unicode_minus": False,
        }
    )


def warm_matrix_colormaps():
    """Return restrained, print-friendly warm colormaps for the four assets."""
    from matplotlib.colors import LinearSegmentedColormap, ListedColormap

    covariance = LinearSegmentedColormap.from_list(
        "nature_covariance",
        ("#496B7A", "#DCE5E6", "#FCF8F0", "#E8B58A", "#A34A32"),
    )
    covariance.set_bad("#F5F1E8")
    sequential = LinearSegmentedColormap.from_list(
        "nature_warm",
        ("#FFF8EE", "#F5D9B8", "#E9A66D", "#CF7045", "#8B3525"),
    )
    binary = ListedColormap(("#F6F1E8", "#8B3525"))
    return covariance, sequential, binary


def framework_channel_indices(variation, channel_count, channel_order):
    if channel_count < 2:
        raise ValueError("channels must be >= 2.")
    if channel_count > variation.shape[0]:
        raise ValueError(
            "Requested {} channels, but the evidence contains only {}.".format(
                channel_count, variation.shape[0]
            )
        )
    indices = select_heatmap_channels(variation, channel_count)
    if channel_order == "variation":
        local_scores = variation[np.ix_(indices, indices)].mean(axis=1)
        indices = indices[np.argsort(-local_scores)]
    return indices


def sparse_channel_ticks(channel_count):
    tick_count = min(6, channel_count)
    return np.unique(
        np.rint(np.linspace(0, channel_count - 1, tick_count)).astype(int)
    )


def style_framework_matrix_axis(ax, indices, show_y=True):
    channel_count = len(indices)
    ticks = sparse_channel_ticks(channel_count)
    ax.set_xticks(ticks)
    ax.set_xticklabels([""] * len(ticks))
    ax.set_yticks(ticks)
    ax.set_yticklabels([""] * len(ticks) if show_y else [])
    ax.set_xlabel("Channel")
    if show_y:
        ax.set_ylabel("Channel")
    ax.tick_params(axis="both", which="major", length=2.4, width=0.65, pad=1.5)
    ax.set_xticks(np.arange(-0.5, channel_count, 1), minor=True)
    ax.set_yticks(np.arange(-0.5, channel_count, 1), minor=True)
    ax.grid(which="minor", color="white", linewidth=0.50, alpha=0.72)
    ax.tick_params(which="minor", bottom=False, left=False)
    for spine in ax.spines.values():
        spine.set_visible(False)


def add_aaai_colorbar(fig, image, ax, label, ticks=None, ticklabels=None):
    colorbar = fig.colorbar(image, ax=ax, fraction=0.047, pad=0.035)
    colorbar.set_label(label, fontsize=9.0, labelpad=5.0)
    colorbar.ax.tick_params(labelsize=9.0, length=2.5, width=0.65)
    colorbar.outline.set_linewidth(0.65)
    if ticks is not None:
        colorbar.set_ticks(ticks)
    if ticklabels is not None:
        colorbar.set_ticklabels(ticklabels)
    return colorbar


def save_framework_single_matrix(
    matrix,
    indices,
    title,
    colorbar_label,
    output,
    dpi,
    cmap,
    norm,
    colorbar_ticks=None,
    colorbar_ticklabels=None,
):
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(3.31, 3.05), facecolor="white")
    image = ax.imshow(
        matrix,
        cmap=cmap,
        norm=norm,
        interpolation="nearest",
        aspect="equal",
    )
    ax.set_title(title, pad=7.0, fontweight="bold")
    style_framework_matrix_axis(ax, indices, show_y=True)
    add_aaai_colorbar(
        fig,
        image,
        ax,
        colorbar_label,
        ticks=colorbar_ticks,
        ticklabels=colorbar_ticklabels,
    )
    fig.subplots_adjust(left=0.18, right=0.88, bottom=0.19, top=0.86)
    save_png(fig, output, dpi)


def command_plot_framework_matrices(args):
    """Write four publication-sized PNG assets from one real evidence pack."""
    import matplotlib.pyplot as plt
    from matplotlib.colors import BoundaryNorm, Normalize, PowerNorm, TwoSlopeNorm, LinearSegmentedColormap

    configure_aaai_matrix_style()
    covariance_cmap, sequential_cmap, binary_cmap = warm_matrix_colormaps()

    with np.load(str(args.evidence), allow_pickle=False) as pack:
        require_arrays(
            pack,
            (
                "domain_covariances",
                "variation",
                "selection",
                "protection",
                "final_weight",
            ),
        )
        domain_covariances = np.asarray(
            pack["domain_covariances"], dtype=np.float64
        )
        variation = np.asarray(pack["variation"], dtype=np.float64)
        selection = np.asarray(pack["selection"], dtype=np.float64)
        protection = np.asarray(pack["protection"], dtype=np.float64)
        final_weight = np.asarray(pack["final_weight"], dtype=np.float64)
        if "covariance_domains" in pack:
            covariance_domains = [
                str(value) for value in np.asarray(pack["covariance_domains"])
            ]
        else:
            covariance_domains = list(DOMAIN_ORDER)

    if domain_covariances.ndim != 3 or domain_covariances.shape[0] != 3:
        raise ValueError(
            "domain_covariances must have shape 3 x C x C; got {}.".format(
                domain_covariances.shape
            )
        )
    matrix_shape = variation.shape
    if not (
        variation.ndim == 2
        and variation.shape[0] == variation.shape[1]
        and selection.shape == matrix_shape
        and protection.shape == matrix_shape
        and final_weight.shape == matrix_shape
        and domain_covariances.shape[1:] == matrix_shape
    ):
        raise ValueError(
            "Covariance, variation, selection, and final weight shapes are inconsistent."
        )
    for name, values in (
        ("domain_covariances", domain_covariances),
        ("variation", variation),
        ("selection", selection),
        ("final_weight", final_weight),
    ):
        if not np.isfinite(values).all():
            raise ValueError("{} contains NaN or infinity.".format(name))

    indices = framework_channel_indices(
        variation, args.channels, args.channel_order
    )
    indexer = np.ix_(indices, indices)
    covariance_sub = domain_covariances[:, indices][:, :, indices].copy()
    variation_sub = variation[indexer]
    selection_sub = (selection[indexer] > 0.5).astype(np.float64)
    weight_sub = np.clip(final_weight[indexer], 0.0, 1.0)
    weight_max = max(float(weight_sub.max()), 1e-8)
    weight_sub = weight_sub / weight_max

    for matrix in covariance_sub:
        np.fill_diagonal(matrix, np.nan)
    covariance_values = covariance_sub[np.isfinite(covariance_sub)]
    covariance_limit = (
        float(np.max(np.abs(covariance_values)))
        if covariance_values.size
        else 1.0
    )
    covariance_limit = max(covariance_limit, 1e-12)
    covariance_norm = TwoSlopeNorm(
        vmin=-covariance_limit,
        vcenter=0.0,
        vmax=covariance_limit,
    )

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    figure_labels = [
        DOMAIN_FIGURE_LABELS.get(domain, DOMAIN_LABELS.get(domain, domain))
        for domain in covariance_domains
    ]
    fig, axes = plt.subplots(
        1,
        3,
        figsize=(7.0, 2.55),
        facecolor="white",
    )
    covariance_images = []
    for axis_index, (ax, matrix, label) in enumerate(
        zip(axes, covariance_sub, figure_labels)
    ):
        image = ax.imshow(
            matrix,
            cmap=covariance_cmap,
            norm=covariance_norm,
            interpolation="nearest",
            aspect="equal",
        )
        covariance_images.append(image)
        ax.set_title(label, pad=6.0, fontweight="bold")
        style_framework_matrix_axis(
            ax, indices, show_y=(axis_index == 0)
        )
    add_aaai_colorbar(
        fig,
        covariance_images[-1],
        axes.tolist(),
        "Normalized covariance",
    )
    fig.suptitle(
        "Platform-wise Channel Covariance Matrices "
        "(shared scale; diagonal omitted)",
        fontsize=10.0,
        fontweight="bold",
        y=0.98,
    )
    fig.subplots_adjust(
        left=0.065,
        right=0.895,
        bottom=0.22,
        top=0.79,
        wspace=0.25,
    )
    save_png(
        fig,
        output_dir / "platform_covariance_matrices.png",
        args.dpi,
    )

    positive_variation = variation_sub[variation_sub > 0]
    variation_max = (
        float(positive_variation.max()) if positive_variation.size else 1.0
    )
    variation_norm = PowerNorm(
        gamma=0.42,
        vmin=0.0,
        vmax=max(variation_max, 1e-12),
    )
    save_framework_single_matrix(
        variation_sub,
        indices,
        r"Cross-platform Variation Matrix $V_l$",
        "Variation magnitude",
        output_dir / "cross_platform_variation_matrix.png",
        args.dpi,
        sequential_cmap,
        variation_norm,
    )

    binary_norm = BoundaryNorm((-0.5, 0.5, 1.5), binary_cmap.N)
    save_framework_single_matrix(
        selection_sub,
        indices,
        r"High-variation Mask $I_l$",
        "Selection",
        output_dir / "high_variation_mask.png",
        args.dpi,
        binary_cmap,
        binary_norm,
        colorbar_ticks=None,
        colorbar_ticklabels=None,
    )

    protection_sub = protection[indexer]
    protection_cmap = LinearSegmentedColormap.from_list(
        "target_protection",
        ("#F8FBFC", "#C7DDE4", "#5A91A8"),
    )
    save_framework_single_matrix(
        protection_sub,
        indices,
        r"Target-protection Matrix $P_l$",
        "Protection strength",
        output_dir / "target_protection_matrix.png",
        args.dpi,
        protection_cmap,
        Normalize(vmin=0.0, vmax=1.0),
        colorbar_ticks=(0.0, 0.5, 1.0),
    )

    save_framework_single_matrix(
        weight_sub,
        indices,
        r"Selective Decorrelation Weight $W_l=I_l\odot P_l$",
        "Relative weight",
        output_dir / "selective_decorrelation_weight.png",
        args.dpi,
        sequential_cmap,
        Normalize(vmin=0.0, vmax=1.0),
        colorbar_ticks=(0.0, 0.5, 1.0),
    )

    print("Added target_protection_matrix.png and normalized weight visualization.")
    print(
        "Displayed channels (one-based, shared order): {}".format(
            ", ".join(str(int(index) + 1) for index in indices)
        )
    )


def draw_matrix(ax, matrix, title, cmap, norm=None, annotate_binary=False):
    image = ax.imshow(matrix, cmap=cmap, norm=norm, interpolation="nearest")
    ax.set_title(title, fontsize=7.0, pad=3.0)
    ax.set_xticks([])
    ax.set_yticks([])
    for spine in ax.spines.values():
        spine.set_visible(False)
    if annotate_binary and matrix.shape[0] <= 8:
        for row in range(matrix.shape[0]):
            for column in range(matrix.shape[1]):
                value = int(matrix[row, column] > 0.5)
                ax.text(
                    column,
                    row,
                    str(value),
                    ha="center",
                    va="center",
                    fontsize=4.6,
                    color="white" if value else "#5A5A5A",
                )
    return image


def add_axis_arrow(fig, source_ax, target_ax, source_y=0.5, target_y=0.5):
    from matplotlib.patches import FancyArrowPatch

    source = source_ax.get_position()
    target = target_ax.get_position()
    arrow = FancyArrowPatch(
        (source.x1 + 0.006, source.y0 + source_y * source.height),
        (target.x0 - 0.006, target.y0 + target_y * target.height),
        transform=fig.transFigure,
        arrowstyle="-|>",
        mutation_scale=8,
        linewidth=0.8,
        color="#505050",
        shrinkA=0,
        shrinkB=0,
    )
    fig.add_artist(arrow)


def command_plot_concept(args):
    """Draw a schematic mechanism inset; no experimental values are implied."""
    import matplotlib.pyplot as plt
    from matplotlib.colors import BoundaryNorm, ListedColormap, Normalize, LinearSegmentedColormap

    configure_plot_style()

    variation = np.asarray(
        [
            [0.00, 0.12, 0.78, 0.18, 0.08, 0.64],
            [0.12, 0.00, 0.16, 0.70, 0.20, 0.10],
            [0.78, 0.16, 0.00, 0.22, 0.74, 0.14],
            [0.18, 0.70, 0.22, 0.00, 0.11, 0.66],
            [0.08, 0.20, 0.74, 0.11, 0.00, 0.24],
            [0.64, 0.10, 0.14, 0.66, 0.24, 0.00],
        ],
        dtype=np.float64,
    )
    selection = ((variation >= 0.60) & ~np.eye(6, dtype=bool)).astype(float)
    strs = np.asarray([0.86, 0.18, 0.72, 0.12, 0.80, 0.25], dtype=np.float64)
    protection = (1.0 - strs[:, None]) * (1.0 - strs[None, :])
    final_weight = selection * protection

    variation_cmap = LinearSegmentedColormap.from_list(
        "variation_cmap",
        [
            "#FAFBFB",  # 0：接近白色
            "#DCEDEC",  # 淡青色
            "#91C5C1",  # 低饱和青绿
            "#397F7A",  # 高变化
        ],
    )

    weight_cmap = LinearSegmentedColormap.from_list(
        "weight_cmap",
        [
            "#FBFAFC",  # 0：接近白色
            "#E8E1EF",  # 淡紫色
            "#B9A5CC",  # 中等权重
            "#70558C",  # 高权重
        ],
    )
    feature_cmap = LinearSegmentedColormap.from_list(
        "feature_cmap",
        [
            "#275269",  # 低响应：深蓝黑
            "#58879A",
            "#8BB5BE",
            "#BCDBD8",
            "#F5E9B4",  # 高响应：浅黄色
        ],
    )
    fig = plt.figure(figsize=(8.6, 2.8), facecolor="white")
    grid = fig.add_gridspec(
        2,
        4,
        width_ratios=(1.75, 1.0, 1.0, 1.20),
        left=0.04,
        right=0.98,
        top=0.78,
        bottom=0.14,
        wspace=0.95,
        hspace=0.82,
    )

    ax_features = fig.add_subplot(grid[:, 0])
    ax_v = fig.add_subplot(grid[0, 1])
    ax_sparse = fig.add_subplot(grid[1, 1])
    ax_i = fig.add_subplot(grid[0, 2])
    ax_p = fig.add_subplot(grid[1, 2])
    ax_w = fig.add_subplot(grid[:, 3])

    ax_features.set_axis_off()
    ax_features.set_title("Multi-domain features $f_l$", fontsize=7.0, pad=3.0)
    yy, xx = np.mgrid[-1.0:1.0:40j, -1.0:1.0:40j]
    feature_maps = (
        0.35 * (np.sin(4.0 * xx) + 1.0) + np.exp(-((xx + 0.35) ** 2 + yy**2) / 0.08),
        0.30 * (np.cos(5.0 * yy) + 1.0) + np.exp(-((xx - 0.25) ** 2 + (yy + 0.2) ** 2) / 0.05),
        0.25 * (np.sin(3.0 * (xx + yy)) + 1.0) + np.exp(-((xx + 0.05) ** 2 + (yy - 0.35) ** 2) / 0.03),
    )
    labels = ("Current", "Replay $d_1$", "Replay $d_2$")
    feature_positions = [
        [0.02, 0.34, 0.29, 0.40],
        [0.355, 0.34, 0.29, 0.40],
        [0.69, 0.34, 0.29, 0.40],
    ]

    for feature_map, label, position in zip(
        feature_maps,
        labels,
        feature_positions,
    ):
        inset = ax_features.inset_axes(position)

        inset.imshow(
            feature_map,
            cmap=feature_cmap,
            interpolation="bilinear",
        )

        inset.set_xticks([])
        inset.set_yticks([])

        for spine in inset.spines.values():
            spine.set_edgecolor("#D0D5D8")
            spine.set_linewidth(0.6)

        ax_features.text(
            position[0] + position[2] / 2,
            0.27,
            label,
            transform=ax_features.transAxes,
            ha="center",
            va="center",
            fontsize=5.6,
            color="#3F4548",
        )

    draw_matrix(
        ax_v,
        variation,
        "Cross-domain variation $V_l$",
        variation_cmap,
        norm=Normalize(vmin=0.0, vmax=1.0),
    )
    draw_matrix(
        ax_i,
        selection,
        "$k$-means selection $I_l$",
        ListedColormap(["#F2F2F2", "#3676A8"]),
        norm=BoundaryNorm([-0.5, 0.5, 1.5], 2),
        annotate_binary=True,
    )

    sparse_map = 0.07 * (np.sin(5.0 * xx) + 1.0)
    sparse_map += np.exp(-((xx - 0.18) ** 2 + (yy + 0.12) ** 2) / 0.012)
    ax_sparse.imshow(sparse_map, cmap="viridis", interpolation="bilinear")
    ax_sparse.set_title("Sparse response $\\rightarrow r_l$", fontsize=7.0, pad=3.0)
    ax_sparse.set_xticks([])
    ax_sparse.set_yticks([])
    for spine in ax_sparse.spines.values():
        spine.set_visible(False)

    image_p = draw_matrix(
        ax_p,
        protection,
        "$P_l$ (low = protected)",
        "Blues",
        norm=Normalize(vmin=0.0, vmax=1.0),
    )
    image_w = draw_matrix(
        ax_w,
        final_weight,
        "$W_l=I_l\\odot P_l$\ndecorrelation weight",
        weight_cmap,
        norm=Normalize(vmin=0.0, vmax=max(float(final_weight.max()), 1e-6)),
    )
    colorbar = fig.colorbar(image_w, ax=ax_w, fraction=0.055, pad=0.035)
    colorbar.ax.tick_params(labelsize=4.8, length=1.5, width=0.45)
    colorbar.set_label("Penalty weight", fontsize=5.2)
    ax_p.text(
        0.5,
        -0.16,
        "target-sensitive $\\Rightarrow P_l\\downarrow$",
        transform=ax_p.transAxes,
        ha="center",
        fontsize=5.2,
        color="#4D4D4D",
    )

    add_axis_arrow(fig, ax_features, ax_v, source_y=0.72)
    add_axis_arrow(fig, ax_features, ax_sparse, source_y=0.28)
    add_axis_arrow(fig, ax_v, ax_i)
    add_axis_arrow(fig, ax_sparse, ax_p)
    add_axis_arrow(fig, ax_i, ax_w, source_y=0.5, target_y=0.68)
    add_axis_arrow(fig, ax_p, ax_w, source_y=0.5, target_y=0.32)
    fig.text(
        0.04,
        0.96,
        "Schematic T-DVCD mechanism",
        fontsize=8.0,
        fontweight="bold",
        ha="left",
        va="top",
    )
    fig.text(
        0.98,
        0.96,
        "Illustrative matrices; not experimental measurements",
        fontsize=5.2,
        color="#777777",
        ha="right",
        va="top",
    )
    save_png(fig, args.output, args.dpi)


def command_plot_matrices(args):
    """Draw full real V/I/P/W matrices from an exported evidence pack."""
    import matplotlib.pyplot as plt
    from matplotlib.colors import BoundaryNorm, ListedColormap, Normalize, PowerNorm

    configure_plot_style()
    with np.load(str(args.evidence), allow_pickle=False) as pack:
        require_arrays(pack, ("variation", "selection", "protection", "final_weight"))
        variation = np.asarray(pack["variation"], dtype=np.float64)
        selection = np.asarray(pack["selection"], dtype=np.float64)
        protection = np.asarray(pack["protection"], dtype=np.float64)
        final_weight = np.asarray(pack["final_weight"], dtype=np.float64)

    if not (
        variation.shape == selection.shape == protection.shape == final_weight.shape
        and variation.ndim == 2
        and variation.shape[0] == variation.shape[1]
    ):
        raise ValueError("V, I, P, and W must be square matrices with the same shape.")

    indices = select_heatmap_channels(variation, args.max_heatmap_channels)
    if args.channel_order == "variation":
        local_scores = variation[np.ix_(indices, indices)].mean(axis=1)
        indices = indices[np.argsort(-local_scores)]

    matrices = [
        variation[np.ix_(indices, indices)],
        selection[np.ix_(indices, indices)],
        protection[np.ix_(indices, indices)],
        final_weight[np.ix_(indices, indices)],
    ]
    positive_v = matrices[0][matrices[0] > 0]
    vmax_v = float(matrices[0].max()) if matrices[0].size else 1.0
    vmax_w = float(matrices[3].max()) if matrices[3].size else 1.0
    if positive_v.size == 0:
        vmax_v = 1.0
    if vmax_w <= 0:
        vmax_w = 1.0

    fig, axes = plt.subplots(1, 4, figsize=(7.2, 2.05), facecolor="white")
    specifications = (
        ("$V_l$\nCross-domain variation", "magma", PowerNorm(0.38, vmin=0.0, vmax=vmax_v)),
        (
            "$I_l$\nHigh-variation selection",
            ListedColormap(["#F2F2F2", "#3676A8"]),
            BoundaryNorm([-0.5, 0.5, 1.5], 2),
        ),
        ("$P_l$\nLow = stronger protection", "Blues", Normalize(vmin=0.0, vmax=1.0)),
        ("$W_l=I_l\\odot P_l$\nFinal penalty weight", "magma", PowerNorm(0.38, vmin=0.0, vmax=vmax_w)),
    )
    images = []
    for ax, matrix, (title, cmap, norm) in zip(axes, matrices, specifications):
        images.append(draw_matrix(ax, matrix, title, cmap, norm=norm))
        ax.set_xlabel("Channel", fontsize=5.5, labelpad=2.0)
        if ax is axes[0]:
            ax.set_ylabel("Channel", fontsize=5.5, labelpad=2.0)

    for axis_index in (0, 2, 3):
        colorbar = fig.colorbar(
            images[axis_index],
            ax=axes[axis_index],
            fraction=0.050,
            pad=0.025,
        )
        colorbar.ax.tick_params(labelsize=4.7, length=1.4, width=0.45)
    axes[1].text(
        0.5,
        -0.12,
        "grey: 0   blue: 1",
        transform=axes[1].transAxes,
        ha="center",
        fontsize=5.0,
        color="#4D4D4D",
    )
    footer = "Full symmetric matrices"
    if args.channel_order == "variation":
        footer += "; channels reordered by mean variation for display"
    fig.text(0.5, 0.025, footer, ha="center", fontsize=5.2, color="#5A5A5A")
    fig.subplots_adjust(left=0.045, right=0.985, top=0.82, bottom=0.18, wspace=0.55)
    save_png(fig, args.output, args.dpi)


def target_circle(mask):
    ys, xs = np.nonzero(mask)
    if not len(xs):
        return None
    center_x = float(xs.mean())
    center_y = float(ys.mean())
    radius = max(3.0, 0.5 * max(float(xs.max() - xs.min()), float(ys.max() - ys.min())) + 2.0)
    return center_x, center_y, radius


def command_plot_response(args):
    """Draw paired raw-probability response maps with a shared scale per case."""
    import matplotlib.pyplot as plt
    from matplotlib.colors import PowerNorm
    from matplotlib.patches import Circle

    if not 0.05 <= args.gamma <= 1.0:
        raise ValueError("gamma must be in [0.05, 1.0].")
    configure_plot_style()
    with np.load(str(args.evidence), allow_pickle=False) as pack:
        require_arrays(
            pack,
            ("show_domains", "show_ids", "show_gt", "show_dvcd", "show_tdvcd"),
        )
        show_domains = np.asarray(pack["show_domains"]).astype(str)
        show_ids = np.asarray(pack["show_ids"]).astype(str)
        gt_name = "show_anchor_gt" if "show_anchor_gt" in pack else "show_gt"
        gt = np.asarray(pack[gt_name]) > 0
        dvcd = np.asarray(pack["show_dvcd"], dtype=np.float64)
        tdvcd = np.asarray(pack["show_tdvcd"], dtype=np.float64)

    if dvcd.shape != tdvcd.shape or dvcd.shape != gt.shape or dvcd.ndim != 3:
        raise ValueError("Response arrays and GT must share shape N x H x W.")
    if len(show_domains) != dvcd.shape[0] or len(show_ids) != dvcd.shape[0]:
        raise ValueError("Showcase metadata length does not match response maps.")

    number_showcases = dvcd.shape[0]
    fig, axes = plt.subplots(
        2,
        number_showcases,
        figsize=(max(3.5, 2.15 * number_showcases), 3.25),
        squeeze=False,
        facecolor="white",
    )
    row_specs = ((dvcd, "DVCD\nw/o STRS"), (tdvcd, "DVCD\n+ STRS"))
    for column in range(number_showcases):
        paired_max = float(max(dvcd[column].max(), tdvcd[column].max()))
        paired_max = max(paired_max, 1e-6)
        norm = PowerNorm(gamma=args.gamma, vmin=0.0, vmax=paired_max)
        column_axes = []
        image = None
        circle_spec = target_circle(gt[column])
        for row, (arrays, row_label) in enumerate(row_specs):
            ax = axes[row, column]
            column_axes.append(ax)
            image = ax.imshow(
                arrays[column],
                cmap="viridis",
                norm=norm,
                interpolation="nearest",
            )
            if circle_spec is not None:
                center_x, center_y, radius = circle_spec
                ax.add_patch(
                    Circle(
                        (center_x, center_y),
                        radius,
                        fill=False,
                        edgecolor="#E64B35",
                        linewidth=0.9,
                    )
                )
                target_value = float(arrays[column][gt[column]].mean())
                ax.text(
                    0.97,
                    0.96,
                    "$p_{{GT}}$={:.3g}".format(target_value),
                    transform=ax.transAxes,
                    ha="right",
                    va="top",
                    fontsize=5.0,
                    color="white",
                    bbox={"facecolor": "black", "alpha": 0.48, "edgecolor": "none", "pad": 1.2},
                )
            ax.set_xticks([])
            ax.set_yticks([])
            for spine in ax.spines.values():
                spine.set_visible(False)
            if row == 0:
                ax.set_title(
                    "{}\n{}".format(
                        DOMAIN_LABELS.get(show_domains[column], show_domains[column]),
                        show_ids[column],
                    ),
                    fontsize=6.3,
                    pad=2.5,
                )
            if column == 0:
                ax.set_ylabel(row_label, fontsize=6.2, labelpad=4.0)

        colorbar = fig.colorbar(
            image,
            ax=column_axes,
            fraction=0.034,
            pad=0.018,
            aspect=20,
        )
        colorbar.ax.tick_params(labelsize=4.7, length=1.4, width=0.45)
        colorbar.set_label("Probability", fontsize=5.0, labelpad=2.0)

    fig.text(0.012, 0.965, "b", fontsize=8.5, fontweight="bold", ha="left", va="top")
    fig.text(
        0.5,
        0.965,
        "Target probability-response maps",
        fontsize=7.8,
        ha="center",
        va="top",
    )
    fig.text(
        0.5,
        0.025,
        "Raw probabilities; paired methods share each column's scale; PowerNorm $\\gamma={:.2f}$".format(
            args.gamma
        ),
        ha="center",
        fontsize=5.1,
        color="#555555",
    )
    fig.subplots_adjust(left=0.075, right=0.965, top=0.83, bottom=0.11, wspace=0.34, hspace=0.08)
    save_png(fig, args.output, args.dpi)


def plot_metric_panel(
    ax,
    metric_domains,
    dvcd_values,
    tdvcd_values,
    ylabel,
    higher_is_better,
    domain_order,
    bootstrap_repetitions,
    seed,
):
    import matplotlib.pyplot as plt

    colors = ("#7884B4", "#9A4D8E")
    rng = np.random.default_rng(seed)
    plotted_values = []
    x_positions = np.arange(len(domain_order), dtype=float)

    for domain_index, domain in enumerate(domain_order):
        keep = metric_domains == domain
        dvcd = np.asarray(dvcd_values[keep], dtype=np.float64)
        tdvcd = np.asarray(tdvcd_values[keep], dtype=np.float64)
        if not len(dvcd):
            continue
        plotted_values.extend((dvcd, tdvcd))
        positions = (domain_index - 0.16, domain_index + 0.16)
        parts = ax.violinplot(
            [dvcd, tdvcd],
            positions=positions,
            widths=0.26,
            showmeans=False,
            showmedians=False,
            showextrema=False,
        )
        for body, color in zip(parts["bodies"], colors):
            body.set_facecolor(color)
            body.set_edgecolor(color)
            body.set_alpha(0.18)

        boxes = ax.boxplot(
            [dvcd, tdvcd],
            positions=positions,
            widths=0.12,
            patch_artist=True,
            showfliers=False,
            medianprops={"color": "#272727", "linewidth": 0.9},
            whiskerprops={"color": "#606060", "linewidth": 0.65},
            capprops={"color": "#606060", "linewidth": 0.65},
            boxprops={"linewidth": 0.65, "edgecolor": "#606060"},
        )
        for box, color in zip(boxes["boxes"], colors):
            box.set_facecolor(color)
            box.set_alpha(0.55)

        for values, position, color in zip((dvcd, tdvcd), positions, colors):
            if len(values) > 120:
                display_indices = np.sort(rng.choice(len(values), size=120, replace=False))
                display_values = values[display_indices]
            else:
                display_values = values
            jitter = rng.uniform(-0.045, 0.045, size=len(display_values))
            ax.scatter(
                position + jitter,
                display_values,
                s=4.5,
                color=color,
                alpha=0.42,
                edgecolors="none",
                rasterized=True,
                zorder=3,
            )

        if len(dvcd) <= 40:
            for left_value, right_value in zip(dvcd, tdvcd):
                ax.plot(
                    positions,
                    (left_value, right_value),
                    color="#A8A8A8",
                    linewidth=0.35,
                    alpha=0.35,
                    zorder=1,
                )

        improvement = tdvcd - dvcd if higher_is_better else dvcd - tdvcd
        center, low, high = bootstrap_ci(
            improvement, bootstrap_repetitions, seed + domain_index
        )
        if np.isfinite(low):
            annotation = "Δ={:.3f}\n[{:.3f}, {:.3f}]".format(center, low, high)
        else:
            annotation = "Δ={:.3f}".format(center)
        ax.text(
            domain_index,
            0.985,
            annotation,
            transform=ax.get_xaxis_transform(),
            ha="center",
            va="top",
            fontsize=5.3,
            color="#4D4D4D",
        )

    labels = []
    for domain in domain_order:
        count = int(np.sum(metric_domains == domain))
        labels.append("{}\n$n={}$".format(DOMAIN_LABELS.get(domain, domain), count))
    ax.set_xticks(x_positions)
    ax.set_xticklabels(labels)
    ax.set_ylabel(ylabel)
    ax.tick_params(axis="both", labelsize=6.2, length=2.5, width=0.6)
    ax.grid(axis="y", color="#D8D8D8", linewidth=0.45, alpha=0.7)
    ax.set_axisbelow(True)
    if higher_is_better:
        ax.axhline(0.0, color="#A8A8A8", linewidth=0.55, linestyle="--", zorder=0)
    if plotted_values:
        all_values = np.concatenate(plotted_values)
        value_range = max(float(all_values.max() - all_values.min()), 1e-3)
        ax.set_ylim(float(all_values.min() - 0.08 * value_range), float(all_values.max() + 0.28 * value_range))
    for spine in ("top", "right"):
        ax.spines[spine].set_visible(False)
    for spine in ("bottom", "left"):
        ax.spines[spine].set_linewidth(0.65)

    return [
        plt.Line2D([0], [0], marker="o", color="none", markerfacecolor=colors[0], markersize=5, label="DVCD"),
        plt.Line2D([0], [0], marker="o", color="none", markerfacecolor=colors[1], markersize=5, label="DVCD + STRS"),
    ]


def command_plot(args):
    import matplotlib.pyplot as plt

    configure_plot_style()

    with np.load(str(args.evidence), allow_pickle=False) as pack:
        validate_evidence_pack(pack)
        variation = np.asarray(pack["variation"])
        selection = np.asarray(pack["selection"])
        metric_domains = np.asarray(pack["metric_domains"]).astype(str)
        show_domains = np.asarray(pack["show_domains"]).astype(str)
        show_ids = np.asarray(pack["show_ids"]).astype(str)

        fig = plt.figure(figsize=(7.2, 4.65), facecolor="white")
        grid = fig.add_gridspec(
            2,
            6,
            height_ratios=(1.18, 1.0),
            left=0.075,
            right=0.985,
            top=0.965,
            bottom=0.115,
            wspace=0.72,
            hspace=0.46,
        )

        ax_a = fig.add_subplot(grid[0, :2])
        channel_indices = select_heatmap_channels(variation, args.max_heatmap_channels)
        heat = variation[np.ix_(channel_indices, channel_indices)]
        selected = selection[np.ix_(channel_indices, channel_indices)] > 0.5
        lower_triangle = np.tril(np.ones_like(heat, dtype=bool), k=0)
        masked_heat = np.ma.array(heat, mask=lower_triangle)
        image_a = ax_a.imshow(masked_heat, cmap="magma", interpolation="nearest")
        selected_y, selected_x = np.nonzero(selected & ~lower_triangle)
        ax_a.scatter(
            selected_x,
            selected_y,
            s=4.5,
            facecolors="none",
            edgecolors="#22D7E6",
            linewidths=0.32,
            rasterized=True,
        )
        ax_a.set_title("Post-hoc domain-variant relations", fontsize=7.2, pad=4.0)
        ax_a.set_xlabel("Channel")
        ax_a.set_ylabel("Channel")
        last = len(channel_indices) - 1
        tick_positions = sorted(set((0, last // 2, last)))
        ax_a.set_xticks(tick_positions)
        ax_a.set_yticks(tick_positions)
        ax_a.set_xticklabels([str(channel_indices[i] + 1) for i in tick_positions])
        ax_a.set_yticklabels([str(channel_indices[i] + 1) for i in tick_positions])
        ax_a.tick_params(length=2.0, width=0.55, labelsize=5.8)
        for spine in ax_a.spines.values():
            spine.set_visible(False)
        colorbar_a = fig.colorbar(image_a, ax=ax_a, fraction=0.047, pad=0.025)
        colorbar_a.ax.tick_params(labelsize=5.2, length=1.8, width=0.5)
        colorbar_a.set_label("Cross-domain variation $V_l$", fontsize=5.7)
        ax_a.text(
            0.0,
            -0.19,
            "Cyan outlines: selected relations ($I_l=1$)",
            transform=ax_a.transAxes,
            fontsize=5.5,
            color="#4D4D4D",
            ha="left",
        )
        add_panel_label(ax_a, "a")

        number_showcases = len(show_domains)
        image_grid = grid[0, 2:].subgridspec(
            2, number_showcases, wspace=0.055, hspace=0.055
        )
        probability_axes = []
        image_b = None
        for row_index, (array_name, row_label) in enumerate(
            (("show_dvcd", "DVCD"), ("show_tdvcd", "DVCD + STRS"))
        ):
            arrays = np.asarray(pack[array_name])
            for column_index in range(number_showcases):
                ax = fig.add_subplot(image_grid[row_index, column_index])
                probability_axes.append(ax)
                image_b = ax.imshow(
                    arrays[column_index], cmap="inferno", vmin=0.0, vmax=1.0, interpolation="nearest"
                )
                gt = np.asarray(pack["show_gt"])[column_index] > 0
                if gt.any():
                    ax.contour(gt.astype(float), levels=[0.5], colors=["#22D7E6"], linewidths=0.7)
                ax.set_xticks([])
                ax.set_yticks([])
                ax.set_facecolor("black")
                for spine in ax.spines.values():
                    spine.set_visible(False)
                if row_index == 0:
                    ax.set_title(
                        "{}\n{}".format(DOMAIN_LABELS.get(show_domains[column_index], show_domains[column_index]), show_ids[column_index]),
                        fontsize=5.8,
                        pad=2.0,
                    )
                if column_index == 0:
                    ax.set_ylabel(row_label, fontsize=6.2, labelpad=3.5)

        if probability_axes:
            add_panel_label(probability_axes[0], "b")
            probability_axes[0].text(
                0.0,
                1.26,
                "Target-response preservation",
                transform=probability_axes[0].transAxes,
                fontsize=7.2,
                ha="left",
                va="bottom",
            )
            colorbar_b = fig.colorbar(
                image_b, ax=probability_axes, fraction=0.018, pad=0.012, aspect=22
            )
            colorbar_b.ax.tick_params(labelsize=5.2, length=1.8, width=0.5)
            colorbar_b.set_label("Target probability", fontsize=5.7)

        metric_grid = grid[1, :].subgridspec(1, 2, wspace=0.28)
        ax_c1 = fig.add_subplot(metric_grid[0, 0])
        ax_c2 = fig.add_subplot(metric_grid[0, 1])
        domain_order = [domain for domain in DOMAIN_ORDER if np.any(metric_domains == domain)]
        extra_domains = [domain for domain in np.unique(metric_domains) if domain not in domain_order]
        domain_order.extend(extra_domains)

        legend_handles = plot_metric_panel(
            ax_c1,
            metric_domains,
            np.asarray(pack["margin_dvcd"]),
            np.asarray(pack["margin_tdvcd"]),
            "Target–background response margin",
            True,
            domain_order,
            args.bootstrap,
            args.seed,
        )
        plot_metric_panel(
            ax_c2,
            metric_domains,
            np.asarray(pack["false_dvcd"]),
            np.asarray(pack["false_tdvcd"]),
            "Background response (99.9th percentile)",
            False,
            domain_order,
            args.bootstrap,
            args.seed + 101,
        )
        add_panel_label(ax_c1, "c")
        ax_c1.set_title("Target signal retained", fontsize=7.2, pad=4.0)
        ax_c2.set_title("Background response reduced", fontsize=7.2, pad=4.0)
        fig.legend(
            handles=legend_handles,
            loc="lower center",
            bbox_to_anchor=(0.5, 0.018),
            ncol=2,
            fontsize=6.3,
            handletextpad=0.4,
            columnspacing=1.4,
        )

        output_path = Path(args.output)
        if output_path.suffix.lower() != ".png":
            raise ValueError("Only PNG output is supported; use an output path ending in .png.")
        output_path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(
            str(output_path),
            dpi=args.dpi,
            bbox_inches="tight",
            pad_inches=0.035,
            facecolor="white",
        )
        plt.close(fig)
        print("Saved PNG figure: {}".format(output_path))


def build_parser():
    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest="command")

    export_parser = subparsers.add_parser("export", help="Export real model evidence to NPZ.")
    export_parser.add_argument("--repo-root", default=".")
    export_parser.add_argument("--data-root", required=True)
    export_parser.add_argument(
        "--without-tdvcd-checkpoint", dest="dvcd_checkpoint", required=True
    )
    export_parser.add_argument(
        "--cp-dvcd-checkpoint", dest="tdvcd_checkpoint", required=True
    )
    export_parser.add_argument("--showcase-manifest", required=True)
    export_parser.add_argument(
        "--output", default="outputs/tdvcd_strs/evidence.npz"
    )
    export_parser.add_argument(
        "--domain-order", dest="domains", nargs="+", default=list(DOMAIN_ORDER)
    )
    export_parser.add_argument("--split-file", default="splits/test.txt")
    export_parser.add_argument("--suffix", default=".png")
    export_parser.add_argument("--feature-layer", default="x2_0")
    export_parser.add_argument("--channel-size", default="three")
    export_parser.add_argument("--backbone", default="resnet_18")
    export_parser.add_argument("--deep-supervision", type=parse_bool, default=True)
    export_parser.add_argument("--device", default="auto")
    export_parser.add_argument("--roi-size", type=int, default=64)
    export_parser.add_argument("--ring-radius", type=int, default=8)
    export_parser.add_argument("--kmeans-k", type=int, default=3)
    export_parser.add_argument("--fallback-ratio", type=float, default=0.5)
    export_parser.add_argument("--eps", type=float, default=1e-5)
    export_parser.add_argument("--max-samples-per-domain", type=int, default=0)
    export_parser.add_argument("--progress-every", type=int, default=100)
    export_parser.set_defaults(func=command_export)

    plot_parser = subparsers.add_parser("plot", help="Build the three-panel PNG figure.")
    plot_parser.add_argument("--evidence", default="outputs/tdvcd_strs/evidence.npz")
    plot_parser.add_argument("--output", default="outputs/tdvcd_strs/mechanism.png")
    plot_parser.add_argument("--dpi", type=int, default=600)
    plot_parser.add_argument("--max-heatmap-channels", type=int, default=64)
    plot_parser.add_argument("--bootstrap", type=int, default=2000)
    plot_parser.add_argument("--seed", type=int, default=42)
    plot_parser.set_defaults(func=command_plot)

    concept_parser = subparsers.add_parser(
        "plot-concept",
        help="Build a schematic V/I/P/W mechanism inset (no evidence pack required).",
    )
    concept_parser.add_argument("--output", default="outputs/tdvcd_strs/concept.png")
    concept_parser.add_argument("--dpi", type=int, default=600)
    concept_parser.set_defaults(func=command_plot_concept)

    matrices_parser = subparsers.add_parser(
        "plot-matrices",
        help="Build full real V/I/P/W heatmaps from an evidence pack.",
    )
    matrices_parser.add_argument("--evidence", default="outputs/tdvcd_strs/evidence.npz")
    matrices_parser.add_argument("--output", default="outputs/tdvcd_strs/matrices.png")
    matrices_parser.add_argument("--dpi", type=int, default=600)
    matrices_parser.add_argument("--max-heatmap-channels", type=int, default=32)
    matrices_parser.add_argument(
        "--channel-order",
        choices=("variation", "original"),
        default="variation",
        help="Reorder channels for display or preserve original indices.",
    )
    matrices_parser.set_defaults(func=command_plot_matrices)

    framework_parser = subparsers.add_parser(
        "plot-framework-matrices",
        help=(
            "Write four AAAI-sized PNG assets: platform covariance, "
            "cross-platform variation, high-variation mask, and final weight."
        ),
    )
    framework_parser.add_argument(
        "--evidence",
        default="outputs/tdvcd_strs/evidence.npz",
    )
    framework_parser.add_argument(
        "--output-dir",
        default="outputs/tdvcd_strs/framework_matrices",
    )
    framework_parser.add_argument("--dpi", type=int, default=600)
    framework_parser.add_argument(
        "--channels",
        type=int,
        default=12,
        help="Number of consistently ordered channels shown in every matrix.",
    )
    framework_parser.add_argument(
        "--channel-order",
        choices=("variation", "original"),
        default="variation",
        help=(
            "Order selected channels by displayed variation or preserve "
            "their original feature-channel order."
        ),
    )
    framework_parser.set_defaults(func=command_plot_framework_matrices)

    response_parser = subparsers.add_parser(
        "plot-response",
        help="Build matched w/o STRS and +STRS probability-response maps.",
    )
    response_parser.add_argument("--evidence", default="outputs/tdvcd_strs/evidence.npz")
    response_parser.add_argument("--output", default="outputs/tdvcd_strs/probability_response.png")

    response_parser.add_argument("--dpi", type=int, default=600)
    response_parser.add_argument(
        "--gamma",
        type=float,
        default=0.35,
        help="PowerNorm gamma used equally for both methods in every case.",
    )
    response_parser.set_defaults(func=command_plot_response)
    return parser


def main():
    parser = build_parser()
    args = parser.parse_args()
    if not hasattr(args, "func"):
        parser.print_help()
        return 2
    args.func(args)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

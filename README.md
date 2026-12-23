<h1 align="center">Rethinking Domain-Incremental Learning for IRSTD: A Cross-Platform Domain-Variant Channel Decorrelation Method</h1>

<p align="center">
  <strong>AAAI 2027</strong><br>
  Yuji Wang, Ruojing Li, Xiangqian Liu, Rixiang Ni, Zhengxing Long,<br>
  Yan Zhang, Boyang Li<sup>*</sup>, Hao Chang<sup>*</sup><br>
  National University of Defense Technology<br>
  <sup>*</sup> Corresponding authors
</p>

<p align="center">
  <a href="https://arxiv.org/submit/8573768/view">Full paper · arXiv submission preview</a> &nbsp; (author access may be required)<br>
  <a href="#contributions">Contributions</a> ·
  <a href="#irstd-cp-dataset">Dataset</a> ·
  <a href="#training">Training</a> ·
  <a href="#evaluation">Evaluation</a> ·
  <a href="#qualitative-results">Results</a>
</p>

Official PyTorch implementation of **CP-DVCD** for cross-platform domain-incremental learning (**CP-DIL**) in infrared small target detection.

## Overview

How can a detector learn to recognize small infrared targets from a new platform while retaining what it learned on earlier platforms? We study this question across land, space, and air, where sensors, wavebands, and viewing geometries vary.

<p align="center">
  <img src="figures/motivation.png" width="540" alt="Dataset-level and cross-platform domain-incremental learning compared across observation platforms">
</p>

## Contributions

- We rethink domain-incremental learning for infrared small target detection and propose a novel **Cross-Platform Domain-Variant Channel Decorrelation (CP-DVCD)** method.

- We design the **CDAR replay strategy** and the **T-DVCD feature constraint**. CDAR allocates replay slots by detection difficulty across complexity levels and among platforms within each level, while T-DVCD selectively decorrelates domain-variant channel relations under the guidance of the STRS measures.

- We conduct experiments on three observation platforms, namely **land-, air-, and space-based platforms**. Extensive experiments under multiple domain arrival orders demonstrate that CP-DVCD effectively alleviates historical-domain forgetting while maintaining strong adaptation to newly arriving platforms.

<p align="center">
  <img src="figures/overview.png" width="100%" alt="CP-DVCD architecture showing CDAR replay selection and T-DVCD channel decorrelation">
</p>

## Setup

We used Python 3.8, PyTorch 1.11.0, and CUDA 11.3. Run the commands below from the repository root in a Python environment with a compatible NVIDIA GPU.

```bash
python -m pip install -r requirements.txt
```

## IRSTD-CP dataset

Obtain the WideIRSTD images and masks from the original provider. This repository includes [fixed split lists](data/splits/irstd_cp/seed_42) and a preparation script. See [dataset.txt](dataset.txt) for the source, directory layout, and integrity checks.

| Platform | Train | Validation | Test | Total |
|:---|---:|---:|---:|---:|
| Land | 1,000 | 140 | 290 | 1,430 |
| Space | 1,000 | 140 | 290 | 1,430 |
| Air | 1,000 | 140 | 290 | 1,430 |
| **Total** | **3,000** | **420** | **870** | **4,290** |

```bash
python data/prepare_irstd_cp.py --source-root /path/to/WideIRSTD --output-root dataset
```

## Training

For Sequence I, the detector learns **Land → Space → Air**. The commands below use **2027 as an example run seed**. The data splits stay fixed across runs. The paper reports results from the original experiments. This example is a separate run and may yield different scores.

```bash
python scripts/run_sequence.py --data-root dataset --experiment-name example-seed2027 --seed 2027
```

## Evaluation

Compute the random-initialization baseline for forward transfer, then evaluate all three stages using the same domain order and run seed.

```bash
python analysis/random_initialization_fwt.py --data-root dataset --domain-order land space air \
  --seed 2027 --output-dir outputs/example-seed2027/fwt

python scripts/evaluate_sequence.py --data-root dataset --run-dir outputs/example-seed2027 \
  --seed 2027 --fwt-baseline-json outputs/example-seed2027/fwt/random_init_bj_seed2027_summary.json
```

The evaluator selects checkpoints by validation performance at each stage. The paper's main CP-DVCD result for Sequence I uses the **final epoch of stage 3**. See [experiment.txt](experiment.txt) for that evaluation command, other domain orders, and ablations.

## Qualitative results

<p align="center">
  <img src="figures/qualitative_results.png" width="680" alt="Qualitative detection results for fine-tuning, Active-DDC, and CP-DVCD on Land, Space, and Air">
</p>

Red boxes mark ground-truth targets. Red, green, and orange circles indicate true positives, false positives, and false negatives, respectively.

## Citation

```bibtex
@inproceedings{wang2027cpdvcd,
  title = {Rethinking Domain-Incremental Learning for {IRSTD}: A Cross-Platform Domain-Variant Channel Decorrelation Method},
  author = {Wang, Yuji and Li, Ruojing and Liu, Xiangqian and Ni, Rixiang and Long, Zhengxing and Zhang, Yan and Li, Boyang and Chang, Hao},
  booktitle = {Proceedings of the AAAI Conference on Artificial Intelligence},
  year = {2027}
}
```

## Acknowledgments

We thank the authors of DNA-Net and WideIRSTD for their contributions to infrared small target detection.

## Contact

For code questions, please open a GitHub issue. For research inquiries, contact [Yuji Wang](mailto:wangyuji@nudt.edu.cn), [Boyang Li](mailto:liboyang20@nudt.edu.cn), or [Hao Chang](mailto:changhao281@nudt.edu.cn).

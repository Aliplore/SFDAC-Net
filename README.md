# SAM-Guided Frequency Domain Adaptive Calibration for Cross-Domain Few-Shot Image Segmentation

## Introduction
Cross-domain few-shot semantic segmentation aims to enable models to generalize from a source domain to a target domain with significant distribution shifts using only a few labeled samples. This paper proposes a novel algorithm named SFADC-Net (SAM-Guided Frequency Domain Adaptive Calibration for Cross-Domain Few-Shot Image Segmentation), which effectively integrates frequency domain adaptation with SAM priors to enhance cross-domain generalization.

## 1. Dataset Preparation

### Source Domain
**PASCAL VOC2012:**
Download link:
`wget http://host.robots.ox.ac.uk/pascal/VOC/voc2012/VOCtrainval_11-May-2012.tar`

Extended annotations (SDS extended mask annotations):
[Google Drive Download](https://drive.google.com/file/d/10zxG2VExoEZUeyQl_uXga2OWHjGeZaf2/view?usp=sharing)

### Target Domains
- **Deepglobe**: [Homepage](http://deepglobe.org/) | [Kaggle Direct](https://www.kaggle.com/datasets/balraj98/deepglobe-land-cover-classification-dataset)
- **ISIC2018**: [Homepage](http://challenge2018.isic-archive.com) | [Requires Login](https://challenge.isic-archive.com/data#2018)
- **Chest X-ray**: [Paper Home](https://www.ncbi.nlm.nih.gov/pmc/articles/PMC4256233/) | [Kaggle Download](https://www.kaggle.com/datasets/nikhilpandey360/chest-xray-masks-and-labels)
- **FSS-1000**: [GitHub](https://github.com/HKUSTCV/FSS-1000) | [Google Drive](https://drive.google.com/file/d/16TgqOeI_0P41Eh3jWQlxlRXG9KIqtMgI/view)
- **Verse2D**: Baidu Pan Direct: [Link](https://pan.baidu.com/s/1ycLbvbdZ4Czw224qRiVN1Q) Password: `zchh`

## 2. Pre-trained Models
Download pre-trained ResNet backbone and SAM model weights:
Baidu Pan link: [https://pan.baidu.com/s/1dcfxUFJwkGbEoqFj0GbLZg](https://pan.baidu.com/s/1dcfxUFJwkGbEoqFj0GbLZg) Extraction code: `sdam`

## 3. Generate SAM Masks
Before training, generate SAM masks for each dataset (generated once and stored locally). Run:
```bash
python generate_mask.py
```
> Note: You can also obtain preprocessed data for steps 1 and 4 via the provided data package(Link:).

## 4. File Structure
```
SFADC-Net
├── data/
├── dataset/
├── extractmasks/
├── model/
├── segment_anything/
├── util/
├── finetune.py
├── SAM2pred.py
├── test_plot.py
└── train_GradA.py
```

## 5. Running Commands

**Training (base model):**
```bash
python train_GradA.py --batch-size 6 --accumulation-steps 2
```

**Fine-tuning (few-shot adaptation):**
```bash
python finetune.py --dataset fss --batch-size 6 --accumulation-steps 2 --shot 1
```

**Testing and Visualization:**
```bash
python test_plot.py --dataset fss --vis True
```

Hyperparameters can be adjusted based on hardware. If GPU memory is limited, reduce `--batch-size` and increase `--accumulation-steps`. All experiments were conducted on a single **NVIDIA RTX A5000 (24GB)** GPU.

📌 **Download our trained models:** We provide the averaged checkpoint (over 5 runs) for evaluation. [Model download link (Link：)] .

## Acknowledgements & Citations
This implementation is built upon GPRN and Segment Anything. We thank the following outstanding contributions:

[1] S.F. Peng, G. Sun, Y. Li, et al. Sam-aware graph prompt reasoning network for cross-domain few-shot segmentation. *Proceedings of the AAAI Conference on Artificial Intelligence*, 2025, 39(6): 6488-6496.

[2] A. Kirillov, E. Mintun, N. Ravi, et al. Segment anything. *Proceedings of the IEEE/CVF International Conference on Computer Vision*, 2023: 4015-4026.

[3] Q. Fan, W. Pei, Y. W. Tai et al. Self-support few-shot semantic segmentation. *European Conference on Computer Vision*, 2022: 701-719.
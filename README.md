# Learning Where to Grasp: Pixel-wise Robotic Grasp Detection from RGB-D Images

APS360 (Applied Fundamentals of Deep Learning, University of Toronto) final project.

A small fully-convolutional network (1.80 M parameters) takes a 224×224 RGB-D crop of an object on a table. For every pixel it predicts four maps:
- grasp quality *Q*;
- the grasp angle, encoded as cos 2θ and sin 2θ;
- the gripper opening width.

The best grasp is taken at the arg-max of the smoothed *Q* map. A grasp counts as correct under the standard rectangle metric: its angle is within 30° of a labelled grasp and the rectangle overlap (IoU) is at least 0.25.

The final report is [docs/final_report/main.tex](docs/final_report/main.tex). Its figures are in [docs/final_report/fig/](docs/final_report/fig/).

## Results

**Cornell Grasping Dataset, held-out test set.** In the object-wise split, the test objects never appear in training.

| Method | Object-wise test | Image-wise test |
|---|---|---|
| PCA heuristic baseline | 69.5% | 78.8% |
| **Our network (RGB-D, cosine LR)** | **82.0%** | 81.1% |
| Same network, 3 seeds (mean ± std) | 84.6% ± 1.8 | – |

Inference takes 7.3 ms per image. Training (50 epochs) takes about 12 minutes on one GPU.

**New data: OCID-Grasp**, recorded by another lab with a different sensor and viewpoint, in cluttered scenes:
- The data is split by scene, so no test scene is ever used for training, epoch selection or tuning.
- Settings were copied from the Cornell model before any test results were seen.
- Each model was evaluated on the test scenes once.

| Model | OCID, told which object | OCID, any object | Cornell object-wise test |
|---|---|---|---|
| PCA baseline | 64.4% | 33.9% | 69.5% |
| Cornell-only network (no retraining) | 20.6% | 33.3% | 82.0% |
| Trained on OCID from scratch | 81.6% | 90.4% | 66.4% |
| Cornell model fine-tuned on OCID | 76.6% | 89.5% | 61.7% |
| **Joint model (Cornell + OCID)** | **85.5%** | **94.8%** | **89.8%** |

The joint model was added after the other runs, so the Cornell sections of the report still present the Cornell-only model as the final model. Choosing the joint model after seeing its test scores would mean selecting on the test set.

## Repository layout

```
src/grasp/            the package
  data/               Cornell and OCID readers, depth cleaning, cropping, label maps, splits, augmentation
  models/gcnet.py     the network (encoder, residual blocks, decoder, four output heads)
  baseline.py         PCA heuristic baseline
  train.py            training loop (python -m grasp.train)
  postprocess.py      maps -> grasp rectangle
  metrics.py          rectangle metric (angle + IoU)
  evaluate.py         accuracy with Wilson 95% confidence intervals
configs/              one YAML file per dataset and per experiment
scripts/              preprocessing, evaluation and report-asset scripts
slurm/train.sbatch    cluster training job (resumes from the last checkpoint)
tests/                unit tests for label maps and the metric
docs/                 proposal, progress report, final report source, course rubrics
```

`data/`, `runs/` and `checkpoints/` are git-ignored, so neither datasets nor trained weights are in the repo.

## Setup

```bash
conda env create -f environment.yml      # Python 3.11, PyTorch, OpenCV, shapely, ...
conda activate grasp
pip install -e .
pytest                                    # label-map and metric tests
```

The code runs on CUDA, Apple MPS or CPU, and picks the device automatically.

## Data

1. **Cornell.** Download the Kaggle mirror `oneoneliu/cornell-grasp` into `data/cornell/raw/` (folders `01`–`10`). Place the object-id file `z.txt` from the original `processedData.zip` at `data/cornell/processed_orig/z.txt`; the object-wise split needs it.
2. **OCID-Grasp** (Ainetter & Fraundorfer, 2021). Download `OCID_grasp.zip` from the authors and unzip it to `data/ocid/OCID_grasp/`.

Preprocessing does the following:
- drops degenerate labels;
- fills missing depth and converts it to height above the table plane;
- takes a 300 px crop around the object and resizes it to 224 px;
- writes the splits.

```bash
python scripts/preprocess_cornell.py --config configs/data_cornell.yaml   # 70/15/15 object-wise + image-wise
python scripts/preprocess_ocid.py    --config configs/data_ocid.yaml      # 65/10/25 split by scene
python scripts/make_joint_cache.py                                        # Cornell + OCID train/val only
```

## Reproducing the experiments

```bash
# Baseline
python scripts/run_baseline.py --config configs/baseline.yaml

# Final Cornell model (other configs in configs/ are the ablations: RGB-only, depth-only,
# constant LR, weight decay, extra seeds, image-wise split)
python -m grasp.train --config configs/cornell_rgbd_cosine.yaml
python scripts/eval_model.py --config configs/cornell_rgbd_cosine.yaml --subsets val test

# OCID models and the joint model
python -m grasp.train --config configs/ocid_scratch.yaml
python -m grasp.train --config configs/ocid_ft.yaml
python -m grasp.train --config configs/joint_rgbd_cosine.yaml

# One-time test evaluations on unseen data
python scripts/eval_ocid.py --configs configs/cornell_rgbd_cosine.yaml configs/ocid_scratch.yaml \
    configs/ocid_ft.yaml configs/joint_rgbd_cosine.yaml
python scripts/eval_cross_dataset.py --config configs/ocid_scratch.yaml
python scripts/eval_cross_dataset.py --config configs/ocid_ft.yaml
python scripts/eval_cross_dataset.py --config configs/joint_rgbd_cosine.yaml

# Every figure, table and number in the final report
python scripts/make_data_figures.py --config configs/data_cornell.yaml
python scripts/make_final_report_assets.py
```

On a SLURM cluster: `EVAL_TEST=1 sbatch slurm/train.sbatch configs/cornell_rgbd_cosine.yaml`.

The test splits are used only by the evaluation scripts, never during training or model selection. The best epoch is chosen on the validation set.

## Building the report

None of the report's numbers are typed by hand. `make_final_report_assets.py` writes them as LaTeX macros to `docs/final_report/numbers.tex`, and the tables to `docs/final_report/tab/`.

```bash
cd docs/final_report && latexmk -pdf main.tex
```

## License

MIT. See [LICENSE](LICENSE).

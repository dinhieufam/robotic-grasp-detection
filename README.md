# Learning Where to Grasp

**Pixel-wise robotic grasp detection from RGB-D images** · APS360 final project, University of Toronto

![From an RGB-D crop, the CNN predicts per-pixel grasp quality, angle and width; the best grasp is taken at the peak of the quality map.](docs/final_report/fig/teaser.png)

A small CNN (1.8 M parameters, 7 ms per image) looks at an object on a table and predicts **where to grasp it, at what angle, and how wide to open the gripper**. It does this for every pixel at once. The robot then uses the grasp at the pixel with the highest quality.

📄 Report source: [docs/final_report/main.tex](docs/final_report/main.tex)

---

## Results

### Cornell Grasping Dataset: objects never seen in training

| Method | Accuracy |
|---|:---:|
| PCA heuristic baseline | 69.5% |
| **Our CNN** | **82.0%** |

A grasp is correct if its angle is within 30° of a human-labelled grasp and the two rectangles overlap by at least 25% (IoU ≥ 0.25).

![Predictions on unseen Cornell objects: blue = CNN, red = baseline, gold = labelled grasps.](docs/final_report/fig/model_examples.png)

### New data: OCID-Grasp (cluttered scenes from another lab)

The test scenes were set aside before training and each model was scored on them only once.

| Model | Pick the named object | Pick any object |
|---|:---:|:---:|
| PCA baseline | 64.4% | 33.9% |
| CNN trained on Cornell only | 20.6% | 33.3% |
| CNN trained on OCID | 81.6% | 90.4% |
| **CNN trained on Cornell + OCID** | **85.5%** | **94.8%** |

The model trained only on Cornell does not transfer to clutter. Once it is trained on cluttered scenes, it beats the baseline by a wide margin. The joint model is also the best on Cornell's unseen objects, at 89.8%.

![On OCID, the Cornell-only model's quality map is faint and spread out, while the OCID-trained model's is sharp and lands on the target object.](docs/final_report/fig/ocid_examples.png)

---

## Quick start

```bash
conda env create -f environment.yml && conda activate grasp
pip install -e .
pytest
```

Runs on CUDA, Apple MPS or CPU.

### Data

| Dataset | Where to put it |
|---|---|
| [Cornell](https://www.kaggle.com/datasets/oneoneliu/cornell-grasp) (Kaggle mirror) | `data/cornell/raw/` (folders `01`–`10`), plus `z.txt` from the original `processedData.zip` in `data/cornell/processed_orig/` |
| OCID-Grasp (Ainetter & Fraundorfer, 2021) | unzip `OCID_grasp.zip` to `data/ocid/OCID_grasp/` |

```bash
python scripts/preprocess_cornell.py --config configs/data_cornell.yaml
python scripts/preprocess_ocid.py    --config configs/data_ocid.yaml
python scripts/make_joint_cache.py
```

### Train and evaluate

```bash
python scripts/run_baseline.py --config configs/baseline.yaml

python -m grasp.train --config configs/cornell_rgbd_cosine.yaml
python scripts/eval_model.py --config configs/cornell_rgbd_cosine.yaml --subsets val test
```

<details>
<summary><b>Reproduce everything in the report</b></summary>

```bash
# OCID and joint models
python -m grasp.train --config configs/ocid_scratch.yaml
python -m grasp.train --config configs/ocid_ft.yaml
python -m grasp.train --config configs/joint_rgbd_cosine.yaml

# One-time evaluations on unseen test data
python scripts/eval_ocid.py --configs configs/cornell_rgbd_cosine.yaml configs/ocid_scratch.yaml \
    configs/ocid_ft.yaml configs/joint_rgbd_cosine.yaml
for c in ocid_scratch ocid_ft joint_rgbd_cosine; do
    python scripts/eval_cross_dataset.py --config configs/$c.yaml
done

# All figures, tables and numbers in the report
python scripts/make_data_figures.py --config configs/data_cornell.yaml
python scripts/make_final_report_assets.py
cd docs/final_report && latexmk -pdf main.tex
```

The other files in `configs/` are the ablations: RGB-only, depth-only, constant learning rate, weight decay, extra seeds and the image-wise split.

On a SLURM cluster: `EVAL_TEST=1 sbatch slurm/train.sbatch configs/<config>.yaml`.

No number in the report is typed by hand. They all come from `docs/final_report/numbers.tex`, which the script writes.

</details>

---

## Repository layout

```
src/grasp/     data loading, network, training, post-processing, metric
configs/       one YAML file per dataset and per experiment
scripts/       preprocessing, evaluation, report figures
docs/          proposal, progress report, final report source
tests/         unit tests
```

Datasets and trained weights are not included.

## License

MIT. See [LICENSE](LICENSE).

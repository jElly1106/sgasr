# SGASR

Structure-Guided Adaptive Style Residual Learning for Domain-Generalized Diabetic Retinopathy Grading

SGASR grades retinal images on a five-class scale. A learned channel prompt
partitions EfficientNet-B3 stem features into structure and appearance branches.
Channel and spatial gates filter the appearance residual. A bounded coefficient
controls its contribution for each image.

## Setup

Install compatible PyTorch and torchvision builds for your hardware, then run
`python -m pip install -r requirements.txt`. Use Python 3.10 or newer.

## Prepare images

Use images you have permission to process. Create a local CSV with the following
columns. These are fictional paths. Relative paths start at the CSV directory.

```csv
dataset_name,image_id,image_path,label_mapped
EyePACS,sample_a,raw/a.jpg,0
APTOS-2019,sample_b,raw/b.png,2
Messidor-2,sample_c,raw/c.png,4
```

Use a unique ID per dataset and map grades to integers 0 through 4 before
running the script. Use EyePACS, APTOS-2019, Messidor-2, DDR, DeepDRiD or IDRiD
as dataset names to select the corresponding quality profiles.

```sh
python preprocess.py --input images.csv --output prepared
```

The script detects the retinal field, checks image quality, crops and pads the
image, then resizes and applies a circular mask. The thresholds and 384-pixel
output size are in [preprocessing.json](preprocessing.json). Use a fresh output
directory for each run.

- `prepared/images/` contains standardized RGB PNGs.
- `prepared/metadata.csv` includes both `ok` and `soft_low_quality` images.
- `prepared/rejected.csv` records invalid labels and failed quality checks.

## Train and evaluate

Supply your own partition in a column named `split` with values `train`, `val`
and `test`. You can add it to the input CSV before preprocessing or to the
retained metadata afterward. Keep related images together and keep the held-out
target domain out of training and validation. Preprocessed inputs can skip the
first step and supply `processed_image_path`, `label_mapped` and `split` directly.
Paths in this file are relative to `--data-root`.

```sh
python train.py --fold-csv prepared/metadata.csv --data-root prepared --checkpoint best.pt
python train.py --fold-csv prepared/metadata.csv --data-root prepared --checkpoint best.pt --eval-only
```

[experiment.json](experiment.json) supplies the defaults. To change a subset,
pass a JSON file with `--config`. Explicit command-line options take precedence.
The default run uses ImageNet weights and CUDA mixed precision when available.
Use `--no-pretrained` for offline random initialization. Use a separate checkpoint
path for each run.

| Setting | Default |
|---|---|
| Input, batch size, seed | 384 × 384, 8, 42 |
| AdamW learning rate and weight decay | 0.0001 each |
| Epoch limit and early stopping patience | 40 and 8 |
| Validation metric | Macro-F1 |
| Prompt temperature and maximum residual strength | 0.1 and 0.35 |
| Style budget target and penalty weight | 0.18 and 0.05 |

[sgasr.py](sgasr.py) returns logits under `cls_logits` and implements weighted
cross entropy plus the batch-mean style budget. [data.py](data.py) computes
class weights on training samples only. The shared projector is retained for
checkpoint compatibility and is outside the grading path.

This release contains the core implementation. It excludes images, sample IDs,
partition assignments, split-generation scripts, trained weights and ablations.
Exact experimental partitions cannot be reconstructed from the seed alone.

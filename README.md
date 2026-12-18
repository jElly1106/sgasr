# sgasr
SGASR: Structure-Guided Adaptive Style Residual Learning for Domain-Generalized Diabetic Retinopathy Grading

This repository contains the five-grade EfficientNet-B3 implementation of SGASR.
The channel prompt divides stem features into complementary structure and style
branches. A spatial gate, a channel gate and a bounded per-image coefficient
control how much normalized style information returns to the structure branch.

- `sgasr.py` implements the model and its class-weighted loss with a style budget.
- `data.py` reads preprocessed RGB images, applies transforms and computes class weights.
- `train.py` trains one fold, selects the best validation macro-F1 and evaluates the held-out domain.

## Run one fold

Install matching PyTorch and torchvision builds for your hardware, then run
`python -m pip install -r requirements.txt`. The default run uses ImageNet
weights, 384 × 384 inputs, batch size 8, seed 42 and CUDA mixed precision when
available. Use `--no-pretrained` to start offline with random weights.

Supply a CSV with one row per image. Use all three split names and keep the
target domain out of training and validation. Paths are relative to `--data-root`.
The example illustrates the schema using fictional paths.

```csv
processed_image_path,label_mapped,split_group
source/a.png,0,train
source/b.png,2,val
target/c.png,4,test
```

Grades are integers from 0 to 4. The split column can also be called `split`.
Use a different checkpoint path for each fold.

```sh
python train.py --fold-csv fold.csv --data-root images --checkpoint fold0.pt
python train.py --fold-csv fold.csv --data-root images --checkpoint fold0.pt --eval-only
```

The model returns classification logits under `cls_logits`. The training
objective uses a style budget target of 0.18 and weight of 0.05. The shared
projector is retained for state-dict compatibility and is outside the grading path.
This release excludes datasets, split files, trained weights and ablation experiments.

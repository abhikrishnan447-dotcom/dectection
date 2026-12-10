# CASIA 1.0 MobileNetV2

This pipeline adds binary Genuine/Forged classification to the existing
`detection` app using PyTorch and `torchvision` MobileNetV2. Copy-move and
splicing remain dataset subgroup metadata for evaluation; the model does not
predict those subtypes. CASIA 1.0's `Gt` masks are absent, so this model does not
train or produce a heatmap or pixel-level localization.

## Dataset audit

The prepared inventory is written to the ignored
`training_data/casia1/inventory.json`. The current audit found 800 authentic
images in `Au`, 470 forged copy-move images in `Tp/CM`, and 451 forged splicing
images in `Tp/Sp` (1,721 JPEGs total). Every extracted image decoded
successfully. No exact-content duplicate was found among the extracted images;
the ZIP archives were excluded because they duplicate extracted content. No
`Gt` mask folder or mask files were found.

CASIA filenames encode two source IDs. The preparation script links each forged
image to both IDs, links matching `Au` images, and joins exact-content duplicates
before assigning whole connected groups to a split. One source token,
`obj0059`, has no corresponding authentic image in `Au`; its forged sample is
retained and the missing source reference is reported. The two filenames with a
dot before the final numeric serial are parsed normally.

The extracted splicing image
`Tp/Sp/Sp_D_NRN_A_cha0011_sec0011_0542.jpg` is readable and included. The
`Original_Splicing_list.txt` instead lists
`Sp_D_NRN_A_sce0011_cha0011_0542.jpg`; that listed name is absent. The manifest
records this folder/list discrepancy without renaming or omitting the physical
image.

The deterministic seed-2026 grouped split currently contains:

| Split | Genuine | Forged | Copy-move | Splicing | Total |
| --- | ---: | ---: | ---: | ---: | ---: |
| Train | 560 | 647 | 331 | 316 | 1,207 |
| Validation | 120 | 138 | 69 | 69 | 258 |
| Test | 120 | 136 | 70 | 66 | 256 |

Every source-connected group and exact-content duplicate group is kept in one
split. Validation selects the checkpoint. The test split is only used after
training for final metrics. The distribution is grouped, so counts can differ
slightly from the nominal 70/15/15 ratios.

## Environment

Run commands from `image_forgery_detection/` in PowerShell. `.venv-casia` is a
local environment and `.torch-cache/` stores the optional pretrained weights;
both are ignored by Git. This setup uses CPU-only PyTorch; it does not change
the global Python installation or user-wide cache settings.

```powershell
py -3.14 -m venv .venv-casia
.\.venv-casia\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt -r requirements-ml.txt
python -m pip install torch==2.14.1 torchvision==0.29.1 --index-url https://download.pytorch.org/whl/cpu
```

Verify versions/device:

```powershell
python -c "import torch, torchvision; print('torch', torch.__version__); print('torchvision', torchvision.__version__); print('CUDA available:', torch.cuda.is_available())"
```

## Prepare and train

Create the inventory and group-safe manifest (reads only the extracted folders;
does not modify the dataset):

```powershell
python -m detection.ai.prepare_casia1
```

Train the model. By default this uses ImageNet-pretrained MobileNetV2 weights,
first trains the classifier head with a frozen backbone, then fine-tunes the
last three feature blocks. It uses 224x224 aspect-preserving letterbox input,
ImageNet mean/std normalization, mild augmentation on training images only,
training-split class weights, early stopping on validation loss, batch size 16,
8 head epochs, up to 5 fine-tuning epochs, and patience 3. The pretrained
MobileNetV2 weights may be downloaded on the first run; the CASIA dataset is not
downloaded by the pipeline.

```powershell
$env:TORCH_HOME = Join-Path (Get-Location) ".torch-cache"
python -m detection.ai.train_casia1 `
  --manifest training_data/casia1/manifest.csv `
  --data-root "D:\downloads\CASIA 1.0 dataset" `
  --output-dir trained_models/casia1-mobilenetv2 `
  --device cpu `
  --batch-size 16 `
  --workers 0 `
  --threads 4 `
  --head-epochs 8 `
  --finetune-epochs 5 `
  --patience 3
```

Training writes `best_model.pt`, `config.json`, `history.json`, and
`metrics.json` under `trained_models/casia1-mobilenetv2/`. Checkpoint selection
uses validation loss only. The final JSON includes accuracy, Forged precision,
recall and F1, macro F1, confusion matrix, per-class metrics, and forged
copy-move/splicing subgroup recall. Metrics describe this held-out CASIA split;
they do not guarantee performance on new sources or image types.

## Current held-out test result

The CPU training run selected fine-tuning epoch 2 by validation loss. Its
256-image test split produced 60.16% accuracy, 69.77% Forged precision, 44.12%
Forged recall, and 54.05% Forged F1 (macro F1 59.44%). The confusion matrix
(rows actual Genuine/Forged, columns predicted Genuine/Forged) was
`[[94, 26], [76, 60]]`. Forged recall was 48.57% for copy-move and 39.39% for
splicing. This is weak performance: the model missed 76 of 136 forged test
images. Treat it as an experimental project model, not a dependable forensic
determination. It still does not produce forgery type or pixel localization.

To run the held-out test evaluation again without training:

```powershell
python -m detection.ai.evaluate_casia1 `
  --manifest training_data/casia1/manifest.csv `
  --data-root "D:\downloads\CASIA 1.0 dataset" `
  --checkpoint trained_models/casia1-mobilenetv2/best_model.pt `
  --device cpu
```

To inspect one image from the command line:

```powershell
python -m detection.ai.predict_casia1 "D:\path\to\image.jpg" --device cpu
```

## Django upload

The default Django setting loads
`trained_models/casia1-mobilenetv2/best_model.pt` when it exists. CASIA MobileNet
inference is preferred over the older optional model. If it is absent or cannot
be loaded, upload results remain honestly **Inconclusive**. CASIA results show a
raw softmax score, not a calibrated probability; forgery type and localization
remain unprovided by this binary model.

```powershell
python manage.py check
python manage.py runserver
```

Open `http://127.0.0.1:8000/`, sign in, choose **Analyze Image**, upload a JPG,
JPEG or PNG within the existing 10 MB limit, and open the result and PDF report.
The private per-user upload/history workflow and database schema are unchanged.
The environment setup, training output, source dataset, database, and uploaded
evidence are not committed.

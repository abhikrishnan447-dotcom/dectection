# Joint CASIA + CoMoFoD training

This experiment keeps the CASIA binary classifier and the new localization
checkpoint separate. CASIA 1.0 has no Gt masks, so CASIA samples contribute
only Genuine/Forged classification loss. CoMoFoD supplies copy-move masks for
the pixel-localization head.

## Dataset and license

The prepared manifest contains CASIA train/validation rows only; the previously
examined CASIA test split is deliberately excluded. CoMoFoD's 200 small image
cases have 63 exact-content original-source groups. All case IDs, original and
forged images, masks, and postprocessing variants connected to one source group
are assigned to one split.

The CoMoFoD binary mask is thresholded at grayscale value 128. Original
CoMoFoD images receive an all-zero localization target. CASIA mask loss is
disabled. Each training epoch samples one paired original/forged postprocessing
variant for each case; validation and held-out CoMoFoD test include all 25
variants.

CoMoFoD is free for academic/scientific research only. Its release terms
prohibit commercial use and further redistribution; do not commit the dataset
or share its files. Cite Tralic et al., “CoMoFoD – New Database for
Copy-Move Forgery Detection” when reporting results. See the
[official dataset page](https://www.vcl.fer.hr/comofod/comofod.html),
[download page](https://www.vcl.fer.hr/comofod/download.html), and
[release agreement](https://www.vcl.fer.hr/comofod/release_agreemen.html).

## Architecture and decisions

- Shared ImageNet-pretrained torchvision MobileNetV2 encoder.
- Binary Genuine/Forged classification head.
- Compact depthwise-separable U-Net-style decoder with encoder skip connections
  and one pixel-mask output. The first full decoder was stopped after its first
  epoch took 1,008 seconds on CPU; it is preserved in a separate ignored
  experiment folder and was not evaluated on the test split.
- The completed CPU experiment uses 192×192 aspect-preserving letterbox input;
  ImageNet RGB normalization.
- Classification cross-entropy plus mask BCE and soft Dice loss.
- Train with encoder frozen first, then fine-tune the last three feature blocks.
- Best checkpoint minimizes validation classification loss plus localization
  loss on base variants. Classification and mask thresholds are selected from
  validation only and saved as candidates; production settings are unchanged.
- Raw softmax values are not calibrated confidence.

This small dataset can support a research prototype, not a general
“accurate for every image” claim. The CoMoFoD held-out test has 10 independent
source-image groups; all 1,500 image variants are correlated within those
groups. Report both image-level counts and the group limitation. The mask marks
both copied/source and pasted/target regions, as described by the authors.

## Commands

Run from the repository root, using the already-created CPU environment. The
local pretrained MobileNetV2 weights are cached under .torch-cache; no
package install or dataset download is needed.

```powershell
Set-Location .\image_forgery_detection
$env:TORCH_HOME = (Resolve-Path .\.torch-cache).Path
.\.venv-casia\Scripts\python.exe -m detection.ai.comofod_joint_data `
  --output training_data\casia-comofod-joint-v1 `
  --seed 2026
```

Run from the image_forgery_detection project folder so Django's detection
package and local Python environment are active.

Training performs one final evaluation on the held-out CoMoFoD source-group
test split after the checkpoint and thresholds are fixed using train and
validation. It never opens the prior CASIA test rows.

```powershell
Set-Location .\image_forgery_detection
$env:TORCH_HOME = (Resolve-Path .\.torch-cache).Path
.\.venv-casia\Scripts\python.exe -m detection.ai.train_joint_localizer `
  --manifest training_data\casia-comofod-joint-v1\manifest.csv `
  --output-dir trained_models\casia-comofod-joint-compact-v2 `
  --device cpu --seed 2026 --image-size 192 `
  --head-epochs 2 --finetune-epochs 2
```

This command refuses to overwrite an existing experiment directory. Use a new
output name for any repeat run. Model files, evaluation outputs, and datasets
remain local and ignored by Git.

Key outputs: best_model.pt, config.json, history.json,
candidate_thresholds.json, validation_full_metrics.json,
validation_predictions.csv, test_metrics.json, and test_predictions.csv.
Do not use the test report to tune a later model; obtain a new independent
benchmark for another final comparison.

The validation prediction file can also be used to estimate threshold
uncertainty by resampling source groups. This command reads validation rows
only and writes a separate report:

```powershell
python -m detection.ai.analyze_joint_validation `
  --predictions trained_models\casia-comofod-joint-compact-v2\validation_predictions.csv `
  --target-recall 0.8 --iterations 1000 --seed 2026 `
  --output trained_models\casia-comofod-joint-compact-v2\threshold_bootstrap.json
```

## Optional local Django trial

The joint checkpoint is not enabled by default and is not committed to Git.
After reviewing the metrics, you can point a local Django process at it with
PowerShell from `image_forgery_detection/`:

```powershell
$env:JOINT_FORGERY_MODEL_PATH = (Resolve-Path .\trained_models\casia-comofod-joint-compact-v2\best_model.pt).Path
$env:FORGERY_MODEL_DEVICE = 'cpu'
python manage.py runserver
```

This opt-in path uses the fixed 0.5 classification and mask thresholds; the
validation-selected candidates are saved separately and remain unapplied. The
shown raw softmax score is not calibrated. Unset `JOINT_FORGERY_MODEL_PATH` to
return the site to its prior model selection.

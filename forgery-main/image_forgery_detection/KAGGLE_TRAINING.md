# Cloud GPU Training Guide (Kaggle Notebooks — Free GPU, No Dataset Upload)

Training on a laptop CPU forces tiny image sizes (`192x192` or `224x224`) and very few epochs, which blurs out forensic tampering clues and keeps accuracy around ~60–64%.

Use **Kaggle Notebooks** (free GPU + datasets already hosted inside Kaggle, so you don't have to download or upload gigabytes of images).

---

## Step 1: Set Up Kaggle Notebook

1. Go to [Kaggle](https://www.kaggle.com/) and create a **New Notebook**.
2. Open the right-hand **Settings** panel:
   - **Accelerator:** choose **GPU T4 x2** (or **GPU P100**).
   - **Internet:** turn **On** (needed once to download ImageNet MobileNetV2 pretrained weights).
3. Click **+ Add Input** → search **CASIA 2.0** (e.g., `casia-20-image-tampering-detection-dataset`) and attach it.
   - Kaggle mounts it automatically under `/kaggle/input/<dataset-folder-name>`.
4. Upload `forgery-main.zip` to Kaggle using **Upload → New Dataset** (Kaggle automatically unzips uploaded datasets under `/kaggle/input/<your-project-name>/`), then copy it into `/kaggle/working/` and `cd` into `image_forgery_detection/`:

```bash
cp -r /kaggle/input/<your-project-name> /kaggle/working/project
cd /kaggle/working/project/forgery-main/image_forgery_detection
```

*(If your folder inside `/kaggle/working/project` skips `forgery-main`, run `ls /kaggle/working/project` to see the exact path. Or if you uploaded `forgery-main.zip` directly into `/kaggle/working/`, run `unzip -q /kaggle/working/forgery-main.zip -d /kaggle/working/project`.)*

---

## Step 2A: Train Binary Genuine/Forged Model on CASIA 2.0 (Recommended & Easiest)

1. Check where the `Au` and `Tp` folders are mounted under `/kaggle/input`:

```bash
ls /kaggle/input
```

2. Build the leakage-safe manifest (replace `<casia2-path>` with the folder containing `Au` and `Tp`):

```bash
python -m detection.ai.prepare_casia2 \
  --dataset-root "/kaggle/input/<casia2-path>" \
  --output-dir training_data/casia2
```

*(If you are using CASIA 1.0 instead of CASIA 2.0, run `python -m detection.ai.prepare_casia1 --dataset-root "/kaggle/input/<casia1-path>" --output-dir training_data/casia1`.)*

3. Train the upgraded **RGB + ELA `384x384`** MobileNetV2 model on GPU (~30–60 min on CASIA 2.0):

```bash
python -m detection.ai.train_casia1 \
  --manifest training_data/casia2/manifest.csv \
  --data-root "/kaggle/input/<casia2-path>" \
  --output-dir trained_models/casia2-mobilenetv2-v2 \
  --device cuda \
  --image-size 384 \
  --batch-size 16 \
  --workers 2 \
  --head-epochs 6 \
  --finetune-epochs 20 \
  --unfreeze-blocks -1 \
  --patience 6
```

4. Evaluate once on the held-out test split:

```bash
python -m detection.ai.evaluate_casia1 \
  --manifest training_data/casia2/manifest.csv \
  --data-root "/kaggle/input/<casia2-path>" \
  --checkpoint trained_models/casia2-mobilenetv2-v2/best_model.pt \
  --device cuda
```

5. **Download ONLY the finished `.pt` file** (`trained_models/casia2-mobilenetv2-v2/best_model.pt`, ~10 MB) from Kaggle's **Output** panel to your PC at:
   `image_forgery_detection/trained_models/casia1-mobilenetv2/best_model.pt`

---

## Step 2B: Optional 3-Class + Heatmap Model (DEFACTO)

If using a mask-annotated DEFACTO dataset mounted in Kaggle:

```bash
python -m detection.ai.prepare_splits training_data/defacto/manifest.csv \
  --output training_data/defacto/manifest.split.csv

python -m detection.ai.train \
  --manifest training_data/defacto/manifest.split.csv \
  --data-root "/kaggle/input/<defacto-path>" \
  --output-dir trained_models/doctored-image \
  --arch v2 \
  --device cuda \
  --epochs 30 \
  --batch-size 8 \
  --image-size 384 \
  --workers 2
```

Download `trained_models/doctored-image/forgery_model.pt` to `image_forgery_detection/trained_models/doctored-image/forgery_model.pt`.

---

## Step 3: Run the Website Locally After Downloading `.pt`

Checking a single uploaded image on the website runs fast on a normal laptop CPU:

```powershell
cd image_forgery_detection
python -m pip install -r requirements.txt
python -m pip install -r requirements-ml.txt
python -m pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
python manage.py migrate
python manage.py runserver
```

# VIPE → Gaussian Splatting: End-to-End 3D Reconstruction Demo

## About This Project

This is my solution for the CV Engineer test assignment. The goal was to take a set of raw images, run them through NVIDIA's [VIPE](https://github.com/nv-tlabs/vipe) pipeline to recover camera poses and depth, then train a [3D Gaussian Splatting](https://github.com/graphdeco-inria/gaussian-splatting) model and render a fly-through video of the reconstructed scene.

Everything runs on a single RunPod GPU instance. This guide walks through every step I took so you can reproduce the results from scratch.

### Pipeline

```
Raw frames (dataset)
    │
    ▼
   VIPE ──────────► camera poses, intrinsics, dense depth maps
    │
    ▼
 vipe_to_colmap.py ► cameras.txt, images.txt, points3D.txt + extracted frames
    │
    ▼
   3DGS training ──► trained model (point_cloud.ply)
    │
    ▼
   3DGS render ────► demo video (.mp4)
```

### Input

- **Dataset**: [Google Drive folder](https://drive.google.com/drive/folders/1wPpU0irWLunZCCKR5TSk_bhofioQQ8eV?usp=sharing) — a set of photos extracted from a video

### Tools Used

| Tool | Purpose |
|------|---------|
| [VIPE](https://github.com/nv-tlabs/vipe) | Camera pose estimation, intrinsic calibration, dense depth prediction |
| [3D Gaussian Splatting](https://github.com/graphdeco-inria/gaussian-splatting) | Novel view synthesis via Gaussian primitives |
| [RunPod](https://runpod.io) | Cloud GPU compute |

---

## Step 1: RunPod Environment Setup

I used RunPod to get a Linux machine with an NVIDIA GPU. Here is exactly how to set it up.

### 1.1 Create a Pod

1. Sign in at [runpod.io](https://runpod.io), go to **Pods** → **+ Deploy**
2. Pick a GPU — I used an **NVIDIA A100 40 GB**. An RTX 4090 (24 GB) should also work but might need smaller batch sizes. VIPE loads multiple deep learning models (depth estimation, SLAM, calibration) simultaneously, so VRAM matters.
3. Select the **RunPod Pytorch 2.4.0** template — it ships with CUDA drivers, Python, and conda already installed
4. Set **container disk** to at least **50 GB** and **volume disk** to at least **50 GB** (mounted at `/workspace`). The VIPE model weights alone are several GB, plus the dataset and training outputs.
5. Deploy, then open a terminal via **Connect** → **Start Web Terminal**

### 1.2 Clone the Repository

```bash
cd /workspace
git clone --recursive https://github.com/OlexandrVovk/vipe-gaussian-splatting-demo.git
cd vipe-gaussian-splatting-demo
```

The `--recursive` flag pulls in the VIPE submodule. If you forgot it:

```bash
git submodule update --init --recursive
```

### 1.3 Create the Conda Environment

VIPE requires Python 3.10 and a CUDA 12.8 build toolchain (nvcc, cuBLAS, cuSPARSE, cuSOLVER). All of this is defined in `vipe/envs/base.yml`:

```bash
conda env create -f vipe/envs/base.yml
conda activate vipe
```

### 1.4 Install Python Dependencies

```bash
pip install -r vipe/envs/requirements.txt --extra-index-url https://download.pytorch.org/whl/cu128
```

This pulls in PyTorch 2.7.0 with CUDA 12.8 support, torchvision, transformers, hydra-core, and ~200 other packages.

### 1.5 Build and Install VIPE

```bash
cd vipe
pip install --no-build-isolation -e .
cd ..
```

This compiles VIPE's custom CUDA extensions — correlation kernels, DROID-SLAM operators, Lie group ops, scatter/gather, KNN, etc. The build takes a few minutes via ninja.

Verify it worked:

```bash
vipe --help
```

You should see the CLI help listing `infer` and `visualize` subcommands.

### 1.6 Install 3D Gaussian Splatting

```bash
cd /workspace
git clone https://github.com/graphdeco-inria/gaussian-splatting.git
cd gaussian-splatting
pip install submodules/diff-gaussian-rasterization
pip install submodules/simple-knn
cd /workspace/vipe-gaussian-splatting-demo
```

Verify:

```bash
python -c "from diff_gaussian_rasterization import GaussianRasterizer; print('3DGS OK')"
```

### 1.7 Install gdown (for dataset download)

```bash
pip install gdown
```

### 1.8 Sanity Check

```bash
python -c "
import torch
print(f'CUDA available: {torch.cuda.is_available()}')
print(f'GPU: {torch.cuda.get_device_name(0)}')
print(f'VRAM: {torch.cuda.get_device_properties(0).total_mem / 1e9:.1f} GB')
"
```

At this point the environment is ready. Everything from here on assumes you are inside the `vipe` conda env on the RunPod machine at `/workspace/vipe-gaussian-splatting-demo`.

---

## Step 2: Dataset Preparation

The dataset is a folder of photos (frames extracted from a video) hosted on Google Drive.

### 2.1 Download the Dataset

```bash
bash scripts/download_dataset.sh
```

This uses `gdown` to pull the entire Google Drive folder into `data/scene/`. You can also do it manually:

```bash
mkdir -p data/scene
gdown --folder "https://drive.google.com/drive/folders/1wPpU0irWLunZCCKR5TSk_bhofioQQ8eV" -O data/scene --remaining-ok
```

> **If gdown fails with a quota or auth error:** Google Drive sometimes rate-limits public folder downloads. In that case, download the folder manually through your browser, upload it to the RunPod instance via the file manager, and place the images in `data/scene/`.

### 2.2 Verify the Dataset

```bash
ls data/scene/ | head -10
ls data/scene/ | wc -l
```

You should see a set of image files (`.jpg` / `.png`). The exact count depends on the dataset — note the number, it will be useful later when setting VIPE's `frame_end` parameter.

### 2.3 Expected Directory Structure

After this step, your project should look like:

```
vipe-gaussian-splatting-demo/
├── data/
│   └── scene/
│       ├── frame_001.jpg   (or whatever the naming is)
│       ├── frame_002.jpg
│       ├── ...
│       └── frame_N.jpg
├── vipe/                   (submodule)
├── scripts/
│   └── download_dataset.sh
└── ...
```

VIPE's `FrameDirStream` picks up all image files (jpg, jpeg, png, bmp, tiff) from the directory and sorts them by filename. No renaming or reformatting is needed — as long as the filenames sort into the correct frame order, VIPE will process them as a video sequence.

---

**Dataset is ready.** Proceed to [Step 3: Run VIPE Inference](#step-3-run-vipe-inference).

## Step 3: Run VIPE Inference

> TODO

## Step 4: Convert to COLMAP Format

> TODO

## Step 5: Train 3D Gaussian Splatting

> TODO

## Step 6: Render Demo Video

> TODO

## Results

> TODO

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

### 1.3 Install Miniconda

The RunPod PyTorch template does not include conda, but VIPE's environment spec requires it. Install Miniconda first:

```bash
wget https://repo.anaconda.com/miniconda/Miniconda3-latest-Linux-x86_64.sh -O /tmp/miniconda.sh
bash /tmp/miniconda.sh -b -p /workspace/miniconda
eval "$(/workspace/miniconda/bin/conda shell.bash hook)"
conda init bash
source ~/.bashrc
```

Verify: `conda --version` should print the version.

> I install to `/workspace/miniconda` rather than the default `~/miniconda3` so it persists on the RunPod volume across pod restarts.

### 1.4 Create the Conda Environment

VIPE requires Python 3.10 and a CUDA 12.8 build toolchain (nvcc, cuBLAS, cuSPARSE, cuSOLVER). All of this is defined in `vipe/envs/base.yml`:

```bash
cd /workspace/vipe-gaussian-splatting-demo
conda env create -f vipe/envs/base.yml
conda activate vipe
```

### 1.5 Install Python Dependencies

```bash
pip install -r vipe/envs/requirements.txt --extra-index-url https://download.pytorch.org/whl/cu128
```

This pulls in PyTorch 2.7.0 with CUDA 12.8 support, torchvision, transformers, hydra-core, and ~200 other packages.

### 1.6 Build and Install VIPE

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

### 1.7 Install 3D Gaussian Splatting

```bash
cd /workspace
git clone https://github.com/graphdeco-inria/gaussian-splatting.git
cd gaussian-splatting
git submodule update --init --recursive                                                                                                                                      
pip install --no-build-isolation submodules/diff-gaussian-rasterization 
pip install --no-build-isolation submodules/simple-knn
cd /workspace/vipe-gaussian-splatting-demo
```

Verify:

```bash
python -c "from diff_gaussian_rasterization import GaussianRasterizer; print('3DGS OK')"
```

### 1.8 Install gdown (for dataset download)

```bash
pip install gdown
```

### 1.9 Sanity Check

```bash
python -c "
import torch
print(f'CUDA available: {torch.cuda.is_available()}')
print(f'GPU: {torch.cuda.get_device_name(0)}')
print(f'VRAM: {torch.cuda.get_device_properties(0).total_memory / 1e9:.1f} GB')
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

VIPE takes our directory of 126 frames and produces camera poses, intrinsics, and dense depth maps. This is the heaviest compute step — it runs SLAM, depth estimation, and camera calibration models on every frame.

### 3.1 Downscale Images (Important)

The original DJI photos are 4000x3000 (12 MP each). At 126 frames, VIPE will cache them all in memory and exceed system RAM. I downscaled to 2000x1500 first:

```bash
cd /workspace/vipe-gaussian-splatting-demo
python -c "
from pathlib import Path
from PIL import Image

src = Path('data/scene')
dst = Path('data/scene_resized')
dst.mkdir(exist_ok=True)

files = sorted(src.glob('*.jpg'))
for i, f in enumerate(files):
    img = Image.open(f)
    img = img.resize((2000, 1500), Image.LANCZOS)
    img.save(dst / f.name, quality=95)
    if (i+1) % 20 == 0:
        print(f'Resized {i+1}/{len(files)}')

print(f'Done. {len(files)} images resized to 2000x1500 in {dst}')
"
```

2000x1500 is still plenty of detail for Gaussian Splatting — the quality difference is negligible, but memory usage drops by 75%.

### 3.2 Run VIPE on the Dataset

```bash
vipe infer --image-dir data/scene_resized --output results/vipe_output --pipeline default
```

- `--image-dir data/scene_resized` — points VIPE at the resized frames
- `--output results/vipe_output` — where VIPE writes poses, depth, intrinsics
- `--pipeline default` — standard pinhole camera pipeline, appropriate for DJI drone footage

VIPE goes through several stages: frame caching → camera calibration (GeoCalib) → SLAM pass 1 → SLAM pass 2 → depth estimation (Video-Depth-Anything, Depth-Anything-V2, PriorDA) → depth alignment. On an A40 with 126 frames this took about 5 minutes total.

> **If you run out of VRAM:** try the `no_vda` pipeline which skips the memory-hungry video-depth-anything model:
> ```bash
> vipe infer --image-dir data/scene_resized --output results/vipe_output --pipeline no_vda
> ```

### 3.3 Verify VIPE Output

```bash
ls results/vipe_output/
```

You should see these directories, each containing a `scene_resized.*` file:

```
depth/       — dense depth maps (scene_resized.bin)
intrinsics/  — camera calibration (scene_resized.npz)
mask/        — segmentation masks (scene_resized.bin)
pose/        — camera-to-world matrices (scene_resized.npz)
rgb/         — input frames archived as video (scene_resized.mp4)
```

---

**VIPE inference is complete.** Proceed to [Step 4: Convert to COLMAP Format](#step-4-convert-to-colmap-format).

## Step 4: Convert to COLMAP Format

3D Gaussian Splatting expects input in COLMAP format. VIPE includes a conversion script that extracts frames, converts poses, and unprojects depth maps into a 3D point cloud.

### 4.1 Run the Conversion

```bash
cd /workspace/vipe-gaussian-splatting-demo
python vipe/scripts/vipe_to_colmap.py results/vipe_output --sequence scene_resized
```

This outputs to `results/vipe_output_colmap/scene_resized/` and creates:

- `cameras.txt` — camera intrinsics (PINHOLE model, fx=1499.48, fy=1499.48)
- `images.txt` — camera poses for all 126 frames (world-to-camera quaternion + translation)
- `points3D.txt` — 1.49 million 3D points unprojected from the depth maps
- `images/` — extracted frames as individual JPGs

### 4.2 Verify

```bash
ls results/vipe_output_colmap/scene_resized/
ls results/vipe_output_colmap/scene_resized/images/ | wc -l
```

You should see `cameras.txt`, `images.txt`, `points3D.txt`, and an `images/` folder with 126 frames.

### 4.3 Restructure for 3DGS

The 3DGS training script expects a specific directory layout with COLMAP files inside a `sparse/0/` subfolder:

```bash
mkdir -p results/vipe_output_colmap/scene_resized/sparse/0
mv results/vipe_output_colmap/scene_resized/cameras.txt results/vipe_output_colmap/scene_resized/sparse/0/
mv results/vipe_output_colmap/scene_resized/images.txt results/vipe_output_colmap/scene_resized/sparse/0/
mv results/vipe_output_colmap/scene_resized/points3D.txt results/vipe_output_colmap/scene_resized/sparse/0/
```

Final structure:

```
results/vipe_output_colmap/scene_resized/
├── images/
│   ├── frame_000000.jpg
│   ├── frame_000001.jpg
│   └── ...
└── sparse/
    └── 0/
        ├── cameras.txt
        ├── images.txt
        └── points3D.txt
```

---

**COLMAP data is ready.** Proceed to [Step 5: Train 3D Gaussian Splatting](#step-5-train-3d-gaussian-splatting).

## Step 5: Train 3D Gaussian Splatting

Now we train a Gaussian Splatting model on the COLMAP data using the [original 3DGS implementation](https://github.com/graphdeco-inria/gaussian-splatting).

### 5.1 Run Training

```bash
cd /workspace/gaussian-splatting
python train.py \
    -s /workspace/vipe-gaussian-splatting-demo/results/vipe_output_colmap/scene_resized \
    -m /workspace/vipe-gaussian-splatting-demo/results/gs_model \
    --iterations 7000
```

- `-s` — path to the COLMAP dataset (images + sparse)
- `-m` — where to save the trained model
- `--iterations 7000` — number of training iterations (7k is a good balance of quality and speed; the default 30k takes much longer)

Training will print loss values as it goes. On an A40 this should run without memory issues.

### 5.2 Verify Training Output

```bash
ls /workspace/vipe-gaussian-splatting-demo/results/gs_model/
ls /workspace/vipe-gaussian-splatting-demo/results/gs_model/point_cloud/
```

You should see:
- `point_cloud/iteration_7000/point_cloud.ply` — the trained Gaussian Splatting model
- `cameras.json` — camera parameters
- `cfg_args` — training configuration

---

**Training is complete.** Proceed to [Step 6: Render Demo Video](#step-6-render-demo-video).

## Step 6: Render Demo Video

> TODO

## Results

> TODO

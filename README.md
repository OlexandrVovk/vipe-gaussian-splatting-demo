# VIPE → Gaussian Splatting: End-to-End 3D Reconstruction Demo

## About This Project

This is my solution for the CV Engineer test assignment. The goal was to take a set of raw images, run them through NVIDIA's [VIPE](https://github.com/nv-tlabs/vipe) pipeline to recover camera poses and depth, then train a [3D Gaussian Splatting](https://github.com/graphdeco-inria/gaussian-splatting) model and render a fly-through video of the reconstructed scene.

Everything runs on a single RunPod GPU instance (NVIDIA A40, 48 GB VRAM). This guide walks through every step I took so you can reproduce the results from scratch.

### Pipeline

```
Raw frames (126 DJI drone photos)
    │
    ▼  downscale 4000x3000 → 2000x1500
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

- **Dataset**: [Google Drive folder](https://drive.google.com/drive/folders/1wPpU0irWLunZCCKR5TSk_bhofioQQ8eV?usp=sharing) — 126 DJI drone photos (4000x3000, ~8 MB each)

### Tools Used

| Tool | Purpose |
|------|---------|
| [VIPE](https://github.com/nv-tlabs/vipe) | Camera pose estimation, intrinsic calibration, dense depth prediction |
| [3D Gaussian Splatting](https://github.com/graphdeco-inria/gaussian-splatting) | Novel view synthesis via Gaussian primitives |
| [RunPod](https://runpod.io) | Cloud GPU compute (A40 48 GB) |

---

## Step 1: RunPod Environment Setup

I used RunPod to get a Linux machine with an NVIDIA GPU. Here is exactly how to set it up.

### 1.1 Create a Pod

1. Sign in at [runpod.io](https://runpod.io), go to **Pods** → **+ Deploy**
2. Pick a GPU — I used an **NVIDIA A40 (48 GB)**. An A100 or RTX 4090 would also work. VIPE loads multiple deep learning models (depth estimation, SLAM, calibration) simultaneously, so 24+ GB VRAM is recommended.
3. Select the **RunPod Pytorch 2.4.0** template — it ships with CUDA drivers and Python pre-installed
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

> I install to `/workspace/miniconda` rather than the default `~/miniconda3` so it persists on the RunPod volume across pod restarts. After a pod restart, re-activate with:
> ```bash
> eval "$(/workspace/miniconda/bin/conda shell.bash hook)"
> conda activate vipe
> ```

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
```

> **Note:** The diff-gaussian-rasterization submodule has a missing `#include <cstdint>` that causes a build failure with CUDA 12.8. Fix it before building:
> ```bash
> sed -i '1i #include <cstdint>' submodules/diff-gaussian-rasterization/cuda_rasterizer/rasterizer_impl.h
> ```

Then build:

```bash
pip install --no-build-isolation submodules/diff-gaussian-rasterization
pip install --no-build-isolation submodules/simple-knn
cd /workspace/vipe-gaussian-splatting-demo
```

Verify:

```bash
python -c "from diff_gaussian_rasterization import GaussianRasterizer; print('3DGS OK')"
```

### 1.8 Install Additional Utilities

```bash
pip install gdown pillow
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

The dataset is a folder of 126 DJI drone photos hosted on Google Drive.

### 2.1 Download the Dataset

```bash
mkdir -p data/scene
gdown --folder "https://drive.google.com/drive/folders/1wPpU0irWLunZCCKR5TSk_bhofioQQ8eV" -O data/scene --remaining-ok
```

> **If gdown fails with a quota or auth error:** Google Drive rate-limits public folder downloads. In that case, download the folder manually through your browser and upload the images to the RunPod instance via the Jupyter file manager (pod dashboard → Connect → Jupyter). Place the images in `data/scene/`.

### 2.2 Verify the Dataset

```bash
ls data/scene/ | head -5
ls data/scene/ | wc -l
```

Expected: 126 JPEG files named `dji_20250111171148_0001_v.jpg` through `dji_20250111171253_0126_v.jpg`.

### 2.3 Expected Directory Structure

```
vipe-gaussian-splatting-demo/
├── data/
│   └── scene/
│       ├── dji_20250111171148_0001_v.jpg
│       ├── dji_20250111171149_0002_v.jpg
│       ├── ...
│       └── dji_20250111171253_0126_v.jpg
├── vipe/                   (submodule)
└── ...
```

VIPE's `FrameDirStream` picks up all image files from the directory and sorts them by filename. No renaming or reformatting is needed — as long as the filenames sort into the correct frame order, VIPE will process them as a video sequence.

---

**Dataset is ready.** Proceed to [Step 3: Run VIPE Inference](#step-3-run-vipe-inference).

## Step 3: Run VIPE Inference

VIPE takes our directory of 126 frames and produces camera poses, intrinsics, and dense depth maps. This is the heaviest compute step — it runs SLAM, depth estimation, and camera calibration models on every frame.

### 3.1 Downscale Images (Important)

The original DJI photos are 4000x3000 (12 MP each). At 126 frames, VIPE caches them all in memory and can exhaust system RAM. I downscaled to 2000x1500 first — the quality difference is negligible for Gaussian Splatting, but memory usage drops by 75%.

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

### 3.2 Pre-download AOT Model Weights

VIPE downloads several model checkpoints on first run. One of them (the AOT tracker) is hosted on Google Drive and may fail due to rate limits. To avoid this, download it manually beforehand:

1. Download from your browser: https://drive.google.com/file/d/1QoChMkTVxdYZ_eBlZhK2acq9KMQZccPJ/view
2. Upload `R50_DeAOTL_PRE_YTB_DAV.pth` to the pod via Jupyter file manager
3. Move it into place:

```bash
mkdir -p /root/.cache/torch/hub/aot
mv /workspace/R50_DeAOTL_PRE_YTB_DAV.pth /root/.cache/torch/hub/aot/
```

The file should be ~470 MB. If it's only a few KB, the download was incomplete — retry.

### 3.3 Run VIPE on the Dataset

```bash
cd /workspace/vipe-gaussian-splatting-demo
vipe infer --image-dir data/scene_resized --output results/vipe_output --pipeline default
```

- `--image-dir data/scene_resized` — points VIPE at the resized frames
- `--output results/vipe_output` — where VIPE writes poses, depth, intrinsics
- `--pipeline default` — standard pinhole camera pipeline, appropriate for DJI drone footage

VIPE goes through several stages: frame caching → camera calibration (GeoCalib) → SLAM pass 1 → SLAM pass 2 → depth estimation (Video-Depth-Anything, Depth-Anything-V2, PriorDA) → depth alignment. On an A40 with 126 resized frames this took about 5 minutes total.

> **If you run out of VRAM:** try the `no_vda` pipeline which skips the memory-hungry video-depth-anything model:
> ```bash
> vipe infer --image-dir data/scene_resized --output results/vipe_output --pipeline no_vda
> ```

### 3.4 Verify VIPE Output

```bash
ls results/vipe_output/
```

You should see these directories, each containing a `scene_resized.*` file:

```
depth/       — dense depth maps
intrinsics/  — camera calibration (scene_resized.npz)
mask/        — segmentation masks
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

### 4.2 Restructure for 3DGS

The 3DGS training script expects COLMAP files inside a `sparse/0/` subfolder. It also resolves image paths relative to the `images/` directory, so we need to strip the `images/` prefix from `images.txt`:

```bash
# Move COLMAP files into the expected directory structure
mkdir -p results/vipe_output_colmap/scene_resized/sparse/0
mv results/vipe_output_colmap/scene_resized/cameras.txt results/vipe_output_colmap/scene_resized/sparse/0/
mv results/vipe_output_colmap/scene_resized/images.txt results/vipe_output_colmap/scene_resized/sparse/0/
mv results/vipe_output_colmap/scene_resized/points3D.txt results/vipe_output_colmap/scene_resized/sparse/0/

# Fix image paths — vipe_to_colmap writes "images/frame_000000.jpg" but 3DGS
# already prepends the images/ directory, resulting in a double "images/images/" path
sed -i 's|images/frame_|frame_|g' results/vipe_output_colmap/scene_resized/sparse/0/images.txt
```

### 4.3 Verify

```bash
ls results/vipe_output_colmap/scene_resized/images/ | wc -l
head -5 results/vipe_output_colmap/scene_resized/sparse/0/images.txt
```

Final structure:

```
results/vipe_output_colmap/scene_resized/
├── images/
│   ├── frame_000000.jpg
│   ├── frame_000001.jpg
│   └── ... (126 frames)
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

Training will print loss values as it goes. On an A40 with 126 frames and 1.49M initial points, this took about 11 minutes. Final metrics at iteration 7000: **L1 = 0.069, PSNR = 19.73 dB**.

> Note: 3DGS will auto-downscale images larger than 1.6K pixels wide. This is expected behavior and doesn't affect quality significantly.

### 5.2 Verify Training Output

```bash
ls /workspace/vipe-gaussian-splatting-demo/results/gs_model/point_cloud/iteration_7000/
```

You should see:
- `point_cloud/iteration_7000/point_cloud.ply` — the trained Gaussian Splatting model
- `cameras.json` — camera parameters
- `cfg_args` — training configuration

---

**Training is complete.** Proceed to [Step 6: Render Demo Video](#step-6-render-demo-video).

## Step 6: Render Demo Video

The 3DGS repo includes a `render.py` script that renders the trained model from the training camera viewpoints. We then stitch the rendered frames into a video.

### 6.1 Render from Training Cameras

```bash
cd /workspace/gaussian-splatting
python render.py \
    -s /workspace/vipe-gaussian-splatting-demo/results/vipe_output_colmap/scene_resized \
    -m /workspace/vipe-gaussian-splatting-demo/results/gs_model \
    --iteration 7000
```

This renders every training camera view through the trained Gaussian Splatting model. The rendered images follow the original drone trajectory, showing the 3D reconstruction from each camera viewpoint. Output goes to `results/gs_model/train/ours_7000/renders/`.

### 6.2 Verify Rendered Frames

```bash
ls /workspace/vipe-gaussian-splatting-demo/results/gs_model/train/ours_7000/renders/ | wc -l
```

You should see 126 rendered PNG images.

### 6.3 Create Demo Video

Stitch the rendered frames into an MP4 video:

```bash
cd /workspace/vipe-gaussian-splatting-demo
python -c "
from pathlib import Path
import imageio

frames_dir = Path('results/gs_model/train/ours_7000/renders')
frames = sorted(frames_dir.glob('*.png'))
print(f'Found {len(frames)} frames')

writer = imageio.get_writer('results/demo_video.mp4', fps=10, codec='libx264', quality=8)
for i, f in enumerate(frames):
    writer.append_data(imageio.imread(f))
    if (i+1) % 20 == 0:
        print(f'Written {i+1}/{len(frames)}')
writer.close()
print('Done: results/demo_video.mp4')
"
```

> We use `imageio` (already installed as a VIPE dependency) instead of `ffmpeg` directly, since `ffmpeg` is not pre-installed on the RunPod template and installing it via conda requires accepting additional TOS.

### 6.4 Verify

```bash
ls -lh results/demo_video.mp4
```

The output `demo_video.mp4` is the final deliverable — a rendered fly-through of the Gaussian Splatting reconstruction following the original drone camera trajectory.

---

## Results

- **GPU**: NVIDIA A40 (48 GB VRAM)
- **Dataset**: 126 DJI drone images (downscaled from 4000x3000 to 2000x1500)
- **VIPE output**: Camera poses, intrinsics, dense depth maps for all 126 frames
- **COLMAP conversion**: 1,491,222 3D points unprojected from depth
- **3DGS training**: 7000 iterations, final L1 = 0.069, PSNR = 19.73 dB
- **Demo video**: `results/demo_video.mp4`

## Troubleshooting

Issues I encountered during setup and how I resolved them:

| Issue | Cause | Fix |
|-------|-------|-----|
| `conda: command not found` | RunPod PyTorch template doesn't include conda | Install Miniconda to `/workspace/miniconda` (Step 1.3) |
| `ModuleNotFoundError: No module named 'torch'` when building 3DGS | pip creates isolated build env without torch | Use `pip install --no-build-isolation` |
| `namespace "std" has no member "uintptr_t"` building diff-gaussian-rasterization | Missing `<cstdint>` include, CUDA 12.8 doesn't pull it implicitly | `sed -i '1i #include <cstdint>' cuda_rasterizer/rasterizer_impl.h` |
| gdown fails downloading model weights or dataset | Google Drive rate-limits public downloads | Download manually in browser, upload via Jupyter file manager |
| VIPE crashes with OOM on full-res images | 126 frames at 12 MP each exhausts system RAM | Downscale to 2000x1500 before running VIPE |
| 3DGS `FileNotFoundError: images/images/frame_*.jpg` | `images.txt` contains `images/` prefix, 3DGS prepends it again | `sed -i 's\|images/frame_\|frame_\|g' sparse/0/images.txt` |

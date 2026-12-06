# Noise-Level KL Rates for Multi-Marginal Schrödinger Bridge Surrogates

**Hui Chen, Shen Xu, and Vikas Singh**

[NeurIPS 2026 paper on OpenReview](https://openreview.net/forum?id=gdWlrJdblF)

Code for the ADNI MRI case study in Appendix A, from training a 2D slice prior to generating 3D volumes.

![Animated coronal, axial, and sagittal slice sweeps through a synthesized brain MRI volume](assets/mri-slice-sweep.gif)

*A generated brain MRI in three anatomical planes.*

## Environment

Use Python 3.9 and PyTorch 2.5.1. Building `tiny-cuda-nn` requires the CUDA 12.1 Toolkit with `nvcc` and a compatible compiler. Install FreeSurfer for preprocessing.

```bash
python -m pip install torch==2.5.1 --index-url https://download.pytorch.org/whl/cu121
python -m pip install -r requirements.txt
python -m pip install --no-build-isolation \
  'git+https://github.com/NVlabs/tiny-cuda-nn.git@6bf152571553a9e0b4bbe91dd52c5e760e6bd958#subdirectory=bindings/torch'
```

## 1. Prepare the data and train the 2D slice prior

Use one uniquely named, writable subdirectory under `ADNI_ROOT` per scan. Place the ADNI1 FreeSurfer `brainmask.mgz` and `talairach.xfm` files together in that directory. [ADNI data access](https://adni.loni.usc.edu/data-samples/adni-data/)

```bash
export FREESURFER_HOME=/path/to/freesurfer
export FS_LICENSE=/path/to/freesurfer/license.txt
ADNI_ROOT=/path/to/adni1/freesurfer
WORK_DIR=/path/to/work
mkdir -p "$WORK_DIR"

bash preprocessing/registration/extract_brain_registration.sh "$ADNI_ROOT"
bash preprocessing/superres/build_volume_list.sh "$ADNI_ROOT" "$WORK_DIR/volumes.txt"
bash preprocessing/superres/process_all_volumes.sh \
  --volume_list "$WORK_DIR/volumes.txt" --superres_dir "$WORK_DIR/superres" \
  --gpus "0" --log_dir "$WORK_DIR/superres-logs"
python preprocessing/read_cache/read_cache_resume.py \
  --base_dir "$WORK_DIR/superres" --output "$WORK_DIR/adni_volume_cache_2048.h5"
```

Train the position-conditioned EDM on the coronal slice cache. This example uses three visible NVIDIA GPUs.

```bash
torchrun --standalone --nproc_per_node=3 train.py \
  --outdir="$WORK_DIR/training" --data="$WORK_DIR/adni_volume_cache_2048.h5" \
  --cond=1 --arch=ddpmpp --precond=edm --cbase=128 --cres=2,2,2,2 \
  --batch=96 --batch-gpu=32 --lr=1e-4 --dropout=0.05 --augment=0 \
  --duration=200 --fp16=1 --workers=4 --seed=1610395985
```

## 2. Generate a 3D volume

Set `CKPT` to a `network-snapshot-*.pkl` file from a run directory under `$WORK_DIR/training/`. The case study uses `network-snapshot-055017.pkl`.

```bash
CKPT=/path/to/network-snapshot-055017.pkl
OUT=./runs/seed-zero
CUDA_VISIBLE_DEVICES=0 bash sample_case_study.sh "$CKPT" "$OUT"
python check_volume.py "$OUT/sample_0000/sample.pt" --montage "$OUT/planes.png"
```

Pass the desired number of volumes as the optional third argument to `sample_case_study.sh`. The default is `1`.

## Acknowledgments

The training code adapts NVIDIA's [EDM implementation](https://github.com/NVlabs/edm). See the [license](LICENSE.txt).

We thank the authors and maintainers of [Score Jacobian Chaining (SJC)](https://github.com/pals-ttic/sjc), [Instant-NGP](https://github.com/NVlabs/instant-ngp), [tiny-cuda-nn](https://github.com/NVlabs/tiny-cuda-nn), and [FreeSurfer](https://github.com/freesurfer/freesurfer).

## Citation

If you find this code useful in your research, please cite our paper.

```bibtex
@inproceedings{chen2026noise,
  title     = {Noise-Level {KL} Rates for Multi-Marginal {Schr{\"o}dinger} Bridge Surrogates},
  author    = {Chen, Hui and Xu, Shen and Singh, Vikas},
  booktitle = {Advances in Neural Information Processing Systems},
  year      = {2026},
  url       = {https://openreview.net/forum?id=gdWlrJdblF}
}
```

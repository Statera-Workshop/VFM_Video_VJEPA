# VFM_Video_VJEPA

**Phase 2 item `V_JEPA` - S-verification (works + converges on simple data) on FashionLetters36**

Part of the Physical AI Spider Grid (PAI-SG) Phase 2 series of the Statera Working Group. This repository is at the **S level**: one setting, no tuning, seed 777 (other seeds where listed). It shows that the method runs and converges on the controlled data named above; it is not a benchmark, and differences smaller than the seed spread below are not evidence. The detailed verification (D) is added later.

## Status

| item | function (Taxonomy v0.8) | learning paradigm | evidence_level | S verdict (seed 777) | value |
|---|---|---|---|---|---|
| V_JEPA | M03 representation.feature_embedding | none here (public pretrained weights) | inference only | pass | 0.175 (1 seed) |

## Method

Frozen V-JEPA (v1) ViT-L/16 target encoder from the facebookresearch/jepa release (vitl16.pth.tar, loaded key for key into a local ViT with the same layout) embeds the first and the last 16 frames of each clip at 224 px; recall@1 of retrieving the same sequence among 200 (chance 0.005); reference: mean-frame pixels. The same protocol with V-JEPA 2 is in VFM_Video_VJEPA2 (0.590, 8 + 8 frames). Weights are not redistributed (the jepa repository is released under CC BY-NC 4.0).

Paper: Bardes et al., Revisiting Feature Prediction for Learning Visual Representations from Video (V-JEPA), arXiv:2404.08471

## Results (Moving-FL36 clips, 32 frames, 200 test sequences)

| run | seed | S verdict | metric | value | loss first 10 % -> last 10 % | GPU-h | details |
|---|---|---|---|---|---|---|---|
| w3_vjepa1 | 777 | pass | clip_recall1 | 0.175 | - -> - | 0.22 | pixel_recall1=0.020, feat_dim=1024, params_m=305.500, peak_vram_gb=0.730 |

S verdict rule (S-infer / S-run): loads, runs on every sample with finite output, and the value is at least the job's minimum (stored in `results/<run>/result.json`); nothing is trained.

## Weights (Release v1.0)

No trained weights: the public pretrained weights named under Method are downloaded at run time and are not redistributed here.

## Reproduce

```bash
git clone https://github.com/Statera-Workshop/OD_Image_1-Stage_CenterNet od_repo && git -C od_repo checkout f323948   # FL36 generator + detector code
export P2_ROOT=$PWD/p2 P2_OD_REPO=$PWD/od_repo   # FL36: generate with od_repo/data_processing_fl36.py into $P2_ROOT/datasets
cd code
python p2_w3.py --method vjepa1 --name w3_vjepa1
```

Environment of the results: RTX 4070 Laptop 8 GB, Ubuntu, PyTorch 2.5.1 + CUDA 12.4, torchvision 0.20.1. The FL36 generator comes from the OD repository cloned above; the other data are named in the Results heading.

## Limitations

- S level: one seed per row, no hyper-parameter search, short schedules (CenterNet 30 epochs; official 140).
- The data are small and controlled; nothing here is a robot, Jetson or driving-stack result.
- Laptop GPU numbers (time, memory) are for reference only.

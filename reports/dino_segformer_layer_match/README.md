# Matching DINO layers to SegFormer stages on ACDC

## Best layer matches

Across **4,006 non-reference images**, CKA and SSM selected the same DINO layers for SegFormer stages 1 and 2. For stages 3 and 4, CKA selected layer 24 and SSM selected layer 15.

| SegFormer Stage | Best DINO layer (CKA) | CKA | Best DINO layer (SSM) | SSM |
|---|---:|---:|---:|---:|
| stage1 | 6 | 0.780021 | 6 | 0.799037 |
| stage2 | 12 | 0.663252 | 12 | 0.781494 |
| stage3 | 24 | 0.635065 | 15 | 0.770631 |
| stage4 | 24 | 0.726037 | 15 | 0.711459 |

Full measurements for each layer are available in [layer_similarity.csv](layer_similarity.csv).

## Dataset

The experiment used the `train`, `val`, and `test` splits from `/mnt/d/ACDC`. It compared feature similarity without using semantic labels.

- By condition: `fog=1000`, `night=1006`, `rain=1000`, `snow=1000`
- By split dir: `train=1600`, `val=406`, `test=2000`, `train_ref=0`, `val_ref=0`, `test_ref=0`
- By ref flag: `non_ref=4006`, `ref=0`

## Preprocessing

Both models received the same input. We resized each image so its shorter side measured 1,072 pixels, then took a deterministic 1,072 × 1,072 center crop.

For CKA and SSM, we used adaptive pooling to produce a 67 × 67 token grid. The visualization grid was also 67 × 67. Setting `--viz_grid_size 0` uses DINO’s native token grid.

## Token similarity maps

1. Use the normalized coordinates `anchor_x` and `anchor_y` to select an anchor token on the grid. Mark its position on the input image with a red cross.
2. Compute the cosine similarity `cos(z_p, z_q)` between the anchor token `z_p` and each token `z_q` in the same layer.
3. Reshape the similarity vector to `[H_p, W_p]`, apply min-max normalization, and render the heatmap with the `viridis` colormap.

## Three images with the lowest agreement scores

| Case | Score | Image path |
| --- | ---: | --- |
| 1 | 0.545002 | `/mnt/d/ACDC/rgb_anon_trainvaltest/rgb_anon/night/test/GOPR0364/GOPR0364_frame_000795_rgb_anon.png` |
| 2 | 0.545442 | `/mnt/d/ACDC/rgb_anon_trainvaltest/rgb_anon/rain/train/GP020400/GP020400_frame_000325_rgb_anon.png` |
| 3 | 0.584130 | `/mnt/d/ACDC/rgb_anon_trainvaltest/rgb_anon/rain/test/GOPR0572/GOPR0572_frame_000372_rgb_anon.png` |

## Figures

All paths are relative to the experiment output directory.

| File | Contents |
| --- | --- |
| `figures/cka_overall_heatmap.png` | Overall CKA scores by layer and stage |
| `figures/ssm_overall_heatmap.png` | Overall SSM scores by layer and stage |
| `figures/best_layer_per_stage.png` | Best-matching DINO layer for each SegFormer stage |
| `viz_stream/latest.png` | Latest token similarity map, updated during the run |
| `viz_stream/viz_*.png` | Snapshots saved at regular intervals |
| `qualitative/low_agreement_01.png` through `qualitative/low_agreement_03.png` | The three lowest-agreement examples |

## Next experiment

Fix the DINO layer assignment for each SegFormer stage and run one training experiment with a separate weight for each stage’s feature alignment loss.

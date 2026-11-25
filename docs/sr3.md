# sr3.py

`sr3.py` is the super-resolution model the project trains. It follows the SR3 setup from Saharia et al. (2022), where a U-Net predicts the noise that was added to a sharp image and the bicubic upsample is an extra input. The schedule cites the Janspiry SR3 training loop as the public code this design started from. `train_sr3.py`, `evaluate_sr3.py`, and `check_step3.py` all construct the `SR3` class in this file.

Pixels inside the module are in [-1, 1]. The dataset yields [0, 1], and the training and scoring scripts rescale before they call in.

## What the network sees

The U-Net input is 6 channels, the bicubic condition concatenated with the noisy image. The output is 3 channels, the noise prediction. The noise step, and the land-use index when the class embedding is on, enter as one vector added inside each residual block.

`timestep_embedding` maps the integer step to sines and cosines, with `base` frequencies. A two-layer MLP (`temb`) lifts that to length `base * 4`. `cemb` is an embedding table from the 21 classes into the same length. `forward` adds the class vector to the timestep vector when `use_class` is true. When `use_class` is false the table is still created, and `forward` leaves it out of the sum. A changed label has to move the noise prediction when the embedding is on, and it has to leave the prediction alone when the embedding is off. `check_step3.py` runs both of those cases on one batch. The embedding receives a gradient only in the first of them.

Each `Block` is group norm, a 3x3 convolution, a per-channel add of the timestep vector, group norm, and a second 3x3. A 1x1 convolution aligns the skip when the channel counts differ. Group norm uses 8 groups, which divides base 32 (the Step 3 check) and base 64 (the scored runs).

Widths are `base`, `2 * base`, `4 * base`, and `8 * base`. The scored models use base 64, so the widths are 64, 128, 256, and 512. There are four stages with two blocks each. Downsampling is 2x2 average pooling, and upsampling is nearest-neighbor by 2, then a concatenation with the skip stored on the way down. Self-attention runs once, at the bottleneck, after the third downsample, where the map is one eighth of the input on each side. The last layer is a 3x3 convolution to 3 channels.

`results/step6/phase1.md` records 17,947,971 parameters for that U-Net, class embedding included. The class-free checkpoint has the same count, because the embedding table exists either way and `use_class` only decides whether `forward` adds it.

## Noise schedule and loss

The constructor takes `steps` (200 on the scored runs), `base`, `num_classes`, `use_class`, and `residual`. Betas are a linear ramp from `1e-4 * 1000 / steps` to `0.02 * 1000 / steps`. At 200 steps that ramp is 0.0005 to 0.1. The endpoints are the usual 1,000-step values, scaled by `1000 / steps`, so a shorter schedule still ends near pure noise. `abar` is the cumulative product of `1 - beta`, the share of the original signal left at step `t`.

`loss` draws a step `t` for each image in the batch, draws unit Gaussian noise, and builds

`sqrt(abar) * image + sqrt(1 - abar) * noise`.

The network sees the condition, that noisy tensor, `t`, and the label. The training target is the noise that was drawn. Each image contributes a mean squared error, and the batch loss is a weighted mean of those. The weight is the min-SNR form with gamma 5, `min(SNR, 5) / SNR`, where `SNR = abar / (1 - abar)`. Almost-clean steps have a very large SNR, and the cap at 5 keeps them from taking over the average. At an SNR of 5 or lower the weight is 1, including a fully noised step.

`diffused_image` decides what `image` is in that formula. With `residual` off, the network diffuses the sharp target. With `residual` on, it diffuses `(target - condition) / 2`. The division by 2 keeps the residual near [-1, 1], the same range as a sharp image after the [0, 1] to [-1, 1] scale. Both checkpoints scored in Phase 1 were trained with `residual` on.

## Sampling

`sample` is DDIM with eta 0 (Song, Meng, and Ermon, 2021). It starts from Gaussian noise shaped like the condition and visits `ddim_steps` indexes from `steps - 1` down to 0, spaced evenly and then rounded. At each index the network predicts the noise, the code forms a clamped estimate of the clean diffused image, and the next tensor is a mix of that estimate and the predicted noise. The direction of the mix is that predicted noise, which is the eta-0 DDIM update.

The tensor is clamped to [-1, 1] at the end. On a residual model that tensor is the denoised residual, and the photo is `condition + 2 * residual`, clamped again. The factor of 2 undoes the `/ 2` used in training.

If `samples` is greater than 1, the chain runs that many times and the finished photos are averaged. The residual is added back on each chain before the average, so the factor of 2 is applied to every draw and the photos are what get averaged. The eight-draw probe in [dataset/README.md](../dataset/README.md) uses that path. The Phase 1 table is one draw per test image.

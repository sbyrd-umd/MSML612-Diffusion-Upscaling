# srcnn.py

Taner Bulbul's `srcnn.py` holds the shared image loader and the SRCNN baseline. `train_srcnn.py` and `evaluate_bicubic_srcnn.py` import it, and the diffusion dataset in `ucmerced_sr3.py` subclasses `UCMercedPairs` so the bicubic resize stays in one function.

## The pair

`load_split` reads `split.json` next to the code, checks that train, validation, and test are lists, checks that `image_size` is 256, and resolves paths under `ucmerced/UCMerced_LandUse/Images`.

`load_rgb_image` opens a TIFF as RGB and rejects any file that is not 256x256. `make_bicubic_pair` resizes that photo to 64x64 with Pillow's bicubic filter, then resizes the 64x64 image back to 256x256 with the same filter. The 64x64 result is the low-resolution input, the 256x256 resize is the condition the models see, and the untouched photo is the target. The resize keeps the scene in the same frame, which is the Step 1 check that a runway has not been cropped or shifted.

`image_to_tensor` divides by 255, so values sit in [0, 1], and permutes the array to channel-first shape `(3, H, W)`.

`UCMercedPairs` is the PyTorch dataset for the baseline. `__getitem__` returns the bicubic condition and the original target, and that pair is everything SRCNN trains on. The 64x64 tensor and the land-use class are added later, by the diffusion loader in `ucmerced_sr3.py`. A missing image raises `FileNotFoundError` and tells you to run `prepare_ucmerced.py`.

## The network

`SRCNN` is the three-convolution network from Dong et al. (2016), with padding chosen so the output is the same height and width as the input.

The first layer is a 9x9 convolution from 3 channels to 64, padding 4, then ReLU. The second is a 1x1 convolution from 64 to 32, then ReLU. The third is a 5x5 convolution from 32 to 3, padding 2, with no activation after it. That 9-1-5 layout is the one WorldStrat uses, so a later satellite comparison can keep the same baseline architecture.

The last layer can emit values outside [0, 1]. `evaluate_bicubic_srcnn.py` clips the prediction before PSNR, SSIM, and LPIPS. Training compares the raw output with the target under mean squared error, and the clip happens only in that evaluation script.

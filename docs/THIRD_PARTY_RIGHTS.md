# Third-party rights and redistribution boundaries

This repository's [MIT LICENSE](../LICENSE) applies to original SST-ReID code
and software documentation released by its rightful copyright holders. It does
**not** authorize relicensing external code, datasets, benchmark images,
pretrained weights or other materials owned by third parties.

Dependencies include PyTorch and torchvision (EfficientNet-B0). Consult their
independent license notices for any redistribution. Historical experiments use
OSNet/Torchreid (`https://github.com/KaiyangZhou/deep-person-reid`); the
upstream OSNet implementation and pretrained weights are not bundled here and
must be obtained from their publisher subject to the applicable terms.

Datasets including Market-1501 and CUHK03 are NOT bundled. Do not upload their
images or raw datasets to GitHub/PyPI. Reproducing Market-1501 pedestrian
photos in an open-access journal article requires a separate permissions check.

## Required before public release

Confirm that every included source file is original, permissibly derived, or
otherwise authorized for distribution, and that coauthors/contributors have
approved the MIT grant. The present package supplies a standard MIT license
file but this review must still be carried out by the rights holders.

# AmbiCOD

Official repository for **AmbiCOD**, a lightweight camouflaged object detection method based on frequency--semantic discrepancy awareness and structure calibration.

## Release status

This initial release includes the training and inference entry points, shared libraries, and utility code:

- `train_CC.py`
- `test_CC.py`
- `lib/`
- `Utils/`

The architecture implementation (`net/setr_Y.py`, `net/backbone.py`, and `net/setr_moudel.py`) will be released after the paper is accepted. Consequently, the currently released training and test scripts are provided for transparency but cannot be executed end to end until the `net/` directory is available.

## Resources

- Pretrained checkpoints: [Google Drive](https://drive.google.com/drive/folders/1rBV8tzryAd75OV6R_VnaALcKnKtuurb6?usp=drive_link)
- Prediction maps: [Google Drive](https://drive.google.com/file/d/1Z_hB1J1UOze0stKE6t4THNbMqKzmrSJT/view?usp=drive_link)
- COD datasets: please refer to [SINet](https://github.com/DengPingFan/SINet)
- Pretrained backbone weights: [Google Drive](https://drive.google.com/drive/folders/1pSMzZazSQom3F8N3_enwG0s-Yjo1t6Sh?usp=drive_link)

## Environment

The scripts require Python with PyTorch, TorchVision, NumPy, OpenCV, Pillow, and TensorBoard (or TensorBoardX). A CUDA-enabled PyTorch installation is recommended.

## Planned usage

After the network implementation is released, place the dataset under the layout expected by `train_CC.py` and `test_CC.py`, download a checkpoint, and run:

```bash
python train_CC.py
python test_CC.py --pth_path /path/to/checkpoint.pth
```
## Data Availability
The code and experimental artifacts are available through the public AmbiCOD repository. The accompanying Google Drive links are provided for direct access and lack a DOI-backed persistent identifier.

Please cite the accompanying paper if you use this code or the released predictions.

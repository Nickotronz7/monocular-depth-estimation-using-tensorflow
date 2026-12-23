# Monocular depth estimation with TensorFlow

Graduation project for the Licentiate in Computer Engineering at the Instituto Tecnológico de Costa Rica (2023). A small convolutional network, written with TensorFlow/Keras, estimates **one depth value** for an RGB photo. The model is converted to TensorFlow Lite and run on a Raspberry Pi, where its inference time and memory use are measured and compared with a PC.

## What it does, and what it does not

- **Input:** one RGB image, resized to 256x256.
- **Output:** a single number, the predicted depth for the whole image.
- **It is not a dense depth map.** The network regresses one value per image, so it does not give a depth for each pixel. A per-pixel version (an encoder-decoder such as a U-Net) is the natural next step and is not implemented here.
- **No accuracy figures are recorded in this repository.** The notebook outputs were not kept, and there is no ground-truth comparison for the benchmark images. The Raspberry Pi and PC runs below check speed, memory and that the converted model gives the same answer on both devices.

## Model

Keras `Sequential` network defined in `IA.ipynb`:

| Stage | Layers |
|---|---|
| Feature extraction | 4 x (Conv2D 3x3 + MaxPooling 2x2), with 32, 64, 128 and 256 filters, ReLU |
| Head | Flatten, then Dense 512, 256 and 128 (ReLU), each followed by Dropout 0.5 (see the note below about the 128 layer) |
| Output | Dense 1, linear |

The Dense 128 layer was added to the notebook in the last commit before the benchmark files, and `my_model.tflite` was last exported before that change. The shipped `.tflite` therefore has the head without the 128 layer (Dense 512 and 256), and its file size matches that layout. Re-running the notebook and exporting again produces the version with three dense layers.

Training setup: Adam (learning rate 1e-4), mean squared error, batch size 32, 100 epochs, images loaded with `image_dataset_from_directory` using a training set and a validation split. The data comes from the outdoor scenes of [DIODE](https://diode-dataset.org/) (Dense Indoor and Outdoor DEpth). The dataset is not included in this repository, and the paths in the notebook point to the author's machine.

## Raspberry Pi benchmark

`my_model.tflite` (about 100 MB) is the trained model converted with `tf.lite.TFLiteConverter`. Ten test photos in `pics/` were run through it on a Raspberry Pi with `tflite_runtime` (`runAI.py`) and on a PC with full TensorFlow (`runIA.py`). Memory was measured with `memory_profiler`. Raw per-image output is in `resultsPi/` and `resultsPC/`.

| | Raspberry Pi (`tflite_runtime`) | PC (TensorFlow) |
|---|---|---|
| Inference time, mean of 10 images | 0.275 s (0.269 to 0.287 s) | 0.039 s (0.038 to 0.040 s) |
| Peak process memory, mean | about 258 MiB | about 591 MiB |

The predicted values agree between the two devices on all ten images (for example 3.5787 on `pics/1.png`), which confirms that the converted model behaves the same on the Pi. The Pi is about 7 times slower per image, and its process uses less memory, most likely because it loads the lightweight TFLite runtime instead of full TensorFlow. The PC figure also includes TensorFlow itself, so it is not a like-for-like model-size comparison.

## Repository layout

| Path | Contents |
|---|---|
| `IA.ipynb` | Model definition, training, TFLite conversion and a first TFLite inference test (comments are in Spanish) |
| `runAI.py` | Inference script for the Raspberry Pi (`tflite_runtime`, `memory_profiler`) |
| `runIA.py` | The same script adapted to run on a PC with full TensorFlow |
| `my_model.tflite` | Trained model converted to TensorFlow Lite |
| `pics/` | Ten test photos |
| `resultsPi/`, `resultsPC/` | Output of `memory_profiler` for each test photo, one file per image |

## Running it

Install `tflite_runtime`, `numpy`, `Pillow` and `memory_profiler`, then edit the model and image paths at the top of `runAI.py` (they are the author's local paths) and run:

```bash
python runAI.py
```

`runIA.py` does the same with `tensorflow` instead of `tflite_runtime`.

To build the `tflite_runtime` wheel for a 64-bit Raspberry Pi (aarch64, Python 3.9), from a TensorFlow source checkout:

```bash
sudo make -C tensorflow/lite/tools/pip_package docker-build TENSORFLOW_TARGET=aarch64 PYTHON_VERSION=3.9
```

## Known limitations

- One depth value per image, not a depth map.
- No stored training curves or accuracy metrics.
- Paths in the scripts and notebook are absolute and local.
- The 100 MB model is stored directly in Git rather than with Git LFS.

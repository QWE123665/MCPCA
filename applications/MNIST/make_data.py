"""Build the semi-synthetic MNIST contexts used in the paper.

Pre-built copy: MNIST.zip (64.6 MB) in the MCPCA_data Google Drive folder,
  https://drive.google.com/drive/folders/1aDvzXkTN8XeibHVKSMj-bgmHThXzBGho
It contains
  data/background.npy, data/foreground_0_2.npy, data/foreground_1_2.npy
      (10000 x 784 float64 each). These are the exact data used in the paper.
      Unzip into this folder to skip this script.
  comparison_matlab/  MATLAB comparison methods at rank 17; its .mat files are Git LFS
      pointer stubs (~130 bytes), not data. Not used here: see comparison_methods/.
This script builds the three .npy files from MNIST and ImageNet texture images by the same
procedure. Its digit blends equal those in MNIST.zip; its texture patches differ, because the
paper data indexed the photos in an unrecorded filesystem listing order. Photos are read in
sorted filename order here, so the output is the same on every machine.

Three contexts of 10,000 28x28 images (flattened to 784 pixels):
  background      : texture patches only, 50% grass / 50% cloud
  foreground_0_2  : random-strength blend of digits 0 and 2 on 80% grass / 20% cloud
  foreground_1_2  : random-strength blend of digits 1 and 2 on 80% cloud / 20% grass

Inputs
  * MNIST (keras copy). Read from ~/.keras/datasets/mnist.npz if present, otherwise
    downloaded to data/mnist.npz.
  * ImageNet images of the synsets n12102133 (grass) and n09247410 (cloud), one folder
    per synset. Pass the folder that contains the two synset subfolders with --texture-dir.

usage: python make_data.py --texture-dir /path/to/folder_with_n12102133_and_n09247410
writes data/background.npy, data/foreground_0_2.npy, data/foreground_1_2.npy
"""
import argparse
import math
import os
import urllib.request
from pathlib import Path

import numpy as np
from PIL import Image

HERE = Path(__file__).resolve().parent
DATA = HERE / "data"
MNIST_URL = "https://storage.googleapis.com/tensorflow/tf-keras-datasets/mnist.npz"
GRASS, CLOUD = "n12102133", "n09247410"
N = 10000


def patternimage(v):
    """A 784-vector (an image or a component) as a 28 x 28 image, shifted to start at 0."""
    return (v - v.min()).reshape(28, 28)


def load_mnist_train():
    path = Path.home() / ".keras" / "datasets" / "mnist.npz"
    if not path.exists():
        path = DATA / "mnist.npz"
        if not path.exists():
            DATA.mkdir(exist_ok=True)
            urllib.request.urlretrieve(MNIST_URL, path)
    with np.load(path) as f:
        return f["x_train"], f["y_train"]


def center_crop(im, size=100):
    """Same as resizeimage.resize_crop(im, [size, size]): centered crop, no resizing."""
    w, h = im.size
    if w < size or h < size:
        raise ValueError("image smaller than crop")
    left, top = (w - size) / 2, (h - size) / 2
    box = [int(math.ceil(x)) for x in (left, top, w - left, h - top)]
    return im.crop(box)


def load_textures(folder):
    images = []
    for filename in sorted(os.listdir(folder)):
        if filename.endswith((".JPEG", ".JPG", ".jpg")):
            try:
                im = center_crop(Image.open(os.path.join(folder, filename)).convert(mode="L"))
                images.append(np.reshape(im, [10000]))
            except Exception:
                pass
    return np.asarray(images, dtype=float) / 255


def random_patch(images, indices):
    img = images[np.random.choice(indices)].reshape(100, 100)
    loc = np.random.randint(70, size=2)
    return img[loc[0]:loc[0] + 28, loc[1]:loc[1] + 28].reshape(1, 784)


def main(texture_dir):
    # ---- digit blends
    X_train, y_train = load_mnist_train()
    np.random.seed(0)
    index_0 = np.random.choice(np.where(y_train == 0)[0], N, replace=True)
    index_1 = np.random.choice(np.where(y_train == 1)[0], N, replace=True)
    index_2 = np.random.choice(np.where(y_train == 2)[0], 2 * N, replace=True)
    strength = np.random.uniform(0, 1, (4, N))
    fg_0_2 = np.zeros((N, 28, 28))
    fg_1_2 = np.zeros((N, 28, 28))
    for i in range(N):
        fg_0_2[i] = (X_train[index_0[i]] * strength[0, i] + X_train[index_2[i]] * strength[1, i]) / 255
        fg_1_2[i] = (X_train[index_1[i]] * strength[2, i] + X_train[index_2[i + N]] * strength[3, i]) / 255

    # ---- textures: first half of each class for the foregrounds, second half for the background
    grass = load_textures(Path(texture_dir) / GRASS)
    cloud = load_textures(Path(texture_dir) / CLOUD)
    print("grass images:", grass.shape, "cloud images:", cloud.shape)
    np.random.seed(0)
    g = np.random.permutation(grass.shape[0]); g_target, g_bg = g[:len(g) // 2], g[len(g) // 2:]
    c = np.random.permutation(cloud.shape[0]); c_target, c_bg = c[:len(c) // 2], c[len(c) // 2:]

    background = np.zeros((N, 784))
    permuted_index = np.random.permutation(N)
    np.random.seed(0)
    for i in range(N // 2):
        background[permuted_index[i]] = random_patch(grass, g_bg)
        background[permuted_index[i + N // 2]] = random_patch(cloud, c_bg)

    def foreground(digits, major, major_idx, minor, minor_idx):
        out = np.zeros((N, 784))
        for i in range(int(N / 10 * 8)):
            out[i] = random_patch(major, major_idx)
        for i in range(int(N / 10 * 8), N):
            out[i] = random_patch(minor, minor_idx)
        for i in range(N):   # in place: a later row may draw an already-blended row
            out[i] = digits[i].reshape(1, -1) + out[permuted_index[i]]
        return out

    fg_0_2 = foreground(fg_0_2, grass, g_target, cloud, c_target)
    fg_1_2 = foreground(fg_1_2, cloud, c_target, grass, g_target)

    DATA.mkdir(exist_ok=True)
    np.save(DATA / "background.npy", background)
    np.save(DATA / "foreground_0_2.npy", fg_0_2)
    np.save(DATA / "foreground_1_2.npy", fg_1_2)
    print("wrote", DATA)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--texture-dir", required=True,
                    help=f"folder containing the {GRASS} (grass) and {CLOUD} (cloud) image folders")
    main(ap.parse_args().texture_dir)

"""Public datasets are downloaded on demand and cached outside version control."""
from pathlib import Path
import gzip
import hashlib
import struct
from urllib.request import urlretrieve
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
CACHE = ROOT / ".cache"
ART = ROOT / "artifacts"
FASHION_LABELS = ["T-shirt/top","Trouser","Pullover","Dress","Coat","Sandal","Shirt","Sneaker","Bag","Ankle boot"]
URLS = {
    "fashion-train-images.gz":"https://raw.githubusercontent.com/zalandoresearch/fashion-mnist/master/data/fashion/train-images-idx3-ubyte.gz",
    "fashion-train-labels.gz":"https://raw.githubusercontent.com/zalandoresearch/fashion-mnist/master/data/fashion/train-labels-idx1-ubyte.gz",
    "fashion-test-images.gz":"https://raw.githubusercontent.com/zalandoresearch/fashion-mnist/master/data/fashion/t10k-images-idx3-ubyte.gz",
    "fashion-test-labels.gz":"https://raw.githubusercontent.com/zalandoresearch/fashion-mnist/master/data/fashion/t10k-labels-idx1-ubyte.gz",
    "imdb.npz":"https://storage.googleapis.com/tensorflow/tf-keras-datasets/imdb.npz",
    "shakespeare.txt":"https://raw.githubusercontent.com/karpathy/char-rnn/master/data/tinyshakespeare/input.txt",
    "mnist.npz":"https://storage.googleapis.com/tensorflow/tf-keras-datasets/mnist.npz",
}
HASHES = {
    "fashion-train-images.gz":"3aede38d61863908ad78613f6a32ed271626dd12800ba2636569512369268a84",
    "fashion-test-images.gz":"346e55b948d973a97e58d2351dde16a484bd415d4595297633bb08f03db6a073",
    "imdb.npz":"69664113be75683a8fe16e3ed0ab59fda8886cb3cd7ada244f7d9544e4676b9f",
    "fashion-train-labels.gz":"a04f17134ac03560a47e3764e11b92fc97de4d1bfaf8ba1a3aa29af54cc90845",
    "fashion-test-labels.gz":"67da17c76eaffca5446c3361aaab5c3cd6d1c2608764d35dfb1850b086bf8dd5",
    "shakespeare.txt":"86c4e6aa9db7c042ec79f339dcb96d42b0075e16b8fc2e86bf0ca57e2dc565ed",
    "mnist.npz":"731c5ac602752760c8e48fbffcf8c3b850d9dc2a2aedcf2cc48468fc17b673d1",
}

def fetch(name):
    CACHE.mkdir(exist_ok=True)
    path = CACHE/name
    if not path.exists():
        partial = path.with_suffix(path.suffix+".part")
        urlretrieve(URLS[name], partial)
        partial.replace(path)
    if name in HASHES:
        with path.open("rb") as stream:
            digest = hashlib.file_digest(stream,"sha256").hexdigest()
        if digest != HASHES[name]:
            raise ValueError(f"Checksum mismatch for {name}. Remove the cached file and retry.")
    return path

def idx(name):
    with gzip.open(fetch(name),"rb") as stream:
        magic = struct.unpack(">I",stream.read(4))[0]
        dimensions = magic & 255
        if magic >> 8 != 8 or dimensions not in (1,3):
            raise ValueError("Unexpected IDX format.")
        shape = struct.unpack(">"+"I"*dimensions,stream.read(4*dimensions))
        return np.frombuffer(stream.read(),dtype=np.uint8).reshape(shape).copy()

def fashion():
    return tuple(idx("fashion-"+split+"-"+kind+".gz") for split,kind in
                 (("train","images"),("train","labels"),("test","images"),("test","labels")))

def digits():
    with np.load(fetch("mnist.npz")) as data:
        return tuple(data[k] for k in ("x_train","y_train","x_test","y_test"))

def imdb():
    # Keras distributes these token-index arrays as a NumPy object archive.
    # Verify the pinned official archive before opening it.
    path = fetch("imdb.npz")
    with np.load(path,allow_pickle=True) as data:
        return tuple(data[k] for k in ("x_train","y_train","x_test","y_test"))

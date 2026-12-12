"""Load the original GroupLens archive and make reproducible warm-user splits."""

from dataclasses import dataclass
from hashlib import sha256
from io import BytesIO, TextIOWrapper
import os
from pathlib import Path
from ssl import SSLCertVerificationError
import subprocess
import sys
from tempfile import NamedTemporaryFile
from urllib.error import URLError
from urllib.request import urlopen
from zipfile import ZipFile

import numpy as np


URL = "https://files.grouplens.org/datasets/movielens/ml-100k.zip"
DIGEST = "50d2a982c66986937beb9ffb3aa76efe955bf3d5c6b761f4e3a7cd717c6a3229"
DEFAULT_ARCHIVE = Path(__file__).resolve().parent / "data" / "ml-100k.zip"
DEFAULT_SEED = 3106


def save_bytes(path, content):
    """Replace the destination only after a complete write to the same directory."""
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = NamedTemporaryFile(dir=path.parent, delete=False)
    temp_path = Path(temporary.name)
    try:
        with temporary:
            temporary.write(content)
        temp_path.replace(path)
    finally:
        temp_path.unlink(missing_ok=True)


def read_archive(path):
    """Cache a verified download. A manually supplied copy works offline."""
    if path.is_file():
        content = path.read_bytes()
        if sha256(content).hexdigest() != DIGEST:
            raise ValueError(f"Checksum mismatch for {path}. Replace it with the official ml-100k.zip.")
        return content

    print(f"Downloading MovieLens 100K from GroupLens to {path} ...", flush=True)
    try:
        with urlopen(URL, timeout=60) as response:
            content = response.read()
    except URLError as error:
        if sys.platform != "win32" or not isinstance(error.reason, SSLCertVerificationError):
            raise
        print("Python could not verify the certificate. Retrying with Windows curl ...", flush=True)
        curl = Path(os.environ.get("SystemRoot", r"C:\Windows")) / "System32" / "curl.exe"
        try:
            result = subprocess.run([str(curl), "--disable", "--fail", "--silent", "--show-error",
                                     "--location", "--proto", "=https", "--proto-redir", "=https",
                                     "--max-time", "60", URL], check=True, stdout=subprocess.PIPE)
        except (OSError, subprocess.CalledProcessError) as curl_error:
            raise OSError(f"Download failed. Download {URL} in your browser, create the folder "
                          f"{path.parent} if needed, and save the ZIP as {path}. Then run again.") from curl_error
        content = result.stdout
    if sha256(content).hexdigest() != DIGEST:
        raise ValueError("The downloaded archive did not match the expected SHA-256 checksum.")
    save_bytes(path, content)
    return content


def load_movies(path=DEFAULT_ARCHIVE):
    """Return a user-by-movie matrix (0 means missing) and aligned movie titles."""
    with ZipFile(BytesIO(read_archive(path))) as archive:
        with archive.open("ml-100k/u.data") as stream:
            records = np.loadtxt(stream, dtype=np.int32, usecols=(0, 1, 2))
        titles = {}
        with archive.open("ml-100k/u.item") as stream:
            for row in TextIOWrapper(stream, encoding="latin-1"):
                movie_id, title, _ = row.split("|", 2)
                titles[int(movie_id)] = title
    ratings = np.zeros((records[:, 0].max(), max(titles)), dtype=np.uint8)
    ratings[records[:, 0] - 1, records[:, 1] - 1] = records[:, 2]
    return ratings, [titles[i] for i in range(1, len(titles) + 1)]


@dataclass
class Split:
    train: np.ndarray
    holdout: np.ndarray
    validation_users: np.ndarray
    test_users: np.ndarray


def split_ratings(ratings, seed=DEFAULT_SEED):
    """Keep 70% per user for fitting. Divide held-out users into disjoint cohorts."""
    rng = np.random.default_rng(seed)
    users = rng.permutation(len(ratings))
    middle = len(users) // 2
    train = ratings.copy()
    holdout = np.zeros_like(ratings)
    for user, row in enumerate(ratings):
        films = np.flatnonzero(row)
        if len(films) < 2:
            raise ValueError("Each viewer needs at least two ratings for this experiment.")
        count = max(1, int(len(films) * 0.30))
        hidden = rng.choice(films, size=count, replace=False)
        holdout[user, hidden] = row[hidden]
        train[user, hidden] = 0
    return Split(train, holdout, np.sort(users[:middle]), np.sort(users[middle:]))

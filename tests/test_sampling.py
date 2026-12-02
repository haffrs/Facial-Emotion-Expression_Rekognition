"""Uji extract_until_target: jumlah target per kelas tercapai, tanpa duplikat, hanya dari kolam yang diberikan."""
import numpy as np

from src.sampling import extract_until_target


class _Src:
    def __init__(self, labels):
        self.labels = np.asarray(labels)

    def get_image(self, i):
        return np.full((4, 4), i % 255, np.uint8)       # nilai piksel = indeks (agar fake extractor tahu id-nya)


class _Pre:
    detector = object()

    def __init__(self, fail):
        self.fail = set(fail)
        self.last_batch_detected = []

    def process_batch(self, imgs, already_cropped=False):
        self.last_batch_detected = [int(im[0, 0]) not in self.fail for im in imgs]
        return np.stack([im.astype(np.float32) for im in imgs])


class _Ext:
    feature_dim = 3

    def extract(self, batch):
        return np.stack([np.full(3, b[0, 0], np.float32) for b in batch])


def _setup(n_per_class=60, K=3, fail_mod=4):
    labels = np.repeat(np.arange(K), n_per_class)
    idx_all = np.arange(len(labels))
    fail = [i for i in idx_all if i % fail_mod == 0]            # 25% gagal deteksi
    return _Src(labels), idx_all, _Pre(fail), _Ext()


def test_target_reached_with_extra_candidates():
    src, pool, pre, ext = _setup()
    init = np.concatenate([np.where(src.labels == c)[0][:20] for c in range(3)])     # target 20 per kelas
    res = extract_until_target(src, init, pool, pre, ext, batch_size=8, seed=0, n_classes=3)
    assert res["kept"].tolist() == [20, 20, 20] and res["shortfall"].sum() == 0
    assert len(set(res["indices"].tolist())) == len(res["indices"])                   # tanpa duplikat
    assert not (set(res["indices"].tolist()) & set(pre.fail))                          # hanya wajah terdeteksi
    assert (res["attempted"] > res["kept"]).all()                                      # memang butuh kandidat tambahan


def test_only_draws_from_given_pool_and_reports_shortfall():
    src, pool, pre, ext = _setup()
    small_pool = np.concatenate([pool[:90], [120, 121]])      # kelas 0 (0-59), separuh kelas 1 (60-89), kelas 2 hanya 2 gambar
    init = np.array([0, 1, 2, 3, 60, 61, 62, 63, 64, 65, 120, 121])
    res = extract_until_target(src, init, small_pool, pre, ext, batch_size=8, seed=0, n_classes=3)
    assert set(res["indices"].tolist()) <= set(small_pool.tolist())                    # tidak keluar kolam (tanpa kebocoran)
    assert res["shortfall"][2] == 1                                                    # 120 gagal deteksi & tak ada kandidat pengganti
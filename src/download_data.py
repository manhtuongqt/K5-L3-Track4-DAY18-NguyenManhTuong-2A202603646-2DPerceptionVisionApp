"""Tải một phần HaGRID Sample 30k 384p (CC BY-SA 4.0) mà không cần tải cả file zip 1 GB.

    python src/download_data.py                       # 5 cử chỉ mặc định
    python src/download_data.py --classes fist palm   # chọn lớp khác

Zip trên Hugging Face lưu ảnh dạng không nén, ảnh của mỗi lớp nằm liền nhau.
Script đọc mục lục zip bằng HTTP Range, rồi tải đúng đoạn byte của từng lớp
(có thể tải tiếp nếu bị ngắt) và cắt ra từng ảnh JPEG. Chỉ dùng thư viện chuẩn.
"""
from __future__ import annotations

import argparse
import io
import struct
import sys
import time
import urllib.request
import zipfile
from pathlib import Path

REPO = "cj-mills/hagrid-sample-30k-384p"
REVISION = "40b00da827c57b98efb5bc73f5abf49307c713d4"  # ghim phiên bản để chạy lại ra cùng dữ liệu
URL = f"https://huggingface.co/datasets/{REPO}/resolve/{REVISION}/hagrid-sample-30k-384p.zip"
PREFIX = "hagrid-sample-30k-384p/"
DEFAULT_CLASSES = ["fist", "palm", "one", "peace", "like"]
ROOT = Path(__file__).resolve().parents[1]


def _open(url: str, start: int | None = None, end: int | None = None, timeout: int = 120):
    headers = {"User-Agent": "lab-downloader"}
    if start is not None:
        headers["Range"] = f"bytes={start}-{'' if end is None else end}"
    return urllib.request.urlopen(urllib.request.Request(url, headers=headers), timeout=timeout)


class HTTPFile(io.RawIOBase):
    """File-like chỉ đọc, mỗi lần read là một HTTP Range request."""

    def __init__(self, url: str):
        self.url, self.pos = url, 0
        with _open(url, 0, 0) as r:
            self.size = int(r.headers["Content-Range"].split("/")[-1])

    def seekable(self): return True
    def readable(self): return True
    def tell(self): return self.pos

    def seek(self, off, whence=0):
        self.pos = {0: off, 1: self.pos + off, 2: self.size + off}[whence]
        return self.pos

    def readinto(self, b):
        n = min(len(b), self.size - self.pos)
        if n <= 0:
            return 0
        with _open(self.url, self.pos, self.pos + n - 1) as r:
            data = r.read()
        b[:len(data)] = data
        self.pos += len(data)
        return len(data)


CHUNK = 4 << 20
WORKERS = 8


def _fetch_chunk(url: str, start: int, end: int, dest: Path, retries: int = 40) -> int:
    """Tải byte [start, end] vào dest; mạng ngắt hoặc treo quá 30 s thì tải tiếp từ chỗ dừng."""
    total = end - start + 1
    for attempt in range(retries):
        have = dest.stat().st_size if dest.exists() else 0
        if have >= total:
            return total
        try:
            with _open(url, start + have, end, timeout=30) as r, open(dest, "ab") as f:
                while chunk := r.read(1 << 16):
                    f.write(chunk)
        except OSError:
            time.sleep(min(2 ** attempt, 20))
    if not dest.exists() or dest.stat().st_size < total:
        sys.exit(f"Không tải đủ {dest}")
    return total


def fetch_range(url: str, start: int, end: int, dest: Path) -> None:
    """Chia [start, end] thành khối 4 MB, tải song song nhiều kết nối, rồi ghép lại thành dest."""
    from concurrent.futures import ThreadPoolExecutor, as_completed
    if dest.exists() and dest.stat().st_size == end - start + 1:
        return
    parts = [(s, min(s + CHUNK, end + 1) - 1, dest.with_name(f"{dest.name}.{i:04d}"))
             for i, s in enumerate(range(start, end + 1, CHUNK))]
    t0, done, total = time.time(), 0, end - start + 1
    with ThreadPoolExecutor(WORKERS) as ex:
        futs = [ex.submit(_fetch_chunk, url, s, e, p) for s, e, p in parts]
        for fut in as_completed(futs):
            done += fut.result()
            rate = done / max(time.time() - t0, 1e-6) / 1024
            print(f"  {dest.name}: {done / 2**20:6.1f}/{total / 2**20:.1f} MB  ~{rate:5.0f} KB/s", flush=True)
    with open(dest, "wb") as f:
        for _, _, p in parts:
            f.write(p.read_bytes())
            p.unlink()


def local_data_offset(blob: bytes, rel: int) -> int:
    """Vị trí bắt đầu dữ liệu của một entry tính từ local file header (30 byte + tên + extra)."""
    sig, = struct.unpack_from("<I", blob, rel)
    assert sig == 0x04034B50, "sai chữ ký local header"
    name_len, extra_len = struct.unpack_from("<HH", blob, rel + 26)
    return rel + 30 + name_len + extra_len


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--classes", nargs="+", default=DEFAULT_CLASSES)
    ap.add_argument("--out", type=Path, default=ROOT / "data" / "raw")
    ap.add_argument("--max-per-class", type=int, default=1000,
                    help="lấy N ảnh đầu của mỗi lớp theo thứ tự trong zip (để tải liền một đoạn; tên ảnh là UUID nên không theo người); 0 = tất cả")
    args = ap.parse_args()
    out = args.out
    cache = out / "_ranges"
    cache.mkdir(parents=True, exist_ok=True)

    print("Đọc mục lục zip...")
    remote = HTTPFile(URL)
    z = zipfile.ZipFile(io.BufferedReader(remote, 1 << 20))
    infos = {i.filename: i for i in z.infolist()}

    ann = infos[PREFIX + "annotations_df.parquet"]
    ann_path = out / "annotations_df.parquet"
    if not ann_path.exists():
        print("Tải annotations_df.parquet")
        part = cache / "annotations.part"
        hdr = 30 + len(ann.filename.encode()) + 200  # đủ cho extra field
        fetch_range(URL, ann.header_offset, ann.header_offset + hdr + ann.compress_size, part)
        blob = part.read_bytes()
        s = local_data_offset(blob, 0)
        ann_path.write_bytes(blob[s:s + ann.compress_size])
        part.unlink()

    for cls in args.classes:
        folder = f"{PREFIX}hagrid_30k/train_val_{cls}/"
        entries = sorted((i for n, i in infos.items() if n.startswith(folder) and n.endswith(".jpg")),
                         key=lambda i: i.header_offset)
        if not entries:
            sys.exit(f"Không có lớp {cls}")
        if args.max_per_class:
            entries = entries[:args.max_per_class]
        dst = out / "images" / cls
        if dst.exists() and len(list(dst.glob("*.jpg"))) == len(entries):
            print(f"{cls}: đã có {len(entries)} ảnh")
            continue
        assert all(i.compress_type == zipfile.ZIP_STORED for i in entries)
        lo = min(i.header_offset for i in entries)
        hi = max(i.header_offset + 30 + len(i.filename.encode()) + 200 + i.compress_size for i in entries)
        hi = min(hi, remote.size - 1)
        payload = sum(i.compress_size for i in entries)
        assert hi - lo < 1.1 * payload + 2**20, "ảnh của lớp không nằm liền nhau trong zip"
        print(f"{cls}: {len(entries)} ảnh, {(hi - lo) / 2**20:.1f} MB")
        part = cache / f"{cls}.part"
        fetch_range(URL, lo, hi, part)
        blob = part.read_bytes()
        dst.mkdir(parents=True, exist_ok=True)
        for i in entries:
            s = local_data_offset(blob, i.header_offset - lo)
            (dst / Path(i.filename).name).write_bytes(blob[s:s + i.compress_size])
        part.unlink()
        print(f"  -> {dst} ({len(entries)} ảnh)")
    print("Xong.")


if __name__ == "__main__":
    main()

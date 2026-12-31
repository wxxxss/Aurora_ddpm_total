"""下载 Polar/UVI 1997-01-10 的 STUDIO 输入数据。仅使用 Python 标准库。"""

import hashlib
import sys
import time
from http.client import HTTPException
from pathlib import Path
from urllib.request import Request, urlopen


ROOT = Path(__file__).resolve().parent / "raw_data"
BASE = "https://spdf.gsfc.nasa.gov/pub/data/polar/"
# 本地目录、NASA 目录、文件名、字节数、对应年份目录下 SHA1SUM 公布的校验值。
FILES = [
    ("ORB", "orbit/def_or", "po_or_def_19970110_v01.cdf", 500224,
     "e321f58bae4f6e7c40fa0a32ccabcf584c800fb5"),
    ("ATT", "orbit/def_at", "po_at_def_19970110_v01.cdf", 31744,
     "51659bdab460db53dc571bff06393437209f192b"),
    ("DSP", "orbit/def_pa", "po_pa_def_19970109_v05.cdf", 153088,
     "00005c5abbe628bf8787cc52c90bb8709ed86d0d"),
    ("DSP", "orbit/def_pa", "po_pa_def_19970110_v05.cdf", 153600,
     "b64c167eec3c13512e730649225839068f1cd29b"),
    ("IMG", "uvi/uvi_level1", "po_level1_uvi_19970110_v01.cdf", 214487502,
     "c11d9a669ba844285ed7187c1eec7e99d1b7ba28"),
]


def valid(path, size, expected):
    if not path.is_file() or path.stat().st_size != size:
        return False
    digest = hashlib.sha1()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest() == expected


def transfer(url, part, size):
    start = part.stat().st_size if part.exists() else 0
    if start >= size:
        start = 0
    headers = {"Range": f"bytes={start}-"} if start else {}
    with urlopen(Request(url, headers=headers), timeout=90) as response:
        if response.status == 200:
            start = 0  # 服务器未接受续传时重新写入，防止重复拼接。
        elif (response.status != 206 or
              response.headers.get("Content-Range") != f"bytes {start}-{size-1}/{size}"):
            raise OSError("服务器返回的文件范围异常")
        length = response.headers.get("Content-Length")
        if length is not None and length != str(size - start):
            raise OSError(f"响应长度异常，预期 {size-start} 字节，实际 {length}")
        if start:
            print(f"  从 {start:,} 字节处续传")
        done = start
        last = 0
        with part.open("ab" if start else "wb") as out:
            while chunk := response.read(65536):
                out.write(chunk)
                done += len(chunk)
                now = time.monotonic()
                if now - last >= 1 or done == size:
                    print(f"\r  {done/size:6.1%}  {done:,} / {size:,} 字节", end="", flush=True)
                    last = now
        print()
        if done != size:
            raise OSError("连接提前结束")


def download(folder, remote, name, size, expected):
    target = ROOT / folder / name
    target.parent.mkdir(parents=True, exist_ok=True)
    if valid(target, size, expected):
        print("  已存在，校验通过，跳过")
        return
    part = target.with_suffix(".cdf.part")
    url = f"{BASE}{remote}/1997/{name}"
    for attempt in range(1, 6):
        try:
            if not valid(part, size, expected):
                transfer(url, part, size)
                if not valid(part, size, expected):
                    raise OSError("SHA-1 校验失败，将重新下载")
            part.replace(target)
            print("  NASA SHA-1 校验通过")
            return
        except (OSError, HTTPException) as exc:
            print(f"\n  第 {attempt}/5 次下载失败，{exc}")
            if attempt == 5:
                raise
            time.sleep(2 ** attempt)


def main():
    print(f"Polar/UVI  1997-01-10 UTC\n数据目录  {ROOT}")
    failed = []
    for i, item in enumerate(FILES, 1):
        print(f"[{i}/{len(FILES)}] {item[0]}/{item[2]}", flush=True)
        try:
            download(*item)
        except (OSError, HTTPException):
            failed.append(item[2])
    if failed:
        print("未完成的文件：" + "、".join(failed))
        print("检查网络和磁盘空间后，重新运行同一命令即可续传。")
        return 1
    print("全部 5 个文件已下载并通过校验。")
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except KeyboardInterrupt:
        print("\n下载已暂停。重新运行同一命令即可续传。")
        sys.exit(130)

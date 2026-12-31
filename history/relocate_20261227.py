"""One-time relocation of Aurora yearly training outputs on 138."""

from pathlib import Path
import os, sys, hashlib, shutil, ctypes, time, fcntl, stat, json, re

H = Path("/home/docker")
C = H / "code/Aurora_DDPM_total"
D = H / "data/private/AuroraData"
A = "annual_1997_2006_Crgl9rF4"
B = "20261226T082500Z_911644"
old = H / "ovation_ddpm_runs"
new = D / old.name
live = H / "data/.aurora_open_Crgl9rF4"
tags = [
    "2006_conditional",
    "2006_unconditional",
    "1997_conditional",
    "1997_unconditional",
]
pending = (
    [Path(A) / "runtime"]
    + [Path(A) / (t + ".log") for t in tags]
    + [Path(A) / t / ".lock" for t in tags]
)
programs = ("train_year.py", "prepare_years.py")


def check(ok, msg):
    if not ok:
        raise RuntimeError(str(msg))


def digest(p):
    h = hashlib.sha256()
    with p.open("rb") as f:
        for b in iter(lambda: f.read(4194304), b""):
            h.update(b)
    return h.hexdigest()


def files(p):
    seq = sorted(p.rglob("*")) if p.is_dir() else [p]
    for v in seq:
        check(not v.is_symlink(), v)
        if v.is_file():
            yield v


def fresh(p):
    check(not os.path.lexists(p), "Destination exists " + str(p))


def copy(a, b):
    b.parent.mkdir(parents=True, exist_ok=True)
    if not b.exists():
        temp = b.with_name("." + b.name + ".part")
        fresh(temp)
        shutil.copyfile(a, temp)
        os.chmod(temp, stat.S_IMODE(a.stat().st_mode))
        os.replace(temp, b)
    check(
        b.is_file()
        and not b.is_symlink()
        and a.stat().st_size == b.stat().st_size
        and digest(a) == digest(b),
        b,
    )


def exchange(a, b):
    clib = ctypes.CDLL(None, use_errno=True)
    ret = clib.renameat2(-100, os.fsencode(a), -100, os.fsencode(b), 2)
    if ret != 0:
        raise OSError(ctypes.get_errno(), os.strerror(ctypes.get_errno()), str(a))


def clear_empty(root):
    for p in sorted(root.rglob("*"), reverse=True):
        if p.is_dir() and not p.is_symlink() and not any(p.iterdir()):
            p.rmdir()
    if not any(root.iterdir()):
        root.rmdir()


def static(src, dest):
    if src.is_symlink():
        check(src.resolve() == dest.resolve(), src)
        return
    if src.is_dir():
        pairs = [(a, dest / a.relative_to(src)) for a in files(src)]
    else:
        pairs = [(src, dest)]
    check(pairs, src)
    for a, b in pairs:
        copy(a, b)
    swap = src.with_name("." + src.name + ".ddpm-link")
    fresh(swap)
    swap.symlink_to(dest)
    try:
        exchange(src, swap)
    except OSError:
        swap.unlink()
        parked = src.with_name("." + src.name + ".ddpm-verified")
        fresh(parked)
        src.rename(parked)
        try:
            src.symlink_to(dest)
        except BaseException:
            parked.rename(src)
            raise
        swap = parked
    for a, b in pairs:
        item = swap / a.relative_to(src) if swap.is_dir() else swap
        check(digest(item) == digest(b), b)
        item.unlink()
    if swap.is_dir():
        clear_empty(swap)
    print("verified and linked", src, dest, flush=True)


def stage():
    check(H == Path.home() and C.is_dir() and D.is_dir(), "targets")
    static(H / "aurora_v3_smoke", D / "aurora_v3_smoke")
    static(H / "code/ovation_1996_2016.log", D / "ovation_data/ovation_1996_2016.log")
    dest = C / "history/ovation_20261225"
    static(H / "code/ovation_orig_backup_20261225", dest)
    temp = Path("/tmp/ovation_edit_20261225")
    if temp.exists():
        check(
            not temp.is_symlink()
            and temp.stat().st_uid == os.getuid()
            and {p.name for p in temp.iterdir()}
            == {"generate_ovation.py", "io.py", "ovation.yaml"},
            temp,
        )
        for f in files(temp):
            check(digest(f) == digest(dest / f.name), f)
            f.unlink()
        temp.rmdir()
    check(not old.is_symlink() and set(p.name for p in old.iterdir()) == {A, B}, old)
    fresh(live)
    new.mkdir(exist_ok=True, mode=0o700)
    (new / A).mkdir(exist_ok=True, mode=0o700)
    snapshots = {}
    for f in files(old):
        r = f.relative_to(old)
        if any(i == r or i in r.parents for i in pending):
            continue
        dest = new / r
        if r.parent == Path(A) and r.name in programs:
            dest = C / r.name
            if not (new / r).is_symlink():
                (new / r).symlink_to(dest)
            check((new / r).readlink() == dest, r)
        if r.parent.parent == Path(A) and r.parent.name in tags and f.suffix != ".pt":
            continue
        if r.parent.parent == Path(A) and r.parent.name in tags and dest.exists():
            check(not dest.is_symlink(), dest)
            if digest(f) != digest(dest):
                # Only replace a provisional copy from a previous preflight.
                tmp = dest.with_suffix(".pt.refresh")
                copy(f, tmp)
                os.replace(tmp, dest)
        stamp = (f.stat().st_ino, f.stat().st_mtime_ns)
        copy(f, dest)
        snapshots[r] = stamp
        if f.stat().st_size > 100000000:
            print("verified", r, flush=True)
    for r in pending:
        check((old / r).exists(), r)
        (new / r).parent.mkdir(exist_ok=True, parents=True)
        if not (new / r).is_symlink():
            (new / r).symlink_to(live / r)
        check((new / r).readlink() == live / r, r)
    # Check for changed checkpoints or an in-flight atomic save before switching.
    for t in tags:
        check(
            {p.name for p in (old / A / t).iterdir()}
            == {".lock", "latest.pt", "best.pt"},
            t,
        )
        log = (old / A / (t + ".log")).read_text()
        step, total = map(int, re.findall(r"update (\d+) / (\d+)", log)[-1])
        print(t, step, total)
        if total - step < 30 and "train_loss" not in log.splitlines()[-1]:
            raise RuntimeError("retry outside save window")
    for r, stamp in snapshots.items():
        f = old / r
        check((f.stat().st_ino, f.stat().st_mtime_ns) == stamp, f)
    check(len(list(new.glob("*/**/*.pt"))) == 12, "checkpoint count")
    live.symlink_to(new)
    try:
        exchange(old, live)
    except BaseException:
        live.unlink()
        raise
    check(old.resolve() == new and not live.is_symlink(), old)
    for r in pending:
        check((old / r).samefile(live / r), r)
    for r in snapshots:
        f = live / r
        check(digest(f) == digest(old / r), f)
        f.unlink()
    for p in [live / B, live / A / "cache"]:
        if p.exists():
            clear_empty(p)
    print(
        "Switched and verified",
        len(snapshots),
        "files; held open paths",
        len(pending),
        flush=True,
    )


def finish():
    check(
        old.is_symlink()
        and old.resolve() == new
        and live.is_dir()
        and not live.is_symlink(),
        "layout",
    )
    ids = json.loads((new / "active_processes.json").read_text())
    for pid, start in ids.items():
        f = Path("/proc") / pid / "stat"
        if f.exists() and f.read_text().split()[21] == start:
            return False
    locks = []
    for tag in tags:
        lock = (new / A / tag / ".lock").open("rb")
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        locks.append(lock)
    for r in pending:
        src = live / r
        dest = new / r
        if not dest.is_symlink():
            continue
        check(dest.readlink() == src and src.exists(), r)
        tmp = dest.with_name(".archive_" + dest.name)
        fresh(tmp)
        if src.is_dir():
            shutil.copytree(src, tmp)
            for f in files(src):
                check(digest(f) == digest(tmp / f.relative_to(src)), f)
            dest.unlink()
            try:
                tmp.rename(dest)
            except BaseException:
                dest.symlink_to(src)
                raise
        else:
            copy(src, tmp)
            os.replace(tmp, dest)
        for f in files(src):
            target = dest / f.relative_to(src) if src.is_dir() else dest
            check(digest(f) == digest(target), f)
            f.unlink()
    clear_empty(live)
    check(not live.exists(), live)
    print("All open paths archived", flush=True)
    return True


if __name__ == "__main__":
    if sys.argv[1] == "stage":
        new.mkdir(mode=0o700, exist_ok=True)
        ids = {}
        for proc in Path("/proc").glob("[0-9]*"):
            try:
                if os.fsencode(old / A / "train_year.py") in (
                    proc / "cmdline"
                ).read_bytes().split(b"\0"):
                    ids[proc.name] = (proc / "stat").read_text().split()[21]
            except (PermissionError, FileNotFoundError, ProcessLookupError):
                pass
        check(len(ids) >= 4, "annual processes")
        print("Monitoring", ids, flush=True)
        (new / "active_processes.json").write_text(json.dumps(ids))
        stage()
    elif sys.argv[1] == "finish":
        while not finish():
            time.sleep(60)

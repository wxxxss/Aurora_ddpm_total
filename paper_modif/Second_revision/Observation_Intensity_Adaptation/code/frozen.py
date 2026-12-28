"""Sample once per mask with the historical physical inverse and original RePaint path."""

from support import *
import time, torch
from train import device, build_model, load_file, seed_all, PROTOCOL


def fingerprint(net):
    h = hashlib.sha256()
    for k, p in net.named_parameters():
        h.update(p.detach().cpu().contiguous().numpy().tobytes())
    return h.hexdigest()


def chunks(n):
    return [slice(0, 12)] + [
        slice(i, min(i + cfg["ddpm"]["batch"], n)) for i in range(12, n, cfg["ddpm"]["batch"])
    ]


def neutral(y, v, z):
    return ((np.log1p(np.where(v, y, 0)) - z["min"]) / z["range"])[:, None]


@torch.no_grad()
def run(job):
    params = cfg["ddpm"]
    path = A / "2006_unconditional/best.pt"
    dev = device("npu:" + str(int(job == "odd")))
    assert digest(path) == params["sha2006"]
    st = load_file(path)
    z = st["norm"]["aurora"]
    assert (
        st["year"] == 2006
        and st["mode"] == "unconditional"
        and st["protocol"] == PROTOCOL == "ovation-mlt-film-v1"
        and st["epoch"] == 69
    )
    assert st["norm"] == read(A / "cache/2006.json")["norm"]
    model = build_model("unconditional", dev)
    model.load_state_dict(st["model_state_dict"])
    model.eval()
    for p in model.parameters():
        p.requires_grad_(False)
    before = fingerprint(model)
    assert not model.training and not any(p.requires_grad for p in model.parameters())
    dat = cache / "masked.npz"
    src = np.load(dat)
    y = src["y"]
    v = src["known"]
    sig = digest(dat)

    def tensor(a):
        return torch.tensor(a, dtype=torch.float32, device=dev)

    for j, q in enumerate(chunks(len(y))):
        if job == "smoke" and j > 0 or job != "smoke" and j % 2 != int(job == "odd"):
            continue
        file = cache / f"preds/b{j:04d}.npz"
        if file.exists():
            assert str(np.load(file)["sig"]) == sig
            continue
        x = neutral(y[q], v[q], z)
        assert np.array_equal(x, neutral(np.where(v[q], y[q], 12345), v[q], z))
        seed = params["seed0"] + j
        seed_all(seed, dev)
        args = tensor(x), tensor(v[q, None]), None
        torch.npu.synchronize()
        start = time.perf_counter()
        pred = (
            model.sample(*args, num_inference_steps=params["steps"], j=params["j"], r=params["r"])
            .cpu()
            .numpy()[:, 0]
        )
        elapsed = time.perf_counter() - start
        pred = np.expm1(pred * z["range"] + z["min"])
        assert np.isfinite(pred).all() and np.allclose(pred[v[q]], y[q][v[q]], atol=5e-5)
        pred[v[q]] = y[q][v[q]]
        assert pred.min() >= 0
        np.savez(
            file,
            f=pred,
            index=[q.start, q.stop],
            seed=seed,
            seconds=elapsed,
            sha=params["sha2006"],
            sig=sig,
        )
        print(time.ctime(), j, len(x), round(elapsed, 3), pred.min(), pred.max(), flush=True)
    assert before == fingerprint(model) and digest(path) == params["sha2006"]
    write(
        cache / f"freeze_{job}.json",
        dict(
            fingerprint=before,
            parameters=sum(p.numel() for p in model.parameters()),
            norm=st["norm"],
            epoch=70,
            protocol=PROTOCOL,
            sha=params["sha2006"],
            sig=sig,
        ),
    )


if __name__ == "__main__":
    run(sys.argv[1])

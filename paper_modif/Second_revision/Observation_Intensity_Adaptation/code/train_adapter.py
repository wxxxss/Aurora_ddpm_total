"""Fit validation-selected SSUSI adapters. Reads only train/validation and frozen identities."""

from adapter import *
import argparse, time
from frozen import chunks


def main():
    arg = argparse.ArgumentParser()
    arg.add_argument("--config", type=Path, default=root / "configs/protocol.json")
    assert read(arg.parse_args().config) == cfg
    torch.set_num_threads(1)
    started = time.perf_counter()
    src = cache / "masked.npz"
    dat = dict(np.load(src))
    sig = digest(src)
    y, v, w = (dat[k] for k in ["y", "known", "w"])
    f = []
    secs = []
    for j, q in enumerate(chunks(len(y))):
        z = np.load(cache / f"preds/b{j:04d}.npz")
        assert (
            str(z["sig"]) == sig
            and str(z["sha"]) == cfg["ddpm"]["sha2006"]
            and list(z["index"]) == [q.start, q.stop]
        )
        f.append(z["f"])
        secs.append(float(z["seconds"]))
    assert (
        len(
            set(
                read(cache / f"freeze_{job}.json")["fingerprint"]
                for job in ["smoke", "even", "odd"]
            )
        )
        == 1
    )
    f = np.concatenate(f)
    assert np.array_equal(y[v], f[v]) and np.min(f) >= 0
    t = dat["target"] & b[:, None]
    assert not (t & v).any() and np.isfinite(y[t]).all() and np.all(t.sum((1, 2)) >= 100)
    train = np.flatnonzero(dat["part"] == "train")
    val = np.flatnonzero(dat["part"] == "val")
    assert not set(dat["t"][train] // 86400) & set(dat["t"][val] // 86400)
    x = features(w, y, v, f)
    mu = np.nanmean(x[train], 0)
    sd = np.nanstd(x[train], 0)
    sd[sd < 1.0e-6] = 1.0
    assert np.isfinite(mu + sd).all()
    # Ragged hidden support padded to batchable rows. Padded pixels have zero loss weight.
    row, l, c = np.where(t)
    nc = t.sum((1, 2))
    p = np.arange(len(c)) - np.repeat(nc.cumsum() - nc, nc)

    def pack(a, dtype="f"):
        z = np.zeros((len(y), max(nc)), dtype=dtype)
        z[row, p] = a
        return torch.from_numpy(z)

    cols = pack(c, "int64")
    target = pack(y[t])
    base = pack(f[t])
    wt = pack(1.0)
    high = (target >= 5).float()
    interp = torch.from_numpy(P.T.copy())

    def objective(g, q, weight):
        g = g.clamp(-limit, limit)
        pred = (g @ interp).exp().gather(1, cols[q]) * base[q]
        err = (pred - target[q]).abs()

        def avg(z, m):
            n = m.sum(1)
            return ((z * m).sum(1) / n.clamp_min(1)).sum() / (n > 0).sum().clamp_min(1)

        h = avg(
            nn.functional.huber_loss(pred, target[q], delta=cfg["delta"], reduction="none"), wt[q]
        )
        a = avg(err, high[q])
        smooth = (g - g.roll(1, 1)).square().mean()
        return h + weight * a + cfg["smooth"] * smooth, h, a, avg(err.square(), wt[q]).sqrt()

    log = {}
    models = cache / "models"

    def fit(mode, seed, weight):
        start = time.perf_counter()
        torch.manual_seed(seed)
        rng = np.random.default_rng(seed)
        net = mlp()
        inp = standard(x, mu, sd, mode)
        opt = torch.optim.AdamW(net.parameters(), lr=cfg["lr"], weight_decay=cfg["decay"])
        best = np.inf
        curve = []
        for epoch in range(1, cfg["epochs"] + 1):
            net.train()
            ids = rng.permutation(train)
            for i in range(0, len(ids), cfg["batch"]):
                q = ids[i : i + cfg["batch"]]
                opt.zero_grad()
                loss = objective(net(inp[q]), q, weight)[0]
                loss.backward()
                torch.nn.utils.clip_grad_norm_(
                    net.parameters(), cfg["clip"], error_if_nonfinite=True
                )
                opt.step()
            net.eval()
            with torch.no_grad():
                stats = [float(z) for z in objective(net(inp[val]), val, weight)]
                tr = float(objective(net(inp[train]), train, weight)[1])
            curve.append([tr] + stats)
            if stats[1] < best:
                best = stats[1]
                ep = epoch
                state = {n: p.detach().clone() for n, p in net.state_dict().items()}
            if epoch - ep >= cfg["patience"]:
                break
        net.load_state_dict(state)
        key = f"{mode}{int(weight>0)}_{seed}"
        tests(w[val[:32]], y[val[:32]], v[val[:32]], f[val[:32]], net, mu, sd)
        path = models / (key + ".pt")
        torch.save(
            dict(
                mode=mode,
                seed=seed,
                epoch=ep,
                config=cfg,
                fields=fields(),
                weight=weight,
                state=state,
                mu=mu,
                sd=sd,
                split=sig,
            ),
            path,
        )
        log[key] = dict(
            best=ep,
            stop=epoch,
            validation=best,
            train=curve[ep - 1][0],
            high=curve[ep - 1][3],
            seconds=time.perf_counter() - start,
            sha=digest(path),
        )
        write(cache / (key + ".json"), curve)
        print(key, ep, epoch, round(best, 5), round(log[key]["high"], 4), flush=True)

    def allseeds(mode, weight):
        for seed in cfg["seeds"]:
            fit(mode, seed, weight)
        return np.mean([log[f"{mode}{int(weight>0)}_{s}"]["validation"] for s in cfg["seeds"]])

    plus = allseeds("D", cfg["high"])
    no = allseeds("D", 0.0)
    chosen = cfg["high"] if plus < no else 0.0
    print("chosen", chosen)
    for mode in "BCG":
        allseeds(mode, chosen)
    static = {}
    for n in (1, 8):
        raw = nn.Parameter(torch.zeros(n))
        opt = torch.optim.LBFGS([raw], line_search_fn="strong_wolfe", max_iter=80)

        def closure():
            opt.zero_grad()
            loss = objective(raw.expand(len(train), 8), train, chosen)[0]
            loss.backward()
            return loss

        opt.step(closure)
        static["A1" if n == 1 else "A2"] = raw.detach().clamp(-limit, limit).expand(8).tolist()
    for year in (1997, 2006):
        assert digest(A / f"{year}_unconditional/best.pt") == cfg["ddpm"][f"sha{year}"]
    write(
        cache / "fit.json",
        dict(
            log=log,
            chosen=chosen,
            static=static,
            seconds=time.perf_counter() - started,
            sample_time=secs,
            tests="passed",
        ),
    )


if __name__ == "__main__":
    main()

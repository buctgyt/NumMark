"""Read-only replay plus author MHW and direct DHW window cross-checks."""
import importlib.util
from datetime import date
import numpy as np
import run_pilot_v1 as r


def run():
    n, b = r.native, r.b
    n.setup()
    cfg = b.read(r.REG)
    host_name = f"{cfg['embedding_year']}.nc"
    completion = b.read(r.OUT/"completion.json")
    assert completion["config_sha256"] == b.sha(r.REG)
    for record in [r.OUT/"run.json"] + sorted(r.OUT.glob("run_attempt_*.json")):
        # Old code was repaired between attempts; all input data must be unchanged.
        for path, digest in b.read(record)["hashes"].items():
            if path.startswith("results/"):
                assert b.sha(n.ROOT/path) == digest, path
    src = b.REF/"sources/marineHeatWaves_numpy25_compat.py"
    spec = importlib.util.spec_from_file_location("author_rp2_events", src)
    author = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(author)
    full_dates = np.load(b.REF/"dates.npy")
    full_x = np.load(b.REF/"original_packed.npy").astype(float)*n.Q
    td = np.array([date.fromisoformat(str(d)).toordinal() for d in n.DATES])
    tc = np.array([date.fromisoformat(str(d)).toordinal() for d in full_dates])
    cl = dict(np.load(b.REF/"mhw_climatology.npz"))
    dc = dict(np.load(b.REF/"dhw_climatology.npz"))
    selected = n.YEARS == cfg["embedding_year"]
    tropical = np.isin(n.C["region_id"], [2, 3])
    om, oc, oe = r.science.mhw_events(n.DATES, n.X, cl["seasonal"], cl["threshold"])
    _, od, ol, ol7 = r.science.dhw_metrics(n.X, dc["mmm"])
    reference = om, oc, oe, od, ol, ol7
    checks = []
    for case in cfg["cases"]:
        for method in cfg["methods"]:
            folder = r.OUT/case["id"]/method
            row = b.read(folder/"summary.json")
            assert b.sha(folder/host_name) == row["host_sha256"]
            z = n.PACK.copy()
            z[selected] = n.read_packed(folder/host_name)
            delta = z.astype(int)-n.PACK.astype(int)
            modified = delta != 0
            assert np.all(abs(delta[modified]) < n.ERR[modified])
            assert np.all(n.ERR[modified] > 0)
            assert int(modified.sum()) == row["modified_values"]
            metrics, _ = r.scientific(z, reference, cl, dc, n.DATES, tropical, n.Q)
            assert all(metrics[k] == row[k] for k in metrics), (case, method)
            y = z.astype(float)*n.Q
            _, _, events = r.science.mhw_events(n.DATES, y, cl["seasonal"], cl["threshold"])
            for region in range(4):
                ids = np.flatnonzero(n.C["region_id"] == region)
                j = int(ids[len(ids)//2])
                ref, _ = author.detect(td, y[:, j].copy(), climatologyPeriod=[1982, 2011], alternateClimatology=[tc, full_x[:, j]])
                own = [(e["start_index"], e["end_index"]) for e in events if e["cell"] == j]
                assert own == list(zip(ref["index_start"], ref["index_end"]))
            _, values, levels, levels7 = r.science.dhw_metrics(y, dc["mmm"])
            start, end = np.flatnonzero(selected)[[0, -1]]
            days = np.unique(np.linspace(start, end+83, 48).astype(int))
            max_error = 0.
            for t in days:
                hot = np.maximum(y[t-83:t+1]-dc["mmm"], 0)
                direct = np.where(hot >= 1, hot, 0).sum(axis=0)/7
                max_error = max(max_error, float(abs(direct-values[t]).max()))
                assert max_error < 1e-9
                today = hot[-1]
                level = np.zeros(len(today), int)
                level[(today > 0) & (today < 1)] = 1
                level[today >= 1] = 2 + (direct[today >= 1, None] >= np.array([4, 8, 12, 16, 20])).sum(axis=1)
                np.testing.assert_array_equal(level, levels[t])
                np.testing.assert_array_equal(levels[t-6:t+1].max(axis=0), levels7[t])
            checks.append(dict(case=case["id"], method=method, author_MHW_series=4,
                               direct_DHW_windows_all_cells=len(days), direct_DHW_max_error=max_error))
            print("verified", case["id"], method, flush=True)
    b.dump(r.OUT/"verification.json", dict(status="PASS", saved_hosts=len(checks),
        scientific_counts_replayed=True, Original_and_RP1_inputs_unchanged=True,
        checks=checks, verifier_sha256=b.sha(__file__), author_code_sha256=b.sha(src),
        scope="All 9 pilot hosts; author check on four fixed series per host; 48 direct DHW windows per host, not exhaustive independent reimplementation"))


if __name__ == "__main__":
    parser = r.argparse.ArgumentParser()
    parser.add_argument("--config", type=r.Path, default=r.REG)
    parser.add_argument("--output", type=r.Path, default=r.OUT)
    args = parser.parse_args()
    r.REG, r.OUT = args.config.resolve(), args.output.resolve()
    run()

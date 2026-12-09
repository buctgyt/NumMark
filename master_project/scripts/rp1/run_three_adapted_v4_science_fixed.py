"""Weekly science entry using the existing NumPy-aware result serializer.

Preserve the frozen watermark implementation and generation entry points.
Only JSON output conversion changes; scientific calculations remain unchanged.
"""
import run_three_adapted_v4_fixed as fixed

r = fixed.r


def run():
    r.configure('weekly')
    record = r.OUT / 'science_runtime_fix.json'
    evidence = dict(
        patch='Use existing weekly NumPy-aware JSON serializer for scientific outputs',
        patch_sha256=r.d.sha(__file__),
        base_runner_sha256=r.d.sha(r.__file__),
        changed_science=False,
        changed_watermark=False,
    )
    if record.exists():
        assert r.d.read(record) == evidence
    else:
        r.d.dump(record, evidence)
    r.d.dump = r.w.b.dump
    r.science()


if __name__ == '__main__':
    run()

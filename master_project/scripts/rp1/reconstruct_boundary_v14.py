"""Reproduce v14 fixed-model reconstruction without modifying the v13 runner."""
import argparse
import boundary_validation_v14 as b
import reconstruct_grouped_budget_v13 as r

if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('--device',default='cuda:2');ap.add_argument('--verify',action='store_true');args=ap.parse_args()
    r.OUT=b.OUT
    if args.verify:
        import verify_grouped_budget_v13 as v
        # v.g.OUT is only the verification-record destination in this routine.
        old=v.g.OUT
        try:
            v.g.OUT=b.OUT;v.replay_reconstruction('weekly_2019',args.device)
        finally:v.g.OUT=old
    else:r.run('weekly_2019',args.device)
    b.g.dump(b.OUT/'reconstruction/weekly_2019/wrapper_provenance.json',dict(wrapper_sha256=b.g.sha(__file__),
        equivalent_initial_call='r.OUT = boundary_validation_v14.OUT; r.run("weekly_2019", "cuda:2")',
        wrapper_added_after_initial_run=True,verified_replay=args.verify,old_runner_unchanged=True))

"""Apply the existing independent v2 verifier to additive v3 catalogs."""
import argparse
import verify_event_state_coverage_v2 as v
p=argparse.ArgumentParser();p.add_argument('which',choices=['b2','repair']);a=p.parse_args()
folder='rp1_weekly_b2_completion_v3' if a.which=='b2' else 'rp1_weekly_detection_repair_v3'
reg='rp1_weekly_b2_events_v3.json' if a.which=='b2' else 'rp1_weekly_detection_repair_events_v3.json'
v.OUT=v.ROOT/'results'/folder/'events';v.c.OUT=v.OUT;v.c.REG=v.ROOT/'configs/rp1'/reg
v.run()

#!/usr/bin/env python3
"""Count dropped sonar frames and apply the pass criterion (Table II of the paper).

Usage: check.py <bag> <run_dir> <start_s>
"""
import json
import os
import sys

import rosbag

PAPER = {"seq1": (5.91, 0.17), "seq2": (9.08, 0.19)}  # translation %, rotation deg/m
TOLERANCE = 1.25


def main():
    bag_file, run_dir, start = sys.argv[1], sys.argv[2], float(sys.argv[3])
    with rosbag.Bag(bag_file) as bag:
        t0 = bag.get_start_time() + start
        played = sum(1 for _, _, t in bag.read_messages(
            topics=["/son/compressed"], raw=True) if t.to_sec() >= t0)
    with open(os.path.join(run_dir, "ros.log"), errors="replace") as f:
        text = f.read()
    processed = text.count("KeyPoints: ")
    print("[demo] sonar frames: %d in the played part, %d processed (%d missing); "
          "tracker resets: %d" % (played, processed, played - processed,
                                  text.count("Reset Done")))
    with open(os.path.join(run_dir, "metrics.json")) as f:
        metrics = json.load(f)
    passed = True
    for seq, (trans, rot) in PAPER.items():
        diso, odom = metrics["DISO " + seq], metrics["odometry " + seq]
        good = (diso["trans_rmse_pct"] <= TOLERANCE * trans
                and diso["rot_rmse_deg_m"] <= TOLERANCE * rot
                and diso["trans_rmse_pct"] < odom["trans_rmse_pct"])
        passed = passed and good
        print("[demo] %s: translation %.2f %% (paper %.2f), rotation %.3f deg/m "
              "(paper %.2f), odometry %.2f %%: %s"
              % (seq, diso["trans_rmse_pct"], trans, diso["rot_rmse_deg_m"],
                 rot, odom["trans_rmse_pct"], "ok" if good else "NOT met"))
    print("[demo] RESULT: %s (criterion: within %.2f x Table II and better than "
          "the odometry, both sequences)" % ("PASS" if passed else "FAIL", TOLERANCE))


if __name__ == "__main__":
    main()

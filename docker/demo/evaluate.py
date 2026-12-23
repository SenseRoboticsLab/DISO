#!/usr/bin/env python3
"""Evaluate DISO on Aracati2017 with the toolbox cited by the paper.

Uses uzh-rpg/rpg_trajectory_evaluation (paper refs. [15] and [19]) with a Sim(3)
alignment over each sequence. Errors of all sub-trajectory lengths are pooled.
The paper does not give the lengths: 10, 20, 30, 40 and 50 m are used because
they reproduce its odometry column (17.40 and 17.25 % against 17.97 and
16.63 %); the toolbox defaults (10 to 50 % of the sequence length) are also
reported.

Usage: evaluate.py <bag> <run_dir> <start_s> <end_s> [<start_s> <end_s> ...]
<run_dir> holds stamped_traj_estimate.txt (DISO) and, optionally,
stamped_groundtruth_gt.txt (the command-velocity
odometry, which DISO saves under that name).
Times are seconds from the first message of the bag.
"""
import contextlib
import io
import json
import os
import sys
import tempfile

import numpy as np
import rosbag

sys.path.insert(0, os.environ.get(
    "RPG_EVAL", "/opt/rpg_trajectory_evaluation/src/rpg_trajectory_evaluation"))
from trajectory import Trajectory  # noqa: E402


LENGTHS = [10.0, 20.0, 30.0, 40.0, 50.0]  # m


def ground_truth(bag_file):
    """DGPS + compass poses with the same axis swap as System::frameLoad."""
    rows = []
    with rosbag.Bag(bag_file) as bag:
        t0 = bag.get_start_time()
        for _, msg, _ in bag.read_messages(topics=["/pose_gt"]):
            p, q = msg.pose.position, msg.pose.orientation
            rows.append([msg.header.stamp.to_sec(), p.y, p.x, p.z,
                         q.x, q.y, q.z, q.w])
    return t0, np.array(rows)


def errors(est, truth, start, end, lengths):
    """Relative errors (pooled over lengths) and ATE of one sequence."""
    with tempfile.TemporaryDirectory() as tmp:
        for name, data in (("stamped_groundtruth.txt", truth),
                           ("stamped_traj_estimate.txt", est)):
            keep = (data[:, 0] >= start) & (data[:, 0] <= end)
            np.savetxt(os.path.join(tmp, name), data[keep], fmt="%.9f")
        with contextlib.redirect_stdout(io.StringIO()):
            traj = Trajectory(tmp, align_type="sim3",
                              preset_boxplot_distances=lengths)
            traj.compute_absolute_error()
            traj.compute_relative_errors()
    trans = [traj.rel_errors[d]["rel_trans_perc"]
             for d in traj.preset_boxplot_distances]
    rot = [traj.rel_errors[d]["rel_rot_deg_per_m"]
           for d in traj.preset_boxplot_distances]
    all_t, all_r = np.concatenate(trans), np.concatenate(rot)
    return {
        "poses": int(len(traj.p_es)),
        "length_m": float(traj.traj_length),
        "scale": float(traj.scale),
        "trans_rmse_pct": float(np.sqrt(np.mean(all_t ** 2))),
        "trans_mean_pct": float(np.mean(all_t)),
        "rot_rmse_deg_m": float(np.sqrt(np.mean(all_r ** 2))),
        "rot_mean_deg_m": float(np.mean(all_r)),
        "ate_rmse_m": float(traj.abs_errors["abs_e_trans_stats"]["rmse"]),
        "trans_rmse_by_length": [float(np.sqrt(np.mean(e ** 2)))
                                 for e in trans],
    }


def main():
    bag_file, run_dir = sys.argv[1:3]
    bounds = [float(v) for v in sys.argv[3:]]
    t0, truth = ground_truth(bag_file)
    result = {}
    for label, name in (("DISO", "stamped_traj_estimate.txt"),
                        ("odometry", "stamped_groundtruth_gt.txt")):
        path = os.path.join(run_dir, name)
        if not os.path.exists(path):
            continue
        est = np.loadtxt(path)
        for i in range(0, len(bounds), 2):
            res = errors(est, truth, t0 + bounds[i], t0 + bounds[i + 1],
                         LENGTHS)
            default = errors(est, truth, t0 + bounds[i], t0 + bounds[i + 1],
                             [])
            res["default_lengths"] = default
            result["%s seq%d" % (label, i // 2 + 1)] = res
            print("[eval] %-8s seq%d (%.0f-%.0f s, %.0f m, %d poses): "
                  "trans RMSE %.2f %% (mean %.2f), rot RMSE %.3f deg/m "
                  "(mean %.3f), ATE %.2f m, scale %.3f; default lengths: "
                  "%.2f %%, %.3f deg/m"
                  % (label, i // 2 + 1, bounds[i], bounds[i + 1],
                     res["length_m"], res["poses"], res["trans_rmse_pct"],
                     res["trans_mean_pct"], res["rot_rmse_deg_m"],
                     res["rot_mean_deg_m"], res["ate_rmse_m"], res["scale"],
                     default["trans_rmse_pct"], default["rot_rmse_deg_m"]))
    with open(os.path.join(run_dir, "metrics.json"), "w") as f:
        json.dump(result, f, indent=1)


if __name__ == "__main__":
    main()

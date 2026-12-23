---
venue: ICRA
year: 2024
repo: SenseRoboticsLab__DISO
url: https://github.com/SenseRoboticsLab/DISO
commit: 64d75b8
paper: "DISO: Direct Imaging Sonar Odometry"
languages: C++, Python (demo scripts)
ros: ROS 1 Noetic
upstream_docker: "docker/diso.DockerFile works (built with 2 jobs instead of 8, otherwise unchanged; 9.98 GB, 88 min)"
replication_files: docker/Dockerfile.demo, docker/demo/ (fetch_data.py, diso_headless.launch, run_demo.bash, evaluate.py, check.py)
base_image: ros:noetic-perception-focal
gpu_required: "no"
data: "downloaded: first 4.37 GB of the public Aracati2017 bag (9.0 GB on Google Drive), sequences 1 and 2 of 3"
demo: plays the real Aracati2017 sonar bag through DISO without RViz and computes the errors of Table II with the toolbox cited by the paper
run_command: "docker build -t osrr/senseroboticslab__diso:demo -f docker/Dockerfile.demo . && docker run --rm -v <data>:/data:ro -v <out>:/out osrr/senseroboticslab__diso:demo"
result: partial
result_detail: "Aracati2017 at 0.8x, 3 runs, 9457/9457 frames each: Seq1 translation 11.08/9.80/11.51 % (paper 5.91, criterion not met), Seq2 11.05/11.18/11.58 % (paper 9.08, median within 1.25x); rotation 0.13-0.17 deg/m (paper 0.17-0.19); always better than the odometry (17.38/17.23 %, paper 17.97/16.63); same on the upstream image; Seq3, Overall, BlueROV SLAM and simulation not run"
fixes: "packages.ros.org instead of snapshots.ros.org; OpenCV version request relaxed in the image; hard-coded output folder created; headless launch; partial download of the bag with a rebuilt index; evaluation script written (none in the repo)"
image_size: 4.95 GB
build_minutes: 12
work_minutes: 185
date: "2026-12-23"
---

## Summary

DISO builds and runs on the public Aracati2017 recording, both in the authors' Docker image and in a lighter one. It
processes every sonar frame at the authors' playback rate, and it reduces the translation error of the command-velocity
odometry by about a third in both sequences tested. Rotation errors are at or below those of the paper. The translation error of
sequence 1 is about 1.9 times that of Table II (median 11.08 % against 5.91 %), so the criterion set beforehand was not
met. Sequence 2 is within 25 % of the paper (median 11.18 % against 9.08 %). The result is **partial**.

## Repository

ROS 1 C++ node (`aracati2017_node`): direct alignment of sonar images, frame-to-window tracking, window optimisation
with g2o. The companion repository `SenseRoboticsLab/Aracati2017_DISO` (commit ccdf621) has the odometry node, the
launch file that plays the bag, and an aerial-image viewer. It has no ground-truth files or result files: the ground truth is the
topic `/pose_gt` of the bag. Neither repository has an evaluation script. One branch (`main`); one issue, closed
(frame rate: "around 10 FPS on modern CPU").

## Steps

1. **Paper.** Open copy at UCL Discovery (https://discovery.ucl.ac.uk/10196003/1/Liu_Direct_Sonar_Odometry.pdf). Table II was
   read from the text and from the page image. The metric is the RMSE of relative translation (%) and rotation (deg/m) of
   the UZH toolbox `rpg_trajectory_evaluation`, after a Sim(3) alignment. The paper gives no absolute errors. It splits the 44
   minutes into three parts of about equal duration.
2. **Data.** The bag is 9.0 GB, over the 5 GB limit set for this replication. It is uncompressed, and all chunks of
   `/son/compressed`, `/pose_gt` and `/cmd_vel` (6.43 GB) come first, in time order; the GoPro images follow. The first
   4.37 GB (1790 s) hold sequences 1 and 2. `fetch_data.py` downloads that range, and the index at the end of the file, and writes a
   valid bag. The chunks are not changed. Google Drive did not refuse the download.
3. **Upstream image.** Built from `docker/diso.DockerFile` with `-j2` in place of `-j8` (and `ninja -j2`) because the host
   is shared: it worked, in 88 minutes (OpenCV 3.4.16, PCL and g2o from source).
4. **Light image.** `docker/Dockerfile.demo` uses the Ubuntu packages of OpenCV 4.2, PCL and Eigen. Errors on the way:
   - `NO_PUBKEY F42ED6FBAB17C654`: `ros.key` is now a binary key, so it must be saved as `.gpg`, not `.asc`.
   - `Could not find a configuration file for package "OpenCV" that is compatible with requested version "3.2"`: the
     version is removed from the copy of `CMakeLists.txt` inside the image. No source change was needed.
5. **Pass criterion, written before any run of DISO:** for both sequences, translation and rotation RMSE at most 1.25 times
   Table II, and translation error lower than the odometry's; applied to the median of three runs.
6. **Calibration of the evaluator, also before any run of DISO.** The paper does not give the sub-trajectory lengths or the
   limits of the sequences. They were chosen with the odometry column only:

   | Sub-trajectory lengths | Odometry Seq1 | Odometry Seq2 |
   | --- | --- | --- |
   | Paper, Table II | 17.97 % | 16.63 % |
   | Toolbox default, 10 to 50 % of the length | 15.35 % | 13.02 % |
   | 7, 14, 21, 28, 35 m | 20.73 % | 19.03 % |
   | 8, 16, 24, 32, 40 m | 19.40 % | 18.38 % |
   | **10, 20, 30, 40, 50 m (used)** | **17.40 %** | **17.25 %** |

   The first version of the criterion named the default lengths; it was changed to 10-50 m at this point, before DISO had run.
   This made it stricter. Sequences: 60-877 s and 877-1755 s (thirds of the 2632 s; the ground truth of
   Fig. 8a ends near 880 s; the authors' launch file starts at 60 s).
7. **Runs.** Three runs with the light image, then one with the upstream image, all at the authors' rate of 0.8 and with `--cpus=3`.

## Result

RMSE; lengths of 10 to 50 m; Sim(3) alignment per sequence.

| | Seq1 trans. (%) | Seq2 trans. (%) | Seq1 rot. (deg/m) | Seq2 rot. (deg/m) |
| --- | --- | --- | --- | --- |
| **Paper, DISO (Table II)** | **5.91** | **9.08** | **0.17** | **0.19** |
| Run 1 | 11.08 | 11.05 | 0.131 | 0.130 |
| Run 2 | 9.80 | 11.18 | 0.172 | 0.126 |
| Run 3 | 11.51 | 11.58 | 0.137 | 0.160 |
| **Median of runs 1-3** | **11.08** | **11.18** | **0.137** | **0.130** |
| Limit (1.25 x paper) | 7.39 | 11.35 | 0.2125 | 0.2375 |
| Run 4, upstream image | 11.12 | 11.57 | 0.140 | 0.165 |
| Odometry, ours | 17.38 | 17.23 | 0 | 0 |
| Odometry, paper | 17.97 | 16.63 | NaN | NaN |
| BlueROV SLAM, paper (not run) | 11.64 | 10.77 | 0.19 | 0.46 |

With the toolbox's default lengths, runs 1-3 give 9.68 / 8.46 / 9.92 % (Seq1) and 8.94 / 9.34 / 10.09 % (Seq2): Seq1 would fail
too, and Seq2 would be close to the paper.

Absolute trajectory error (not in the paper), runs 1-3: 1.13 / 1.17 / 1.09 m (Seq1), 2.75 / 3.83 / 3.20 m (Seq2);
odometry 2.72 and 5.40 m. The Sim(3) scale of DISO is between 0.955 and 0.984.

All four runs processed 9457 of 9457 sonar frames, with no tracker reset. The node used about 0.6 CPU when sampled, and the median
time from keypoints to pose was 70 ms in run 1.

In Seq1 most of the error is in the shortest sub-trajectories: in run 1, 18.6 % at 10 m, 10.2 % at 20 m, and 6.6, 5.5 and
5.4 % at 30, 40 and 50 m. Several one-minute windows of run 1 had fewer than 100 tracked points in more than 80 % of their frames (480, 600 and 780 s in
Seq1); there DISO uses the odometry prediction (`src/Track.cpp`, `LossThreshold`).

Output of run 1:

```
[demo] sonar frames: 9457 in the played part, 9457 processed (0 missing); tracker resets: 0
[demo] seq1: translation 11.08 % (paper 5.91), rotation 0.131 deg/m (paper 0.17), odometry 17.38 %: NOT met
[demo] seq2: translation 11.05 % (paper 9.08), rotation 0.130 deg/m (paper 0.19), odometry 17.23 %: ok
[demo] RESULT: FAIL (criterion: within 1.25 x Table II and better than the odometry, both sequences)
```

The demo applies the criterion to its single run, so its Seq2 line can change between runs (runs 1 and 2 ok; runs 3 and 4 not met).

## How to reproduce

```
git clone -b osrr-replication https://github.com/OpenSourceRoboticsRepos/SenseRoboticsLab__DISO.git
cd SenseRoboticsLab__DISO
docker build -t osrr/senseroboticslab__diso:demo -f docker/Dockerfile.demo .
mkdir -p <data> <out> && chmod 777 <data> <out>
docker run --rm -v <data>:/data osrr/senseroboticslab__diso:demo python3 /opt/demo/fetch_data.py /data
docker run --rm -v <data>:/data:ro -v <out>:/out osrr/senseroboticslab__diso:demo
```

The download is 4.4 GB; a run takes about 42 minutes (36 of playback, the rest evaluation). `fetch_data.py /data 2640` takes the
three sequences (6.43 GB). For that size only the selection of the chunks, the rebuilt index and the end of the range were checked;
the full download and a run on it were not tried, and the demo evaluates sequences 1 and 2 only.

## Limitations / notes

- **Not covered:** Seq3 and the "Overall" row (they need 6.43 GB, over the data limit), BlueROV SLAM (a different repository),
  and Table I (no download link for the simulation data was found in the repository or the paper).
- **Why is Seq1 worse than in the paper?** Not confirmed. It is not caused by dropped frames, nor by the light image: the upstream image
  gives the same. Small changes of the sequence limits (start at 0, 100 or 120 s; end at 850 or 900 s) leave it between 10.9 and 11.3 %.
  Were other parameters, or other sub-trajectory lengths, used for the paper?
- The lengths of 10-50 m are inferred, not stated by the authors.
- The results vary between runs (Seq1 9.80 to 11.51 %), probably because the mapping thread runs asynchronously (not checked).
- `Range: 48.2896` in the configuration was obtained by the authors from a Sim(3) alignment with the ground truth (their comment in the file).
- DISO writes its trajectories only if the folder `/home/da/project/ros/direct_sonar_ws/src/direct_sonar_odometry/evaluation` exists.
  The upstream image does not create it, so nothing is saved and no error is shown (`System.cpp:204`, `Track.cpp:654`; checked in the light image
  with the folder removed: 236 images processed, no file, no message). The file
  `stamped_groundtruth_gt.txt` holds the odometry, not the ground truth, with the default configuration.
- `aerial_image` of the companion repository does not compile inside the DISO upstream image (two copies of PCL); it is only a viewer
  and the authors build it in its own image, which was not tried.
- Other jobs shared the host, and the upstream image was being built during run 1 and part of run 2: times are only indicative.
- Containers ran with `--cpus=3`; builds used 2 jobs each. For some minutes the upstream build and the light build ran at the same time.

## Reviewer note (2026-12-23)

- Result `partial` confirmed: two of three sequences, no comparison method run, and sequence 1 misses the limit set beforehand.
- The errors of the four runs were recomputed from the raw trajectories and the bag with a separate script (own Sim(3) alignment and own choice of sub-trajectories): sequence 1 gives 11.10 / 10.09 / 11.59 / 11.34 %, sequence 2 gives 11.26 / 11.32 / 11.72 / 11.86 %, within 0.35 points of the table; the absolute errors of runs 1-3 are equal.
- The heading does not explain the gap in sequence 1: with displacements compared in the world frame, without the orientation of the vehicle, the error is 10.4 to 11.4 %, almost the same.
- DISO saves about 350 to 460 poses per sequence (key frames), not one per sonar image; the paper does not say which poses it evaluated. In one extra run of sequence 1, with the pose of every image recorded from `/direct_sonar/pose_draw`, all 4469 poses give 9.80 % and the 340 key frames of the same run 10.53 % (10 to 50 m), so this choice does not explain the gap.
- The criterion was completed at 02:14, before the first run (about 02:20). The change of the lengths to 10-50 m rests on the odometry column only and makes the limit harder to meet.
- The silent loss of the result files was confirmed in the source: `System::Save()` opens a fixed path and does not check that it could be opened.

#!/usr/bin/env python3
"""Fetch the first part of the public Aracati2017 bag and make it a valid rosbag.

The bag (9.0 GB, uncompressed) stores all chunks of /pose_gt, /cmd_vel and
/son/compressed first, in time order, and the GoPro images and GPS/USBL topics
after them. DISO needs only the first three topics, so a contiguous byte range
from the start of the file is enough. The chunk bytes are kept as they are;
only the index at the end and three counters in the file header are rewritten.

Usage: fetch_data.py <output_dir> [seconds]      (default 1790 s = 4.37 GB;
       2640 s takes the whole sequence = 6.43 GB)
"""
import os
import struct
import subprocess  # nosec B404
import sys

FILE_ID = "1dbpfd3jElTdHmnceKE5RL8hzU-BDYaW-"
URL = ("https://drive.usercontent.google.com/download?id=" + FILE_ID
       + "&export=download&confirm=t")
TOTAL = 9681499061
INDEX_POS = 9680129597
SONAR_CONN = 1


def fetch(path, first, last):
    """Download bytes first..last-1 to path, resuming after interruptions."""
    size = last - first
    for _ in range(100):
        have = os.path.getsize(path) if os.path.exists(path) else 0
        if have >= size:
            return
        with open(path, "ab") as out:
            subprocess.run(  # nosec B603 B607
                ["curl", "-sL", "--fail", "--speed-limit", "20000",
                 "--speed-time", "60", "-r",
                 "%d-%d" % (first + have, last - 1), URL],
                stdout=out, check=False)
        print("have %d of %d bytes" % (os.path.getsize(path), size), flush=True)
    sys.exit("download did not complete (Google Drive quota?)")


def header(buf, pos):
    """Parse one bag record header; return (fields, position after it)."""
    length = struct.unpack_from("<I", buf, pos)[0]
    pos += 4
    end = pos + length
    fields = {}
    while pos < end:
        n = struct.unpack_from("<I", buf, pos)[0]
        pos += 4
        key, value = buf[pos:pos + n].split(b"=", 1)
        fields[key.decode()] = value
        pos += n
    return fields, pos


def stamp(raw):
    sec, nsec = struct.unpack("<II", raw)
    return sec + nsec * 1e-9


def main():
    out_dir = sys.argv[1]
    seconds = float(sys.argv[2]) if len(sys.argv) > 2 else 1790.0
    os.makedirs(out_dir, exist_ok=True)
    tail_file = os.path.join(out_dir, "index.bin")
    bag_file = os.path.join(out_dir, "aracati2017_diso.bag")
    part_file = bag_file + ".part"
    if os.path.exists(bag_file):
        print("already there:", bag_file)
        return
    fetch(tail_file, INDEX_POS, TOTAL)
    with open(tail_file, "rb") as f:
        tail = f.read()

    connections, chunks, pos = [], [], 0
    while pos < len(tail):
        start = pos
        fields, pos = header(tail, pos)
        length = struct.unpack_from("<I", tail, pos)[0]
        data = tail[pos + 4:pos + 4 + length]
        pos += 4 + length
        if fields["op"] == b"\x07":
            connections.append(tail[start:pos])
        elif fields["op"] == b"\x06":
            conns = [struct.unpack_from("<I", data, i)[0]
                     for i in range(0, len(data), 8)]
            chunks.append((struct.unpack("<Q", fields["chunk_pos"])[0],
                           stamp(fields["start_time"]), conns, tail[start:pos]))
    chunks.sort(key=lambda c: c[0])
    t0 = min(c[1] for c in chunks)
    n = 0
    while SONAR_CONN in chunks[n][2] and chunks[n][1] - t0 <= seconds:
        n += 1
    end = chunks[n][0]
    print("%d chunks, %.2f GB" % (n, end / 1e9), flush=True)
    fetch(part_file, 0, end)

    with open(part_file, "r+b") as f:
        head = f.read(4117)
        for key, value in ((b"chunk_count=", struct.pack("<I", n)),
                           (b"index_pos=", struct.pack("<Q", end))):
            f.seek(head.index(key) + len(key))
            f.write(value)
        f.truncate(end)
        f.seek(end)
        for record in connections:
            f.write(record)
        for chunk in chunks[:n]:
            f.write(chunk[3])
    os.rename(part_file, bag_file)
    print("wrote", bag_file)


if __name__ == "__main__":
    main()

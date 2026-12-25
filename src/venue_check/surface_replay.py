import argparse
import io
import json
from pathlib import Path
from zipfile import ZipFile

import requests


ARCHIVE = "google_105Q_surface_code_d3_d5_d7"
ADDRESS = f"https://zenodo.org/records/13273331/files/{ARCHIVE}.zip?download=1"
OUTPUT = Path(__file__).resolve().parents[2] / "results" / "venue_check"
FILES = {
    "truth": "obs_flips_actual.b8",
    "base": "decoding_results/correlated_matching_decoder_with_rl_optimized_prior/obs_flips_predicted.b8",
    "second": "decoding_results/correlated_matching_decoder_with_si1000_prior/obs_flips_predicted.b8",
    "review": "decoding_results/harmony_decoder_with_rl_optimized_prior/obs_flips_predicted.b8",
}
GROUPS = [f"{patch}/{basis}/r30" for patch in ("d5_at_q4_7", "d7_at_q6_7") for basis in ("X", "Z")]


class ArchiveReader(io.RawIOBase):
    def __init__(self, session):
        self.session = session
        self.size = 5716907033
        self.position = 0
        self.offset = self.size - 1860000
        self.block = self.fetch(self.offset, self.size)

    def fetch(self, start, stop):
        if not 0 <= start < stop <= self.size or stop - start > 3000000:
            raise ValueError((start, stop))
        interval = f"{start}-{stop - 1}"
        with self.session.get(ADDRESS, headers={"Range": f"bytes={interval}"}, stream=True, timeout=25) as response:
            if response.status_code != 206 or response.headers.get("Content-Range") != f"bytes {interval}/{self.size}":
                raise IOError(f"Expected byte range {interval}, got HTTP {response.status_code}")
            return response.content

    def tell(self):
        return self.position

    def seek(self, offset, whence=0):
        self.position = (0, self.position, self.size)[whence] + offset
        return self.position

    def read(self, size=-1):
        stop = self.size if size < 0 else min(self.size, self.position + size)
        if stop <= self.position:
            return b""
        if self.position < self.offset or stop > self.offset + len(self.block):
            self.offset = self.position
            self.block = self.fetch(self.offset, min(self.size, max(stop, self.offset + 65536)))
        chunk = self.block[self.position - self.offset:stop - self.offset]
        self.position = stop
        return chunk


def replay(archive, group):
    columns = {name: archive.read(f"{ARCHIVE}/{group}/{path}") for name, path in FILES.items()}
    count = len(columns["truth"])
    if not count or any(len(column) != count or max(column) > 1 for column in columns.values()):
        raise ValueError(f"Expected one logical bit per shot in {group}")
    metrics = dict.fromkeys(["reviews", "base_errors", "second_errors", "full_review_errors", "rescued", "spoiled"], 0)
    for truth, base, second, review in zip(columns["truth"], columns["base"], columns["second"], columns["review"]):
        metrics["base_errors"] += base != truth
        metrics["second_errors"] += second != truth
        metrics["full_review_errors"] += review != truth
        if base != second:
            metrics["reviews"] += 1
            metrics["rescued"] += base != truth == review
            metrics["spoiled"] += base == truth != review
    possible = metrics["base_errors"] - metrics["full_review_errors"]
    return {
        "group": group, "shots": count, **metrics,
        "selective_errors": metrics["base_errors"] - metrics["rescued"] + metrics["spoiled"],
        "expected_random_errors": metrics["base_errors"] - possible * metrics["reviews"] / count,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=["smoke", "check"], default="smoke")
    options = parser.parse_args()
    selected = GROUPS[:1] if options.mode == "smoke" else GROUPS
    with requests.Session() as session, ZipFile(ArchiveReader(session)) as archive:
        rows = [replay(archive, group) for group in selected]
    totals = {name: sum(row[name] for row in rows) for name in rows[0] if name != "group"}
    report = {
        "source": ADDRESS, "doi": "10.5281/zenodo.13273331", "files": FILES,
        "selection": "Use Harmony only when the two matching predictions disagree.",
        "comparison": "Uniform random selection within each group with the same number of Harmony calls. Both matching predictions are available for every shot. No latency or compute savings assumed.",
        "groups": rows, "total": totals,
    }
    OUTPUT.mkdir(parents=True, exist_ok=True)
    (OUTPUT / f"surface_{options.mode}.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(totals))


if __name__ == "__main__":
    main()

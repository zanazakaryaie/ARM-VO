"""Regenerate pose_graph_reference.json with Python 3.11, numpy<2 and gtsam==4.3.0.

Both solvers consume the same float32 rotation matrices and translations.
The fixture uses native GTSAM Pose3 between factors and a fixed first pose.
Only regeneration needs the Python bindings.
"""
import json
from pathlib import Path

import gtsam as g
import numpy as np


def transform(rotation, translation):
    return g.Pose3(g.Rot3.Expmap(np.array(rotation)), np.array(translation, dtype=float))


def encode(pose):
    return pose.matrix()[:3].astype(np.float32).flatten().tolist()


def decode(row):
    return g.Pose3(np.vstack([np.reshape(row, (3, 4)), [0, 0, 0, 1]]))


def main():
    rng = np.random.default_rng(518)
    truth = [transform([0.2, -0.15, 0.4], [2, -3, 1])]
    for i in range(9):
        motion = transform([0.08 * np.cos(i), 0.12 * np.sin(i), 0.65],
                           [1, 0.15 * np.sin(i), 0.2 * np.cos(i)])
        truth.append(truth[-1].compose(motion))

    initial = [encode(truth[0])]
    edges = []
    graph = g.NonlinearFactorGraph()
    graph.add(g.NonlinearEqualityPose3(0, decode(initial[0])))
    pairs = [(i, i + 1) for i in range(9)] + [(9, 0), (8, 2), (1, 7)]
    for a, b in pairs:
        odometry = b == a + 1
        ts, rs = (0.12, 0.04) if odometry else (0.035, 0.012)
        noise = transform(rng.normal(0, rs, 3), rng.normal(0, ts, 3))
        measurement = encode(truth[a].between(truth[b]).compose(noise))
        edges.append(dict(a=a, b=b, measurement=measurement, ts=ts, rs=rs))
        model = g.noiseModel.Diagonal.Sigmas(np.array([rs] * 3 + [ts] * 3))
        graph.add(g.BetweenFactorPose3(a, b, decode(measurement), model))
        if odometry:
            initial.append(encode(decode(initial[a]).compose(decode(measurement))))

    values = g.Values()
    for i, row in enumerate(initial):
        values.insert(i, decode(row))
    result = g.LevenbergMarquardtOptimizer(graph, values).optimize()
    expected = [encode(result.atPose3(i)) for i in range(len(initial))]
    fixture = dict(initial=initial, edges=edges, expected=expected)
    Path(__file__).with_name("pose_graph_reference.json").write_text(json.dumps(fixture) + "\n")


if __name__ == "__main__":
    main()

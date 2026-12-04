
"""
Robustness tests for the regular_pattern_clustering algorithm.

This script evaluates whether regular_pattern_clustering can identify
groups in different types of two-dimensional regular patterns, rather
than only in the two datasets supplied with the assignment.

It tests:
- The two supplied difficult datasets.
- Different numbers and arrangements of generated groups.
- Different levels of dispersion within groups.
- Different distances between group centres.
- Different values of the neighbour-scale parameter.
- Changes in coordinate scale.

The results help identify the conditions under which the algorithm
works well and the situations where it may split or merge groups.
"""

from __future__ import annotations

import os

import numpy as np

from cluster_maker.algorithms import regular_pattern_clustering


def make_pattern(
    rows: int,
    columns: int,
    points_per_cluster: int,
    dispersion: float,
    random_state: int,
    staggered: bool = False,
    spacing: float = 5.0,
) -> np.ndarray:
    """Generate compact groups arranged in a regular or staggered grid."""
    rng = np.random.RandomState(random_state)
    observations = []

    for row in range(rows):
        for column in range(columns):
            x_offset = 0.5 * (row % 2) if staggered else 0.0

            centre = np.array(
                [column + x_offset, row],
                dtype=float,
            ) * spacing

            points = rng.normal(
                loc=centre,
                scale=dispersion,
                size=(points_per_cluster, 2),
            )

            observations.append(points)

    return np.vstack(observations)


def load_dataset(path: str) -> np.ndarray:
    """Load the two numeric columns from a CSV file using NumPy."""
    if not os.path.exists(path):
        raise FileNotFoundError(f"Dataset not found: {path}")

    return np.loadtxt(
        path,
        delimiter=",",
        skiprows=1,
        dtype=float,
    )


def run_test(
    name: str,
    X: np.ndarray,
    expected_clusters: int,
    neighbor_scale: float,
) -> bool:
    """Run one clustering test and report whether the expected count is found."""
    try:
        labels, _ = regular_pattern_clustering(
            X,
            neighbor_scale=neighbor_scale,
        )

        found = len(np.unique(labels))
        passed = found == expected_clusters
        status = "PASS" if passed else "CHECK"

        print(
            f"{name:<35} scale={neighbor_scale:<4.1f} "
            f"expected={expected_clusters:<2} found={found:<2} {status}"
        )

        return passed

    except (ValueError, FloatingPointError) as error:
        print(
            f"{name:<35} scale={neighbor_scale:<4.1f} "
            f"ERROR: {error}"
        )
        return False


def main() -> None:
    """Run robustness checks on supplied and generated datasets."""
    project_root = os.path.dirname(
        os.path.dirname(os.path.abspath(__file__))
    )
    data_dir = os.path.join(project_root, "data")

    print("REGULAR-PATTERN CLUSTERING: ROBUSTNESS CHECKS")
    print("=" * 55)
    print("A PASS means the expected number of clusters was identified.\n")

    # 1. Check the two supplied examination datasets.
    supplied = [
        ("difficult_data01.csv", 6),
        ("difficult_data02.csv", 12),
    ]

    for filename, expected in supplied:
        X = load_dataset(os.path.join(data_dir, filename))
        run_test(filename, X, expected, neighbor_scale=6.0)

    # 2. Test different numbers of groups and pattern arrangements.
    print("\nGENERATED PATTERNS")

    generated_cases = [
        ("six-group grid, low spread", 2, 3, 50, 0.20, False),
        ("six-group grid, medium spread", 2, 3, 50, 0.35, False),
        ("six-group grid, higher spread", 2, 3, 50, 0.50, False),
        ("twelve-group staggered, low", 3, 4, 50, 0.20, True),
        ("twelve-group staggered, medium", 3, 4, 50, 0.35, True),
        ("twelve-group staggered, higher", 3, 4, 50, 0.50, True),
    ]

    for index, (
        name,
        rows,
        columns,
        count,
        spread,
        staggered,
    ) in enumerate(generated_cases):

        X = make_pattern(
            rows,
            columns,
            count,
            spread,
            random_state=100 + index,
            staggered=staggered,
        )

        expected = rows * columns

        run_test(
            name,
            X,
            expected,
            neighbor_scale=6.0,
        )

    # 3. Examine sensitivity to the neighbourhood-scale parameter.
    print("\nNEIGHBOUR-SCALE SENSITIVITY")

    X = make_pattern(
        2,
        3,
        50,
        0.25,
        random_state=321,
    )

    for scale in (3.0, 4.0, 6.0, 8.0):
        run_test(
            "same six-group pattern",
            X,
            6,
            neighbor_scale=scale,
        )

    # 4. Test different distances between the group centres.
    print("\nDISTANCE BETWEEN GROUPS")

    for spacing in (3.0, 4.0, 5.0, 7.0, 9.0):
        X = make_pattern(
            rows=2,
            columns=3,
            points_per_cluster=50,
            dispersion=0.35,
            random_state=789,
            spacing=spacing,
        )

        run_test(
            f"group spacing = {spacing:g}",
            X,
            expected_clusters=6,
            neighbor_scale=6.0,
        )

    # 5. Uniform coordinate scaling should not change relative distances.
    print("\nCOORDINATE-SCALE INVARIANCE")

    X = make_pattern(
        2,
        3,
        50,
        0.25,
        random_state=456,
    )

    for factor in (0.01, 1.0, 100.0):
        run_test(
            f"coordinates multiplied by {factor:g}",
            X * factor,
            6,
            neighbor_scale=6.0,
        )

    print("\nINTERPRETATION:")
    print("- PASS means the expected number of clusters was identified.")
    print("- CHECK means the algorithm found a different number.")
    print("- Too many clusters can indicate that groups were split.")
    print("- Too few clusters can indicate that separate groups were merged.")
    print("- These are diagnostic tests, not a guarantee for every pattern.")


if __name__ == "__main__":
    main()

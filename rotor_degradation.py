"""Rotor-degradation simulation and signal-feature utilities."""

import argparse
import math
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from scipy import stats


TIME_FEATURE_NAMES = (
    "mean",
    "rms",
    "peak_to_peak",
    "skewness",
    "kurtosis",
    "shape_factor",
    "crest_factor",
    "impulse_factor",
    "margin_factor",
)


@dataclass(frozen=True)
class DegradationSeries:
    time_days: np.ndarray
    shaft_stiffness: np.ndarray
    rubbing_stiffness: np.ndarray
    remaining_life_days: np.ndarray


@dataclass(frozen=True)
class MonitoringSeries:
    indices: np.ndarray
    remaining_life_days: np.ndarray
    rubbing_stiffness: np.ndarray


def simulate_stiffness_degradation(
    *,
    step_days: float = 1.0 / 480.0,
    normal_days: float = 20.0,
    failure_day: float = 120.0,
    base_stiffness: float = 5.0e7,
    degradation_scale: float = 5.0e4,
    seed: int = 42,
) -> DegradationSeries:
    """Evaluate the historical logarithmic stiffness-degradation schedule."""
    if step_days <= 0.0:
        raise ValueError("step_days must be positive")
    if not 0.0 < normal_days < failure_day:
        raise ValueError("Require 0 < normal_days < failure_day")

    rng = np.random.default_rng(seed)
    normal_count = int(round(normal_days / step_days))
    shaft_values = [base_stiffness] * normal_count
    rubbing_values = [0.0] * normal_count

    degradation_times = np.arange(normal_days, failure_day, step_days)
    retained_times: list[float] = []
    for time_day in degradation_times:
        log_term = math.log(time_day + 1.0 - normal_days) ** 4
        oscillation = math.sin(time_day * 150.0)
        shaft_delta = abs(
            degradation_scale * log_term
            + abs(degradation_scale * rng.normal() * oscillation)
        )
        rubbing_delta = abs(
            degradation_scale * log_term
            + abs(degradation_scale * rng.normal() * oscillation)
        )
        shaft_value = base_stiffness - shaft_delta
        if shaft_value < 0.0:
            break
        shaft_values.append(shaft_value)
        rubbing_values.append(rubbing_delta)
        retained_times.append(float(time_day))

    elapsed = np.arange(len(shaft_values), dtype=float) * step_days
    remaining_life = np.full(len(shaft_values), failure_day, dtype=float)
    degradation_count = len(retained_times)
    if degradation_count:
        remaining_life[-degradation_count:] = (
            failure_day
            - normal_days
            - np.arange(degradation_count, dtype=float) * step_days
        )

    return DegradationSeries(
        time_days=elapsed,
        shaft_stiffness=np.asarray(shaft_values, dtype=np.float64),
        rubbing_stiffness=np.asarray(rubbing_values, dtype=np.float64),
        remaining_life_days=remaining_life,
    )


def select_monitoring_points(
    series: DegradationSeries,
    *,
    stride: int = 120,
    offset: int = 10,
) -> MonitoringSeries:
    """Select regularly spaced monitoring indices from a degradation series."""
    if stride < 1:
        raise ValueError("stride must be at least 1")
    if not 0 <= offset < stride:
        raise ValueError("offset must satisfy 0 <= offset < stride")
    indices = np.arange(offset, len(series.time_days), stride, dtype=int)
    return MonitoringSeries(
        indices=indices,
        remaining_life_days=series.remaining_life_days[indices].astype(np.float32),
        rubbing_stiffness=series.rubbing_stiffness[indices].astype(np.float64),
    )


def sensor_dof_slices(
    nodes: tuple[int, ...] = (1, 8, 10),
    *,
    dofs_per_node: int = 6,
    directions: int = 3,
) -> tuple[slice, ...]:
    """Map rotor nodes to contiguous displacement degree-of-freedom slices."""
    if dofs_per_node < directions or directions < 1:
        raise ValueError("Require dofs_per_node >= directions >= 1")
    return tuple(
        slice(node * dofs_per_node, node * dofs_per_node + directions)
        for node in nodes
    )


def build_reference_rotor() -> object:
    """Construct the shaft, disks, and bearings used by the historical simulator."""
    try:
        import ross as rs
    except ImportError as exc:
        raise RuntimeError("Install ross-rotordynamics to construct the rotor.") from exc

    shaft_class = getattr(rs, "ShaftElement6DoF", None) or getattr(rs, "ShaftElement")
    disk_class = getattr(rs, "DiskElement6DoF", None) or getattr(rs, "DiskElement")
    bearing_class = getattr(rs, "BearingElement6DoF", None) or getattr(rs, "BearingElement")

    steel = rs.Material(name="40Cr", rho=9850, E=2.17e11, Poisson=0.32)
    shaft_elements = [
        shaft_class(
            material=steel,
            L=0.2,
            idl=0.0,
            odl=0.05,
            idr=0.0,
            odr=0.05,
            alpha=8.0501,
            beta=1.0e-5,
            rotary_inertia=True,
            shear_effects=True,
        )
        for _ in range(11)
    ]
    disks = [
        disk_class(n=4, m=2.6375, Id=0.0045, Ip=0.0055),
        disk_class(n=10, m=2.6375, Id=0.0045, Ip=0.0055),
    ]
    bearing_parameters = [
        dict(n=1, kxx=3.5e7, kyy=4.5e7, cxx=2.4, cyy=2.507),
        dict(n=8, kxx=4.5e7, kyy=3.5e7, cxx=5.4, cyy=6.4553),
    ]
    if "6DoF" in bearing_class.__name__:
        for parameters in bearing_parameters:
            parameters.update(kzz=0.0, czz=0.0)
    bearings = [bearing_class(**parameters) for parameters in bearing_parameters]
    return rs.Rotor(shaft_elements, disks, bearings)


def simulate_rubbing_responses(
    rotor: object,
    rubbing_stiffness: np.ndarray,
    *,
    sampling_frequency: int = 2048,
    duration_seconds: float = 4.0,
    discard_samples: int = 2048,
    sensor_nodes: tuple[int, ...] = (1, 8, 10),
    speed_rpm: float = 9000.0,
    maximum_samples: int | None = None,
) -> dict[int, np.ndarray]:
    """Run the ROSS rubbing-response solver for selected monitoring points."""
    try:
        from ross.units import Q_
    except ImportError as exc:
        raise RuntimeError("Install ross-rotordynamics to run the simulator.") from exc

    if sampling_frequency < 1:
        raise ValueError("sampling_frequency must be positive")
    stiffness_values = np.asarray(rubbing_stiffness, dtype=float)
    if maximum_samples is not None:
        if maximum_samples < 1:
            raise ValueError("maximum_samples must be at least 1")
        stiffness_values = stiffness_values[:maximum_samples]

    slices = sensor_dof_slices(sensor_nodes)
    collected: dict[int, list[np.ndarray]] = {node: [] for node in sensor_nodes}
    unbalance_magnitude = np.asarray([5.0e-4, 10.0])
    unbalance_phase = np.asarray([-np.pi / 2.0, 10.0])

    for stiffness in stiffness_values:
        rubbing = rotor.run_rubbing(
            dt=1.0 / sampling_frequency,
            tI=0,
            tF=duration_seconds,
            deltaRUB=1.0e-4,
            kRUB=float(stiffness),
            cRUB=60.0,
            miRUB=0.3,
            posRUB=10,
            speed=Q_(speed_rpm, "RPM"),
            unbalance_magnitude=unbalance_magnitude,
            unbalance_phase=unbalance_phase,
            print_progress=False,
        )
        response = np.asarray(rubbing.run_time_response().yout)
        if response.shape[0] <= discard_samples + 1:
            raise ValueError("The response is shorter than the discarded transient interval.")
        steady = response[discard_samples:-1]
        for node, dof_slice in zip(sensor_nodes, slices):
            collected[node].append(steady[:, dof_slice].T.astype(np.float32))

    return {
        node: np.asarray(responses, dtype=np.float32)
        for node, responses in collected.items()
    }


def time_domain_features(signals: np.ndarray) -> np.ndarray:
    """Compute the nine time-domain features used by the historical script."""
    values = np.asarray(signals, dtype=float)
    if values.ndim == 1:
        values = values[None, :]
    if values.ndim != 2 or values.shape[1] == 0:
        raise ValueError("signals must have shape (samples, time_points)")

    epsilon = np.finfo(float).eps
    mean = values.mean(axis=1)
    standard_deviation = values.std(axis=1)
    rms = np.sqrt(np.square(mean) + np.square(standard_deviation))
    peak = values.max(axis=1)
    absolute_mean = np.abs(values).mean(axis=1)
    root_absolute_mean = np.sqrt(np.abs(values)).mean(axis=1)
    return np.column_stack(
        [
            mean,
            rms,
            np.ptp(values, axis=1),
            stats.skew(values, axis=1),
            stats.kurtosis(values, axis=1),
            rms / np.maximum(absolute_mean, epsilon),
            peak / np.maximum(rms, epsilon),
            peak / np.maximum(absolute_mean, epsilon),
            peak / np.maximum(np.square(root_absolute_mean), epsilon),
        ]
    ).astype(np.float32)


def fft_values(signal: np.ndarray, sampling_frequency: float) -> tuple[np.ndarray, np.ndarray]:
    """Return single-sided FFT amplitudes and their frequency coordinates."""
    values = np.asarray(signal, dtype=float)
    if values.ndim != 1 or values.size < 2:
        raise ValueError("signal must be a one-dimensional array with at least two values")
    frequencies = np.fft.rfftfreq(values.size, d=1.0 / sampling_frequency)
    amplitudes = 2.0 / values.size * np.abs(np.fft.rfft(values))
    return amplitudes, frequencies


def fft_power_spectrum(
    signal: np.ndarray,
    sampling_frequency: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Return amplitudes, direct power, and autocorrelation-derived power."""
    values = np.asarray(signal, dtype=float)
    amplitudes, frequencies = fft_values(values, sampling_frequency)
    direct_power = np.square(amplitudes) / values.size
    correlation = np.correlate(values, values, mode="same")
    correlation_power = np.abs(np.fft.rfft(correlation))
    denominator = max(float(correlation_power.max()), np.finfo(float).eps)
    correlation_power_db = 10.0 * np.log10(
        np.maximum(correlation_power / denominator, np.finfo(float).eps)
    )
    return frequencies, amplitudes, direct_power, correlation_power_db


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--simulate",
        action="store_true",
        help="Run the ROSS solver and write a compressed NumPy archive.",
    )
    parser.add_argument("--samples", type=int, default=1)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output-dir", type=Path, default=Path("outputs"))
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    degradation = simulate_stiffness_degradation(seed=args.seed)
    monitoring = select_monitoring_points(degradation)
    print(
        f"degradation_points={len(degradation.time_days)} "
        f"monitoring_points={len(monitoring.indices)}"
    )
    if not args.simulate:
        return
    if args.samples < 1:
        raise ValueError("--samples must be at least 1")

    rotor = build_reference_rotor()
    responses = simulate_rubbing_responses(
        rotor,
        monitoring.rubbing_stiffness,
        maximum_samples=args.samples,
    )
    args.output_dir.mkdir(parents=True, exist_ok=True)
    output_path = args.output_dir / "rubbing_simulation.npz"
    np.savez_compressed(
        output_path,
        monitoring_indices=monitoring.indices[: args.samples],
        remaining_life_days=monitoring.remaining_life_days[: args.samples],
        rubbing_stiffness=monitoring.rubbing_stiffness[: args.samples],
        **{f"node_{node}": array for node, array in responses.items()},
    )
    print(f"Wrote {output_path}")


if __name__ == "__main__":
    main()

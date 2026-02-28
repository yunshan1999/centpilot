"""
Monte Carlo Glauber model for Au+Au collisions.

Re-implemented in Python/numpy from STAR's StFastGlauberMcMaker (C++).
Reference: star-bnl/star-sw, StFastGlauberMcMaker.cxx ~line 850

Physics:
- Nuclear density: Woods-Saxon distribution
- Collision criterion: hard-sphere (overlap area = sigma_NN)
- Outputs: (b, Npart, Ncoll) per event → used for NBD RefMult model
"""

import numpy as np
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional, Tuple
from tqdm import tqdm


@dataclass
class GlauberConfig:
    A: int = 197              # mass number
    Z: int = 79               # atomic number
    R_fm: float = 6.38        # Woods-Saxon radius [fm]
    a_fm: float = 0.535       # skin depth [fm]
    sigma_nn_mb: float = 30.0 # inelastic NN cross section [mb]
    n_events: int = 1_000_000
    b_max_fm: float = 20.0
    hard_core_fm: float = 0.4  # minimum inter-nucleon distance [fm]
    seed: int = 42

    @property
    def sigma_nn_fm2(self) -> float:
        """Convert mb to fm^2 (1 mb = 0.1 fm^2)."""
        return self.sigma_nn_mb * 0.1

    @property
    def d_min_fm(self) -> float:
        """Minimum transverse distance for collision (hard sphere)."""
        return np.sqrt(self.sigma_nn_fm2 / np.pi)


class WoodsSaxonSampler:
    """
    Sample 3D nucleon positions from Woods-Saxon density:
        rho(r) = rho_0 / (1 + exp((r - R) / a))

    Uses inverse-CDF sampling for r, uniform for angles.
    """

    def __init__(self, R: float, a: float, seed: int = 42):
        self.R = R
        self.a = a
        self.rng = np.random.default_rng(seed)
        self._r_max = R + 10.0 * a
        self._build_cdf()

    def _woods_saxon(self, r: np.ndarray) -> np.ndarray:
        return 1.0 / (1.0 + np.exp((r - self.R) / self.a))

    def _build_cdf(self, n_points: int = 10000):
        """Pre-compute CDF of r^2 * WS(r) for inverse-CDF sampling."""
        r = np.linspace(0, self._r_max, n_points)
        pdf = r**2 * self._woods_saxon(r)
        cdf = np.cumsum(pdf)
        cdf /= cdf[-1]
        self._r_grid = r
        self._cdf = cdf

    def _sample_r(self, n: int) -> np.ndarray:
        """Sample radii via inverse CDF."""
        u = self.rng.uniform(0, 1, n)
        return np.interp(u, self._cdf, self._r_grid)

    def sample(self, n_nucleons: int) -> np.ndarray:
        """
        Sample nucleon positions.

        Returns
        -------
        positions : (n_nucleons, 3) array of (x, y, z) in fm
        """
        r = self._sample_r(n_nucleons)
        cos_theta = self.rng.uniform(-1, 1, n_nucleons)
        phi = self.rng.uniform(0, 2 * np.pi, n_nucleons)

        sin_theta = np.sqrt(1.0 - cos_theta**2)
        x = r * sin_theta * np.cos(phi)
        y = r * sin_theta * np.sin(phi)
        z = r * cos_theta

        return np.column_stack([x, y, z])


class GlauberMC:
    """
    Monte Carlo Glauber model engine.

    For each event:
      1. Sample impact parameter b ~ uniform in area (b in [0, b_max])
      2. Generate two Au nuclei (A nucleons each) from Woods-Saxon
      3. Shift nucleus A by +b/2, nucleus B by -b/2 in x
      4. For each nucleon pair (i in A, j in B): collide if
             (dx^2 + dy^2) < sigma_NN / pi   [transverse plane]
      5. Count Npart (nucleons with >= 1 collision) and Ncoll (total collisions)
    """

    def __init__(self, config: GlauberConfig):
        self.cfg = config
        self.rng = np.random.default_rng(config.seed)
        self.ws = WoodsSaxonSampler(config.R_fm, config.a_fm, seed=config.seed + 1)
        self._d_coll2 = config.d_min_fm**2  # squared collision distance

    def _sample_impact_parameter(self, n: int) -> np.ndarray:
        """
        Sample impact parameters uniformly in area:
          b ~ sqrt(u) * b_max, where u ~ Uniform(0, 1)
        """
        u = self.rng.uniform(0, 1, n)
        return np.sqrt(u) * self.cfg.b_max_fm

    def _generate_nucleus(self) -> np.ndarray:
        """
        Generate one nucleus: (A, 3) array of nucleon positions [fm].
        Applies hard-core repulsion: reject nucleon if < hard_core_fm from any existing.
        """
        A = self.cfg.A
        d_hc = self.cfg.hard_core_fm
        d_hc2 = d_hc**2

        positions = np.empty((A, 3))
        n_placed = 0

        # Sample in batches for efficiency
        batch_size = max(A * 4, 500)

        while n_placed < A:
            candidates = self.ws.sample(batch_size)
            for pos in candidates:
                if n_placed == 0:
                    positions[n_placed] = pos
                    n_placed += 1
                else:
                    existing = positions[:n_placed]
                    diff = existing - pos
                    dist2 = np.sum(diff**2, axis=1)
                    if np.all(dist2 > d_hc2):
                        positions[n_placed] = pos
                        n_placed += 1
                if n_placed == A:
                    break

        return positions

    def _collide_nuclei(
        self,
        nuc_a: np.ndarray,
        nuc_b: np.ndarray,
        b: float,
    ) -> Tuple[int, int]:
        """
        Compute Npart and Ncoll for one event.

        Parameters
        ----------
        nuc_a : (A, 3) positions of nucleus A (centered at x=+b/2)
        nuc_b : (A, 3) positions of nucleus B (centered at x=-b/2)
        b     : impact parameter [fm]

        Returns
        -------
        (Npart, Ncoll)
        """
        # Shift in x by ±b/2
        pos_a = nuc_a.copy()
        pos_b = nuc_b.copy()
        pos_a[:, 0] += b / 2.0
        pos_b[:, 0] -= b / 2.0

        A = self.cfg.A
        d2 = self._d_coll2

        # Transverse distances^2: (A x A) matrix
        dx = pos_a[:, 0:1] - pos_b[:, 0]   # (A, A)
        dy = pos_a[:, 1:2] - pos_b[:, 1]   # (A, A)
        r2_transverse = dx**2 + dy**2       # (A, A)

        # Collision matrix
        collide = r2_transverse < d2        # (A, A) bool

        # Npart: any nucleon in A or B with at least one collision
        participated_a = collide.any(axis=1)  # (A,)
        participated_b = collide.any(axis=0)  # (A,)
        npart = int(participated_a.sum() + participated_b.sum())

        # Ncoll: total number of nucleon-nucleon collisions
        ncoll = int(collide.sum())

        return npart, ncoll

    def run(
        self,
        output_path: Optional[Path] = None,
        progress: bool = True,
    ) -> dict:
        """
        Run n_events Glauber events.

        Parameters
        ----------
        output_path : if provided, save results as .npz
        progress    : show tqdm progress bar

        Returns
        -------
        dict with numpy arrays:
            'b'     : impact parameters [fm]  (n_events,)
            'Npart' : participants per event   (n_events,)
            'Ncoll' : binary collisions        (n_events,)
        """
        n = self.cfg.n_events
        b_arr     = np.empty(n, dtype=np.float32)
        npart_arr = np.empty(n, dtype=np.int32)
        ncoll_arr = np.empty(n, dtype=np.int32)

        # Pre-sample all impact parameters
        b_arr[:] = self._sample_impact_parameter(n)

        iterator = range(n)
        if progress:
            iterator = tqdm(iterator, desc="Glauber MC", unit="ev")

        for i in iterator:
            nuc_a = self._generate_nucleus()
            nuc_b = self._generate_nucleus()
            npart, ncoll = self._collide_nuclei(nuc_a, nuc_b, b_arr[i])
            npart_arr[i] = npart
            ncoll_arr[i] = ncoll

        result = {"b": b_arr, "Npart": npart_arr, "Ncoll": ncoll_arr}

        if output_path is not None:
            output_path = Path(output_path)
            output_path.parent.mkdir(parents=True, exist_ok=True)
            np.savez_compressed(output_path, **result)

        return result

    def run_fast(
        self,
        output_path: Optional[Path] = None,
        progress: bool = True,
        batch_size: int = 1000,
    ) -> dict:
        """
        Faster version: generates nuclei in batches.
        Skips hard-core repulsion for speed (acceptable for large A).
        Use this as default; use run() only for validation.
        """
        n = self.cfg.n_events
        b_arr     = np.empty(n, dtype=np.float32)
        npart_arr = np.empty(n, dtype=np.int32)
        ncoll_arr = np.empty(n, dtype=np.int32)

        b_arr[:] = self._sample_impact_parameter(n)

        A = self.cfg.A
        d2 = self._d_coll2
        n_batches = (n + batch_size - 1) // batch_size

        iterator = range(n_batches)
        if progress:
            iterator = tqdm(iterator, desc="Glauber MC (fast)", unit="batch")

        idx = 0
        for _ in iterator:
            end = min(idx + batch_size, n)
            batch_n = end - idx

            for j in range(batch_n):
                # Sample nuclei without hard-core check
                nuc_a = self.ws.sample(A)
                nuc_b = self.ws.sample(A)
                npart, ncoll = self._collide_nuclei(nuc_a, nuc_b, b_arr[idx + j])
                npart_arr[idx + j] = npart
                ncoll_arr[idx + j] = ncoll

            idx = end

        result = {"b": b_arr, "Npart": npart_arr, "Ncoll": ncoll_arr}

        if output_path is not None:
            output_path = Path(output_path)
            output_path.parent.mkdir(parents=True, exist_ok=True)
            np.savez_compressed(output_path, **result)

        return result


def load_or_generate(
    config: GlauberConfig,
    cache_path: Path,
    fast: bool = True,
    progress: bool = True,
) -> dict:
    """
    Load Glauber table from cache if it exists, otherwise generate and save.

    Parameters
    ----------
    config     : GlauberConfig
    cache_path : .npz file path
    fast       : use fast mode (no hard-core repulsion)

    Returns
    -------
    dict with 'b', 'Npart', 'Ncoll' arrays
    """
    cache_path = Path(cache_path)
    if cache_path.exists():
        data = np.load(cache_path)
        print(f"Loaded Glauber table from {cache_path} "
              f"({len(data['Npart']):,} events)")
        return dict(data)

    print(f"Generating Glauber MC ({config.n_events:,} events, "
          f"sigma_NN={config.sigma_nn_mb} mb)...")
    mc = GlauberMC(config)
    result = mc.run_fast(output_path=cache_path, progress=progress) if fast \
        else mc.run(output_path=cache_path, progress=progress)

    print(f"Saved Glauber table to {cache_path}")
    return result


def glauber_summary(table: dict) -> dict:
    """Compute summary statistics of a Glauber table for QA."""
    npart = table["Npart"]
    ncoll = table["Ncoll"]
    b     = table["b"]

    mask_central = b < 3.0   # b < 3 fm ≈ 0-5% central for Au+Au

    return {
        "n_events": len(npart),
        "npart_mean": float(npart.mean()),
        "npart_max":  int(npart.max()),
        "ncoll_mean": float(ncoll.mean()),
        "ncoll_max":  int(ncoll.max()),
        "npart_central_mean": float(npart[mask_central].mean()) if mask_central.any() else np.nan,
        "ncoll_central_mean": float(ncoll[mask_central].mean()) if mask_central.any() else np.nan,
        "b_mean": float(b.mean()),
    }

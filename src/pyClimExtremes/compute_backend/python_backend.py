# compute_backends/python_backend.py
from functools import partial, wraps
from typing import Any, Callable

import numpy as np
from netCDF4 import num2date  # type: ignore
from numba import cuda  # type: ignore

from pyClimExtremes.compute_backend.backend_registry import register_backend
from pyClimExtremes.compute_backend.python_backend_helper_methods import (
    complete_groups,
    growing_season_length,
    max_spell_length_by_group,
    precipitation_quantiles_estimation,
    sum_spell_days_by_group,
    temperature_quantiles_estimation,
)
from pyClimExtremes.indices.registry import (
    ALL_FREQUENCIES,
    get_frequency_definition,
)
from pyClimExtremes.logging.setup_logging import get_logger

logger = get_logger(__name__)


def _normalize_dates_sequence(dates: Any) -> list[Any]:
    """Convert num2date output to a concrete sequence for downstream
    iteration.
    """
    if isinstance(dates, np.ndarray):
        return dates.reshape(-1).tolist()
    if np.isscalar(dates):
        return [dates]
    return list(dates)


def check_supported_compute_frequencies(func: Callable) -> Callable:
    """Decorator to check if compute_fq is supported."""

    @wraps(func)
    def wrapper(self, compute_fq, *args, **kwargs):
        if compute_fq not in self.supported_compute_frequencies:
            err_msg = (
                f"Unsupported compute_fq '{compute_fq}', expected one of: "
                f"{self.scf_str}"
            )
            logger.error(err_msg, stack_info=True)
            raise ValueError(err_msg)
        return func(self, compute_fq, *args, **kwargs)

    return wrapper


def _masked_group_inv(
    frequency, years: np.ndarray, months: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """Group only timesteps whose month belongs to the frequency;
    others get -1.
    """
    group_key = frequency.group_key_factory()(years, months)
    valid_mask = np.isin(months, frequency.months)

    inv = np.full(group_key.shape, -1, dtype=int)
    uniq, valid_inv = np.unique(group_key[valid_mask], return_inverse=True)

    if frequency.fq_type == "season" and uniq.size:
        complete_groups = np.array(
            [
                np.all(
                    np.isin(
                        frequency.months,
                        months[valid_mask][valid_inv == group],
                    )
                )
                for group in range(uniq.size)
            ]
        )
        valid_inv[~complete_groups[valid_inv]] = -1
        kept_groups = np.flatnonzero(complete_groups)
        group_renumbering = np.full(uniq.size, -1, dtype=int)
        group_renumbering[kept_groups] = np.arange(kept_groups.size)
        valid_inv[valid_inv >= 0] = group_renumbering[
            valid_inv[valid_inv >= 0]
        ]
        uniq = uniq[kept_groups]

    inv[valid_mask] = valid_inv
    return uniq, inv


def _cuda_available() -> bool:
    """Check CUDA availability by probing the driver directly.

    ``cuda.is_available()`` can return False even when the GPU is present if
    CUDA toolkit libraries are not on the dynamic linker path. Calling
    ``cuda.detect()`` (or listing devices) actually initialises the driver and
    is a more reliable check.
    """
    try:
        return len(cuda.gpus) > 0
    except Exception:
        return False


@register_backend("python")
class PythonBackend:
    """Python backend for ETCCDI index calculations."""

    def __init__(self, use_cuda_if_available: bool = True):
        self.backend_name = "python"
        self.supported_compute_frequencies = set(ALL_FREQUENCIES)
        self.scf_str = ", ".join(sorted(self.supported_compute_frequencies))
        self.use_cuda = use_cuda_if_available and _cuda_available()
        self._temperature_quantiles_estimation = partial(
            temperature_quantiles_estimation, use_cuda=self.use_cuda
        )
        self._precipitation_quantiles_estimation = (
            precipitation_quantiles_estimation
        )
        self._growing_season_length = growing_season_length
        self._complete_groups = complete_groups
        self._max_spell_length_by_group = max_spell_length_by_group
        self._sum_spell_days_by_group = sum_spell_days_by_group

    def get_time_out(
        self,
        compute_fq: str,
        time_array: np.ndarray,
        time_units: str,
        calendar: str,
        group_index: np.ndarray | None = None,
    ) -> np.ndarray:
        """Compute output time coordinate using mean-of-period timestamps.

        If `group_index` is provided (the `inv` array from `np.unique`), it is
        reused to avoid recomputing grouping. Otherwise grouping is derived
        from the time array.
        """
        if time_array is None or time_array.size == 0:
            return np.array([])

        dates = _normalize_dates_sequence(
            num2date(time_array, units=time_units, calendar=calendar)
        )
        frequency = get_frequency_definition(compute_fq)
        years = np.fromiter(
            (d.year for d in dates), dtype=int, count=len(time_array)
        )
        months = np.fromiter(
            (d.month for d in dates), dtype=int, count=len(time_array)
        )

        if group_index is None:
            _, inv = _masked_group_inv(frequency, years, months)
        else:
            inv = group_index

        n_groups = int(inv.max()) + 1 if inv.size else 0
        out = np.empty(n_groups, dtype=float)
        for i in range(n_groups):
            out[i] = float(time_array[inv == i].mean())

        return out

    def group_indices(
        self,
        compute_fq: str,
        time_array: np.ndarray,
        time_units: str,
        calendar: str = "standard",
    ) -> tuple[np.ndarray, np.ndarray]:
        """Return (uniq, inv) grouping arrays for time aggregation."""

        if time_array is None or time_array.size == 0:
            return np.array([]), np.array([], dtype=int)

        dates = _normalize_dates_sequence(
            num2date(time_array, units=time_units, calendar=calendar)
        )
        years = np.fromiter(
            (d.year for d in dates), dtype=int, count=len(time_array)
        )
        months = np.fromiter(
            (d.month for d in dates), dtype=int, count=len(time_array)
        )

        frequency = get_frequency_definition(compute_fq)
        return _masked_group_inv(frequency, years, months)

    def _aggregate_by_group(
        self,
        data: np.ndarray,
        group_index: np.ndarray | None,
        reducer,
    ) -> np.ndarray:
        """Aggregate over the time dimension using provided group mapping."""
        if group_index is None:
            raise ValueError("group_index is required for aggregation")

        n_groups = int(group_index.max()) + 1 if group_index.size else 0
        out_shape = (n_groups,) + tuple(data.shape[1:])
        out = np.empty(out_shape, dtype=data.dtype)

        for i in range(n_groups):
            out[i] = reducer(data[group_index == i], axis=0)

        return out

    # ================================================================ #
    # === Quantiles ================================================== #
    # ================================================================ #
    # These indices are used to estimate quantile thresholds from daily
    # data. Then the thresholds are applied to compute the impact
    # indices that are computed relative to these quantiles, e.g.
    # tn10p, tn90p, tx10p, tx90p for temperature and r95p, r99p for
    # precipitation.

    # --- temperature quantiles ---
    @check_supported_compute_frequencies
    def tn_qXXp(
        self,
        compute_fq,
        tasmin_data,
        group_index,
        quantile,
        base_period_mask,
        time_array,
        time_units,
        calendar,
        window_size,
        bootstrap_samples,
        random_seed=None,
    ):
        """Compute one or more TN percentile thresholds."""
        return self._temperature_quantiles_estimation(
            temp_data=tasmin_data,
            quantile=quantile,
            base_period_mask=base_period_mask,
            group_index=group_index,
            time_array=time_array,
            time_units=time_units,
            calendar=calendar,
            window_size=window_size,
            bootstrap_samples=bootstrap_samples,
            random_seed=random_seed,
        )

    @check_supported_compute_frequencies
    def tn_q10p(
        self,
        compute_fq,
        tasmin_data,
        group_index,
        base_period_mask,
        time_array,
        time_units,
        calendar,
        window_size,
        bootstrap_samples,
        random_seed=None,
    ):
        """Compute TN10p thresholds (10th percentile of daily minimum temp)."""
        return self.tn_qXXp(
            compute_fq=compute_fq,
            tasmin_data=tasmin_data,
            group_index=group_index,
            quantile=0.1,
            base_period_mask=base_period_mask,
            time_array=time_array,
            time_units=time_units,
            calendar=calendar,
            window_size=window_size,
            bootstrap_samples=bootstrap_samples,
            random_seed=random_seed,
        )

    @check_supported_compute_frequencies
    def tn_q90p(
        self,
        compute_fq,
        tasmin_data,
        group_index,
        base_period_mask,
        time_array,
        time_units,
        calendar,
        window_size,
        bootstrap_samples,
        random_seed=None,
    ):
        """Compute TN90p thresholds (90th percentile of daily minimum temp)."""
        return self.tn_qXXp(
            compute_fq=compute_fq,
            tasmin_data=tasmin_data,
            group_index=group_index,
            quantile=0.9,
            base_period_mask=base_period_mask,
            time_array=time_array,
            time_units=time_units,
            calendar=calendar,
            window_size=window_size,
            bootstrap_samples=bootstrap_samples,
            random_seed=random_seed,
        )

    @check_supported_compute_frequencies
    def tx_qXXp(
        self,
        compute_fq,
        tasmax_data,
        group_index,
        quantile,
        base_period_mask,
        time_array,
        time_units,
        calendar,
        window_size,
        bootstrap_samples,
        random_seed=None,
    ):
        """Compute one or more TX percentile thresholds."""
        return self._temperature_quantiles_estimation(
            temp_data=tasmax_data,
            quantile=quantile,
            base_period_mask=base_period_mask,
            group_index=group_index,
            time_array=time_array,
            time_units=time_units,
            calendar=calendar,
            window_size=window_size,
            bootstrap_samples=bootstrap_samples,
            random_seed=random_seed,
        )

    @check_supported_compute_frequencies
    def tx_q10p(
        self,
        compute_fq,
        tasmax_data,
        group_index,
        base_period_mask,
        time_array,
        time_units,
        calendar,
        window_size,
        bootstrap_samples,
        random_seed=None,
    ):
        """Compute TX10p thresholds (10th percentile of daily maximum temp)."""
        return self.tx_qXXp(
            compute_fq=compute_fq,
            tasmax_data=tasmax_data,
            group_index=group_index,
            quantile=0.1,
            base_period_mask=base_period_mask,
            time_array=time_array,
            time_units=time_units,
            calendar=calendar,
            window_size=window_size,
            bootstrap_samples=bootstrap_samples,
            random_seed=random_seed,
        )

    @check_supported_compute_frequencies
    def tx_q90p(
        self,
        compute_fq,
        tasmax_data,
        group_index,
        base_period_mask,
        time_array,
        time_units,
        calendar,
        window_size,
        bootstrap_samples,
        random_seed=None,
    ):
        """Compute TX90p thresholds (90th percentile of daily maximum temp)."""
        return self.tx_qXXp(
            compute_fq=compute_fq,
            tasmax_data=tasmax_data,
            group_index=group_index,
            quantile=0.9,
            base_period_mask=base_period_mask,
            time_array=time_array,
            time_units=time_units,
            calendar=calendar,
            window_size=window_size,
            bootstrap_samples=bootstrap_samples,
            random_seed=random_seed,
        )

    # --- precipitation quantiles ---

    @check_supported_compute_frequencies
    def pr_qXXp(
        self,
        compute_fq: str,
        pr_data: np.ndarray,
        group_index: np.ndarray,
        quantile,
        base_period_mask: np.ndarray,
        wet_day_threshold: float,
    ) -> np.ndarray:
        """Compute one or more wet-day precipitation percentile thresholds."""
        return self._precipitation_quantiles_estimation(
            pr_data=pr_data,
            quantile=quantile,
            base_period_mask=base_period_mask,
            group_index=group_index,
            wet_day_threshold=wet_day_threshold,
        )

    @check_supported_compute_frequencies
    def pr_q95p(
        self,
        compute_fq: str,
        pr_data: np.ndarray,
        group_index: np.ndarray,
        quantile: float,
        base_period_mask: np.ndarray,
        wet_day_threshold: float,
    ) -> np.ndarray:
        """Wet-day 95th percentile precipitation threshold per grid point."""
        return self.pr_qXXp(
            compute_fq=compute_fq,
            pr_data=pr_data,
            group_index=group_index,
            quantile=quantile,
            base_period_mask=base_period_mask,
            wet_day_threshold=wet_day_threshold,
        )

    @check_supported_compute_frequencies
    def pr_q99p(
        self,
        compute_fq: str,
        pr_data: np.ndarray,
        group_index: np.ndarray,
        quantile: float,
        base_period_mask: np.ndarray,
        wet_day_threshold: float,
    ) -> np.ndarray:
        """Wet-day 99th percentile precipitation threshold per grid point."""
        return self.pr_qXXp(
            compute_fq=compute_fq,
            pr_data=pr_data,
            group_index=group_index,
            quantile=quantile,
            base_period_mask=base_period_mask,
            wet_day_threshold=wet_day_threshold,
        )

    # ================================================================ #
    # --- Temperature Indices ======================================== #
    # ================================================================ #
    # These are impact indices using temperature data directly or
    # applying quantile thresholds estimated from daily data.

    @check_supported_compute_frequencies
    def txx(
        self,
        compute_fq: str,
        tasmax_data: np.ndarray,
        group_index: np.ndarray,
        fixed_threshold: None = None,  # not used
    ):
        """Maximum of daily maximum temperature aggregated by period."""

        txx = self._aggregate_by_group(tasmax_data, group_index, np.max)
        logger.debug(f"Computed TXx with shape {txx.shape}")

        return txx

    @check_supported_compute_frequencies
    def txn(
        self,
        compute_fq: str,
        tasmax_data: np.ndarray,
        group_index: np.ndarray,
        fixed_threshold: None = None,  # not used
    ):
        """Minimum of daily maximum temperature aggregated by period."""

        txn = self._aggregate_by_group(tasmax_data, group_index, np.min)
        logger.debug(f"Computed TXn with shape {txn.shape}")

        return txn

    @check_supported_compute_frequencies
    def tnx(
        self,
        compute_fq: str,
        tasmin_data: np.ndarray,
        group_index: np.ndarray,
        fixed_threshold: None = None,  # not used
    ):
        """Maximum of daily minimum temperature aggregated by period."""

        tnx = self._aggregate_by_group(tasmin_data, group_index, np.max)
        logger.debug(f"Computed TNx with shape {tnx.shape}")

        return tnx

    @check_supported_compute_frequencies
    def tnn(
        self,
        compute_fq: str,
        tasmin_data: np.ndarray,
        group_index: np.ndarray,
        fixed_threshold: None = None,  # not used
    ):
        """Minimum of daily minimum temperature aggregated by period."""

        tnn = self._aggregate_by_group(tasmin_data, group_index, np.min)
        logger.debug(f"Computed TNn with shape {tnn.shape}")

        return tnn

    @check_supported_compute_frequencies
    def dtr(
        self,
        compute_fq: str,
        tasmax_data: np.ndarray,
        tasmin_data: np.ndarray,
        group_index: np.ndarray,
        fixed_threshold: None = None,  # not used
    ):
        """Diurnal temperature range aggregated by period."""

        dtr_daily = tasmax_data - tasmin_data
        dtr = self._aggregate_by_group(dtr_daily, group_index, np.mean)
        logger.debug(f"Computed DTR with shape {dtr.shape}")

        return dtr

    @check_supported_compute_frequencies
    def fd(
        self,
        compute_fq: str,
        tasmin_data: np.ndarray,
        group_index: np.ndarray,
        fixed_threshold: float,
    ):
        """Frost days (number of days with Tmin < 0°C or 273.15 K) for year

        Parameters
        ----------
        freeze_threshold : float
            Temperature threshold, use 0°C if input data is in degrees Celsius,
            or 273.15 K if input data is in Kelvin.
        """

        frost_days_daily = (tasmin_data < fixed_threshold).astype(int)
        fd = self._aggregate_by_group(frost_days_daily, group_index, np.sum)
        logger.debug(f"Computed FD with shape {fd.shape}")

        return fd

    @check_supported_compute_frequencies
    def su(
        self,
        compute_fq: str,
        tasmax_data: np.ndarray,
        group_index: np.ndarray,
        threshold: float,
    ):
        """Summer days (number of days with Tmax > 25°C or 298.15 K) for year

        Parameters
        ----------
        threshold : float
            Temperature threshold, default definition is 25°C if input data is
            in degrees Celsius, or 298.15 K if input data is in Kelvin.
        """

        summer_days_daily = (tasmax_data > threshold).astype(int)
        su = self._aggregate_by_group(summer_days_daily, group_index, np.sum)
        logger.debug(
            "Computed SU with threshold=%s and shape %s", threshold, su.shape
        )

        return su

    @check_supported_compute_frequencies
    def id(
        self,
        compute_fq: str,
        tasmax_data: np.ndarray,
        group_index: np.ndarray,
        fixed_threshold: float,
    ):
        """Ice days (number of days with Tmax < 0°C or 273.15 K) for year

        Parameters
        ----------
        fixed_threshold : float
            Temperature threshold, use 0°C if input data is in degrees Celsius,
            or 273.15 K if input data is in Kelvin.
        """

        ice_days_daily = (tasmax_data < fixed_threshold).astype(int)
        iday = self._aggregate_by_group(ice_days_daily, group_index, np.sum)
        logger.debug(f"Computed ID with shape {iday.shape}")

        return iday

    @check_supported_compute_frequencies
    def tr(
        self,
        compute_fq: str,
        tasmin_data: np.ndarray,
        group_index: np.ndarray,
        fixed_threshold: float,
    ):
        """Tropical nights (number of days with Tmin > 20°C or 293.15 K)
        for year

        Parameters
        ----------
        fixed_threshold : float
            Temperature threshold, default definition is 20°C if input data is
            in degrees Celsius, or 293.15 K if input data is in Kelvin.
        """

        tropical_nights_daily = (tasmin_data > fixed_threshold).astype(int)
        tr = self._aggregate_by_group(
            tropical_nights_daily, group_index, np.sum
        )
        logger.debug(f"Computed TR with shape {tr.shape}")

        return tr

    @check_supported_compute_frequencies
    def gsl(
        self,
        compute_fq: str,
        tasmax_data: np.ndarray,
        tasmin_data: np.ndarray,
        group_index: np.ndarray,
        fixed_threshold: float,
        time_array: np.ndarray | None = None,
        time_units: str | None = None,
        calendar: str | None = None,
        lat: np.ndarray | None = None,
    ):
        """Growing season length (GSL).

        Annual count between the first span of at least 6 days with daily
        mean temperature TG > 5 deg_C and the first span after July 1st
        (January 1st in the Southern Hemisphere) of 6 days with
        TG < 5 deg_C. As in climdex.pcic, TG = (TX + TN) / 2. In the
        Southern Hemisphere the season runs from July to June and is
        attributed to the year in which it starts.

        Years that are not covered completely by the input (January-December
        in the Northern Hemisphere, July-June in the Southern Hemisphere)
        are NaN, e.g. the last Southern Hemisphere season of a series that
        ends on December 31st.

        The spells are fixed by the definition (the start spell lies in the
        first half of the year, the end spell in the second half), so GSL
        takes no spell convention.
        """
        if compute_fq != "yr":
            err_msg = (
                f"GSL only supports annual frequency 'yr', got '{compute_fq}'"
            )
            logger.error(err_msg, stack_info=True)
            raise ValueError(err_msg)

        if time_array is None or time_units is None or calendar is None:
            err_msg = (
                "GSL requires time_array, time_units, and calendar parameters."
                " These must be passed from the index computation pipeline."
            )
            logger.error(err_msg, stack_info=True)
            raise ValueError(err_msg)

        if lat is None:
            err_msg = (
                "Latitude array is required for GSL computation "
                "to determine hemispheres."
            )
            logger.error(err_msg, stack_info=True)
            raise ValueError(err_msg)

        tas_data = (tasmax_data + tasmin_data) / 2.0

        dates = _normalize_dates_sequence(
            num2date(time_array, units=time_units, calendar=calendar)
        )
        years = np.fromiter(
            (d.year for d in dates), dtype=int, count=len(time_array)
        )
        months = np.fromiter(
            (d.month for d in dates), dtype=int, count=len(time_array)
        )

        n_groups = int(group_index.max()) + 1 if group_index.size else 0
        out = np.full(
            (n_groups,) + tas_data.shape[1:], np.nan, dtype=np.float32
        )

        nh_mask = lat >= 0
        sh_mask = lat < 0

        # --- Northern Hemisphere: calendar years, split at July 1st
        if np.any(nh_mask):
            gsl_nh = self._growing_season_length(
                tas_data=tas_data[:, nh_mask],
                group_index=group_index,
                months=months,
                fixed_threshold=fixed_threshold,
                run_len=6,
                transition_month=7,
            )
            nh_complete = self._complete_groups(
                dates, group_index, first_month=1, last_month=12
            )
            gsl_nh[~nh_complete] = np.nan
            out[:, nh_mask] = gsl_nh

        # --- Southern Hemisphere: July-June years, split at January 1st
        if np.any(sh_mask):
            first_year = years.min()
            years_gsl = years - (months < 7).astype(int)
            inset = years_gsl >= first_year

            unique_gsl_years, inv_gsl = np.unique(
                years_gsl[inset], return_inverse=True
            )
            gsl_sh = self._growing_season_length(
                tas_data=tas_data[inset][:, sh_mask],
                group_index=inv_gsl,
                months=months[inset],
                fixed_threshold=fixed_threshold,
                run_len=6,
                transition_month=1,
            )
            sh_complete = self._complete_groups(
                [d for d, keep in zip(dates, inset) if keep],
                inv_gsl,
                first_month=7,
                last_month=6,
            )
            gsl_sh[~sh_complete] = np.nan

            sh_out = out[:, sh_mask]
            for i, yg in enumerate(unique_gsl_years):
                year_idx = int(yg) - first_year
                if 0 <= year_idx < n_groups:
                    sh_out[year_idx] = gsl_sh[i]
            out[:, sh_mask] = sh_out

        logger.debug(f"Computed GSL with shape {out.shape}")
        return out

    @check_supported_compute_frequencies
    def tn10p(
        self,
        compute_fq: str,
        tasmin_data: np.ndarray,
        group_index: np.ndarray,
        threshold_array: np.ndarray,
    ):
        """Percentage of days when daily minimum temperature < 10th
        percentile (TN10p).
        """
        exceed_mask = tasmin_data < threshold_array
        n_groups = int(group_index.max()) + 1
        exceed_count = self._aggregate_by_group(
            exceed_mask.astype(np.float32), group_index, np.sum
        )
        days_per_group = np.array(
            [np.sum(group_index == i) for i in range(n_groups)],
            dtype=np.float32,
        )
        days_per_group = days_per_group.reshape(
            (n_groups,) + (1,) * (exceed_mask.ndim - 1)
        )
        tn10p = 100.0 * exceed_count / days_per_group
        logger.debug(f"Computed TN10p with shape {tn10p.shape}")
        return tn10p

    @check_supported_compute_frequencies
    def tn90p(
        self,
        compute_fq: str,
        tasmin_data: np.ndarray,
        group_index: np.ndarray,
        threshold_array: np.ndarray,
    ):
        """Percentage of days when daily minimum temperature > 90th
        percentile (TN90p).
        """
        exceed_mask = tasmin_data > threshold_array
        n_groups = int(group_index.max()) + 1
        exceed_count = self._aggregate_by_group(
            exceed_mask.astype(np.float32), group_index, np.sum
        )
        days_per_group = np.array(
            [np.sum(group_index == i) for i in range(n_groups)],
            dtype=np.float32,
        )
        days_per_group = days_per_group.reshape(
            (n_groups,) + (1,) * (exceed_mask.ndim - 1)
        )
        tn90p = 100.0 * exceed_count / days_per_group
        logger.debug(f"Computed TN90p with shape {tn90p.shape}")
        return tn90p

    @check_supported_compute_frequencies
    def tx10p(
        self,
        compute_fq: str,
        tasmax_data: np.ndarray,
        group_index: np.ndarray,
        threshold_array: np.ndarray,
    ):
        """Percentage of days when daily maximum temperature < 10th
        percentile (TX10p).
        """
        exceed_mask = tasmax_data < threshold_array
        n_groups = int(group_index.max()) + 1
        exceed_count = self._aggregate_by_group(
            exceed_mask.astype(np.float32), group_index, np.sum
        )
        days_per_group = np.array(
            [np.sum(group_index == i) for i in range(n_groups)],
            dtype=np.float32,
        )
        days_per_group = days_per_group.reshape(
            (n_groups,) + (1,) * (exceed_mask.ndim - 1)
        )
        tx10p = 100.0 * exceed_count / days_per_group
        logger.debug(f"Computed TX10p with shape {tx10p.shape}")
        return tx10p

    @check_supported_compute_frequencies
    def tx90p(
        self,
        compute_fq: str,
        tasmax_data: np.ndarray,
        group_index: np.ndarray,
        threshold_array: np.ndarray,
    ):
        """Percentage of days when daily maximum temperature > 90th
        percentile (TX90p).
        """
        exceed_mask = tasmax_data > threshold_array
        n_groups = int(group_index.max()) + 1
        exceed_count = self._aggregate_by_group(
            exceed_mask.astype(np.float32), group_index, np.sum
        )
        days_per_group = np.array(
            [np.sum(group_index == i) for i in range(n_groups)],
            dtype=np.float32,
        )
        days_per_group = days_per_group.reshape(
            (n_groups,) + (1,) * (exceed_mask.ndim - 1)
        )
        tx90p = 100.0 * exceed_count / days_per_group
        logger.debug(f"Computed TX90p with shape {tx90p.shape}")
        return tx90p

    @check_supported_compute_frequencies
    def wsdi(
        self,
        compute_fq: str,
        tasmax_data: np.ndarray,
        group_index: np.ndarray,
        threshold_array: np.ndarray,
        spells_can_span_groups: bool,
    ):
        """Warm spell duration index (WSDI).

        Annual count of days in spells of >= 6 consecutive days
        where TX > 90th-percentile threshold.
        """
        exceed_mask = tasmax_data > threshold_array
        wsdi = self._sum_spell_days_by_group(
            exceed_mask, group_index, spells_can_span_groups, 6
        )
        logger.debug(f"Computed WSDI with shape {wsdi.shape}")
        return wsdi.astype(np.float32)

    @check_supported_compute_frequencies
    def csdi(
        self,
        compute_fq: str,
        tasmin_data: np.ndarray,
        group_index: np.ndarray,
        threshold_array: np.ndarray,
        spells_can_span_groups: bool,
    ):
        """Cold spell duration index (CSDI).

        Annual count of days in spells of >= 6 consecutive days
        where TN < 10th-percentile threshold.
        """
        exceed_mask = tasmin_data < threshold_array
        csdi = self._sum_spell_days_by_group(
            exceed_mask, group_index, spells_can_span_groups, 6
        )
        logger.debug(f"Computed CSDI with shape {csdi.shape}")
        return csdi.astype(np.float32)

    # ================================================================ #
    # === Precipitation Indices ====================================== #
    # ================================================================ #
    # These are impact indices using precipitation data directly or
    # applying quantile thresholds estimated from daily data.

    @check_supported_compute_frequencies
    def cdd(
        self,
        compute_fq: str,
        pr_data: np.ndarray,
        group_index: np.ndarray,
        fixed_threshold: float,
        spells_can_span_groups: bool,
        mask: np.ndarray | None = None,
    ):
        """
        Consecutive dry days (cddETCCDI) within period.

        Let RRij be the daily precipitation amount on day i in period j.
        Count the largest number of consecutive days where RRij < 1mm (or
        1/86400 kg m-2) within period j.
        """
        # Handle NaN values - exclude from consecutive counting
        valid_data = ~np.isnan(pr_data)
        is_dry = (pr_data < fixed_threshold) & valid_data

        max_cdd, has_spell_end = self._max_spell_length_by_group(
            is_dry,
            group_index=group_index,
            spells_can_span_groups=spells_can_span_groups,
        )

        result = max_cdd.astype(np.float32, copy=False)
        if spells_can_span_groups:
            all_dry_in_group = self._aggregate_by_group(
                is_dry, group_index, np.all
            )
            result = np.where(
                all_dry_in_group & ~has_spell_end, np.nan, result
            )

        # Apply data quality mask
        if mask is not None:
            result = result * mask
            result[mask == 0] = np.nan  # Explicitly set to NA for quality mask

        logger.debug(f"Computed CDD with shape {result.shape}")
        return result

    @check_supported_compute_frequencies
    def cwd(
        self,
        compute_fq: str,
        pr_data: np.ndarray,
        group_index: np.ndarray,
        fixed_threshold: float,
        spells_can_span_groups: bool,
    ):
        """
        Consecutive wet days (cwdETCCDI).

        Let RRij be the daily precipitation amount on day i in period j.
        Count the largest number of consecutive days where RRij >= 1mm (or
        1/86400 kg m-2) within period j.
        """

        # indicate which days are wet
        is_wet = (pr_data >= fixed_threshold) & ~np.isnan(pr_data)

        max_cwd, has_spell_end = self._max_spell_length_by_group(
            is_wet,
            group_index=group_index,
            spells_can_span_groups=spells_can_span_groups,
        )

        result = max_cwd.astype(np.float32, copy=False)
        if spells_can_span_groups:
            all_wet_in_group = self._aggregate_by_group(
                is_wet, group_index, np.all
            )
            result = np.where(
                all_wet_in_group & ~has_spell_end, np.nan, result
            )

        logger.debug(f"Computed CWD with shape {result.shape}")

        return result

    @check_supported_compute_frequencies
    def rxnday(
        self,
        compute_fq: str,
        pr_data: np.ndarray,
        group_index: np.ndarray,
        threshold: int,
    ):
        """
        Maximum n-day precipitation over period.
        Let RR_kj be the precipitation amount for n-day period ending at day
        k in period j. Then,
            RXnday_j = max(RR_kj) for all k in period j

        Parameters
        ----------
        n_days : int
            Number of days over which to compute maximum precipitation sum.
        """
        # we have to convolve with a window of 5 days to get the rolling sums
        window_size = threshold
        if window_size < 1:
            err_msg = f"Invalid window_size {window_size}, must be >= 1"
            logger.error(err_msg, stack_info=True)
            raise ValueError(err_msg)
        elif window_size == 1:
            # rx1day is just the maximum daily precipitation
            rxnday = self._aggregate_by_group(pr_data, group_index, np.max)
        else:
            if pr_data.shape[0] < window_size:
                err_msg = (
                    f"Insufficient time steps ({pr_data.shape[0]}) "
                    f"for computing rx5day requiring at least {window_size}"
                )
                logger.error(err_msg, stack_info=True)
                raise ValueError(err_msg)

            # Rolling n-day sum over the time dimension (axis 0), window
            # ending at day k: sum of the n shifted slices
            #   RR_k = p[k-n+1] + ... + p[k].
            n_windows = pr_data.shape[0] - window_size + 1
            rolling_sum = pr_data[0:n_windows].copy()
            for shift in range(1, window_size):
                rolling_sum += pr_data[shift : shift + n_windows]

            # the shape of rolling_sum is (time - window_size + 1, lat, lon)
            # therefor we need to adjust group_index accordingly by
            # shifing it by window_size - 1
            adjusted_group_index = group_index[window_size - 1 :]

            # find group-wise maximum of the rolling sum result
            rxnday = self._aggregate_by_group(
                rolling_sum, adjusted_group_index, np.max
            )

        logger.debug(
            "Computed rx%sday with shape %s", window_size, rxnday.shape
        )

        return rxnday

    @check_supported_compute_frequencies
    def rx1day(
        self,
        compute_fq: str,
        pr_data: np.ndarray,
        group_index: np.ndarray,
        fixed_threshold: None = None,  # not used
    ):
        """
        Maximum 1-day precipitation over period
        """

        rx1day = self.rxnday(
            compute_fq=compute_fq,
            pr_data=pr_data,
            group_index=group_index,
            threshold=1,
        )

        return rx1day

    @check_supported_compute_frequencies
    def rx5day(
        self,
        compute_fq: str,
        pr_data: np.ndarray,
        group_index: np.ndarray,
        fixed_threshold: None = None,  # not used
    ):
        """Maximum 5-day precipitation over period

        Let RR_kj be the precipitation amount for 5-day period ending at day
        k in period j. Then,
            RX5day_j = max(RR_kj) for all k in period j
        """
        rx5day = self.rxnday(
            compute_fq=compute_fq,
            pr_data=pr_data,
            group_index=group_index,
            threshold=5,
        )

        return rx5day

    @check_supported_compute_frequencies
    def sdii(
        self,
        compute_fq: str,
        pr_data: np.ndarray,
        group_index: np.ndarray,
        fixed_threshold: float,
    ):
        """
        Simple daily intensity index (SDII): total precipitation on wet days
        divided by number of wet days. A wet day is defined as a day with
        precipitation >= 1 mm or 1/86400 kg m-2.

        Parameters
        ----------
        threshold : float
            Precipitation threshold to define a wet day.
        """

        wet_days = pr_data >= fixed_threshold
        total_precip = self._aggregate_by_group(
            pr_data * wet_days, group_index, np.sum
        )
        num_wet_days = self._aggregate_by_group(
            wet_days.astype(int), group_index, np.sum
        )

        # 0 where there are no wet days; divide only where there are some
        # (np.where would evaluate the division everywhere and warn)
        sdii = np.divide(
            total_precip,
            num_wet_days,
            out=np.zeros(np.shape(total_precip), dtype=np.result_type(total_precip, np.float32)),
            where=num_wet_days > 0,
        )
        logger.debug(f"Computed SDII with shape {sdii.shape}")

        return sdii

    @check_supported_compute_frequencies
    def rnnmm(
        self,
        compute_fq: str,
        pr_data: np.ndarray,
        group_index: np.ndarray,
        threshold: float,
    ):
        """
        Number of days with precipitation >= threshold (e.g., 1 mm).
        """

        wet_days = pr_data >= threshold
        rnnmm = self._aggregate_by_group(
            wet_days.astype(int), group_index, np.sum
        )
        logger.debug(f"Computed R{threshold}mm with shape {rnnmm.shape}")

        return rnnmm

    @check_supported_compute_frequencies
    def r1mm(
        self,
        compute_fq: str,
        pr_data: np.ndarray,
        group_index: np.ndarray,
        fixed_threshold: float,
    ):
        """
        Annual total wet-day precipitation (sum of daily precipitation on days
        with precipitation >= 1 mm or 1/86400 kg m-2).
        """
        r1mm = self.rnnmm(
            compute_fq=compute_fq,
            pr_data=pr_data,
            threshold=fixed_threshold,
            group_index=group_index,
        )

        return r1mm

    @check_supported_compute_frequencies
    def r10mm(
        self,
        compute_fq: str,
        pr_data: np.ndarray,
        group_index: np.ndarray,
        fixed_threshold: float,
    ):
        """
        Annual total precipitation on days with precipitation >= 10 mm
        or 10/86400 kg m-2.
        """
        r10mm = self.rnnmm(
            compute_fq=compute_fq,
            pr_data=pr_data,
            threshold=fixed_threshold,
            group_index=group_index,
        )

        return r10mm

    @check_supported_compute_frequencies
    def r20mm(
        self,
        compute_fq: str,
        pr_data: np.ndarray,
        group_index: np.ndarray,
        fixed_threshold: float,
    ):
        """
        Annual total precipitation on days with precipitation >= 20 mm
        or 20/86400 kg m-2.
        """
        r20mm = self.rnnmm(
            compute_fq=compute_fq,
            pr_data=pr_data,
            threshold=fixed_threshold,
            group_index=group_index,
        )

        return r20mm

    @check_supported_compute_frequencies
    def prcptot(
        self,
        compute_fq: str,
        pr_data: np.ndarray,
        group_index: np.ndarray,
        fixed_threshold: float,
    ):
        """
        Annual sum of precipitation on days with precipitation >= 1 mm (or
        1/86400 kg m-2).
        """
        wet_days = pr_data >= fixed_threshold
        prcptot = self._aggregate_by_group(
            pr_data * wet_days, group_index, np.sum
        )
        logger.debug(f"Computed PRCPTOT with shape {prcptot.shape}")

        return prcptot

    @check_supported_compute_frequencies
    def r95p(
        self,
        compute_fq: str,
        pr_data: np.ndarray,
        group_index: np.ndarray,
        threshold_array: np.ndarray,
    ):
        """Sum of precipitation on very wet days (R95p).

        Total precipitation on days with daily precipitation > 95th percentile.
        """
        # Identify days exceeding threshold
        # (threshold_array is (lat, lon), broadcasts)
        exceed_mask = pr_data > threshold_array

        # Sum precipitation on wet days
        r95p = self._aggregate_by_group(
            pr_data * exceed_mask, group_index, np.sum
        )

        logger.debug(f"Computed R95p with shape {r95p.shape}")
        return r95p

    @check_supported_compute_frequencies
    def r99p(
        self,
        compute_fq: str,
        pr_data: np.ndarray,
        group_index: np.ndarray,
        threshold_array: np.ndarray,
    ):
        """Sum of precipitation on extremely wet days (R99p).

        Total precipitation on days with daily precipitation > 99th percentile.
        """
        # Identify days exceeding threshold
        # (threshold_array is (lat, lon), broadcasts)
        exceed_mask = pr_data > threshold_array

        # Sum precipitation on wet days
        r99p = self._aggregate_by_group(
            pr_data * exceed_mask, group_index, np.sum
        )

        logger.debug(f"Computed R99p with shape {r99p.shape}")
        return r99p

    @check_supported_compute_frequencies
    def r95p_tot(
        self,
        compute_fq: str,
        pr_data: np.ndarray,
        group_index: np.ndarray,
        threshold_array: np.ndarray,
        fixed_threshold: float,
    ):
        """Percentage contribution of very wet days to total
        precipitation on wet days(R95pTOT).

        Contribution: 100 × (R95p / PRCPTOT)

        Parameters
        ----------
        threshold_array : np.ndarray
            Pre-computed 95th percentile threshold from QuantileThresholdIndex.
        """
        # Compute R95p (
        #   sum on wet days;
        #   threshold_array is (lat, lon), broadcasts
        # )
        exceed_mask = pr_data > threshold_array
        r95p = self._aggregate_by_group(
            pr_data * exceed_mask, group_index, np.sum
        )

        # Compute PRCPTOT (total precipitation on wet days, >= 1mm)
        wet_mask = pr_data >= fixed_threshold
        prcptot = self._aggregate_by_group(
            pr_data * wet_mask, group_index, np.sum
        )

        # Avoid division by zero
        r95p_tot = np.full(prcptot.shape, np.nan, dtype=float)
        np.divide(
            100.0 * r95p,
            prcptot,
            out=r95p_tot,
            where=prcptot > 0,
        )

        logger.debug(f"Computed R95pTOT with shape {r95p_tot.shape}")
        return r95p_tot

    @check_supported_compute_frequencies
    def r99p_tot(
        self,
        compute_fq: str,
        pr_data: np.ndarray,
        group_index: np.ndarray,
        threshold_array: np.ndarray,
        fixed_threshold: float,
    ):
        """Percentage contribution of extremely wet days to total
        precipitation on wet days (R99pTOT).

        Contribution: 100 × (R99p / PRCPTOT)

        Parameters
        ----------
        threshold_array : np.ndarray
            Pre-computed 99th percentile threshold from QuantileThresholdIndex.
        """
        # Compute R99p (
        #   sum on wet days;
        #   threshold_array is (lat, lon), broadcasts
        # )
        exceed_mask = pr_data > threshold_array
        r99p = self._aggregate_by_group(
            pr_data * exceed_mask, group_index, np.sum
        )

        # Compute PRCPTOT (total precipitation on wet days, >= 1mm)
        wet_mask = pr_data >= fixed_threshold
        prcptot = self._aggregate_by_group(
            pr_data * wet_mask, group_index, np.sum
        )

        # Avoid division by zero
        r99p_tot = np.full(prcptot.shape, np.nan, dtype=float)
        np.divide(
            100.0 * r99p,
            prcptot,
            out=r99p_tot,
            where=prcptot > 0,
        )

        logger.debug(f"Computed R99pTOT with shape {r99p_tot.shape}")
        return r99p_tot

import numpy as np

from pyClimExtremes.logging.setup_logging import get_logger

logger = get_logger(__name__)


INPUT_VAR_ALIASES = {
    "tasmax": ["tasmax", "tx"],
    "tasmin": ["tasmin", "tn"],
    "pr": ["pr", "precip", "prcp", "prect"],
    "tas": ["tas", "tavg"],
}


def input_var_str_normalize(name: str) -> str:
    """Normalize input variable names to their canonical IDs.

    Maps aliases (e.g., 'tx' -> 'tasmax') using INPUT_VAR_ALIASES.
    Returns the canonical variable name if found; otherwise returns
    the original name unchanged.
    """
    if not isinstance(name, str):
        return name
    lower = name.strip().lower()
    for canonical, aliases in INPUT_VAR_ALIASES.items():
        if lower in [alias.lower() for alias in aliases]:
            return canonical
    return name


INDEX_REGISTRY = {}
TEMPERATURE_INDEX_REGISTRY, PRECIPITATION_INDEX_REGISTRY = {}, {}
QUANTILE_REGISTRY = {}
TEMPERATURE_QUANTILE_REGISTRY, PRECIPITATION_QUANTILE_REGISTRY = {}, {}
# Impact indices split by whether they use a quantile-threshold
QUANTILE_THRESHOLD_INDEX_REGISTRY = {}
NON_QUANTILE_THRESHOLD_INDEX_REGISTRY = {}


def register_index(cls):
    """Developers' decorator to add the index class to the global registry.
    Should be applied to all index classes that should be computable
    for users.
    """
    if cls.index_id is None:
        raise ValueError(f"{cls.__name__} must define index_id.")

    if cls.index_type.endswith("quantile"):
        is_generic_template = getattr(cls, "is_generic_template", False)
        has_valid_quantile = (
            hasattr(cls, "quantile")
            and cls.quantile is not None
            and not getattr(np, "isnan", lambda x: False)(cls.quantile)
        )
        if not has_valid_quantile and not is_generic_template:
            err_msg = (
                f"{cls.__name__} has index_type '{cls.index_type}' but does "
                "does not define a valid 'quantile' attribute. "
                "Quantile indices must have a 'quantile' attribute defined "
                "as a float between 0 and 1."
            )
            logger.error(err_msg)
            raise ValueError(err_msg)
        QUANTILE_REGISTRY[cls.index_id] = cls
        register_msg = f"Registered quantile '{cls.index_id}'"
    else:
        INDEX_REGISTRY[cls.index_id] = cls
        # Split impact indices by whether they use a quantile-based threshold
        if hasattr(cls, "quantile_threshold_index_id"):
            QUANTILE_THRESHOLD_INDEX_REGISTRY[cls.index_id] = cls
        else:
            NON_QUANTILE_THRESHOLD_INDEX_REGISTRY[cls.index_id] = cls
        register_msg = f"Registered impact index '{cls.index_id}'"

    unrecognized_type = False
    if cls.index_type == "temperature":
        TEMPERATURE_INDEX_REGISTRY[cls.index_id] = cls
    elif cls.index_type == "precipitation":
        PRECIPITATION_INDEX_REGISTRY[cls.index_id] = cls
    elif cls.index_type == "temperature_quantile":
        TEMPERATURE_QUANTILE_REGISTRY[cls.index_id] = cls
    elif cls.index_type == "precipitation_quantile":
        PRECIPITATION_QUANTILE_REGISTRY[cls.index_id] = cls
    else:
        unrecognized_type = True
        logger.warning(
            "Index '%s' has unrecognized index_type '%s'. "
            "It will not be added to specific type registries.",
            cls.index_id,
            cls.index_type,
        )
    if not unrecognized_type:
        logger.debug(
            register_msg + " of type '%s' with ID '%s'.",
            cls.index_type,
            cls.index_id,
        )
    return cls


def get_creatable_indices(
    subset: str = "all", print_msg: bool = False, log_msg: bool = False
) -> dict:
    """Return a dictionary of creatable index IDs to their long names.

    Parameters
    ----------
    subset : str, optional
        If 'all', return all creatable indices.
        If 'temperature', return only temperature indices.
        If 'precipitation', return only precipitation indices.
        by default "all"
    print_msg : bool, optional
        If True, print the available indices, by default False.
    log_msg : bool, optional
        If True, log the available indices, by default False.
    """
    if subset == "temperature":
        registry = TEMPERATURE_INDEX_REGISTRY
    elif subset == "precipitation":
        registry = PRECIPITATION_INDEX_REGISTRY
    elif subset == "quantile":
        registry = QUANTILE_THRESHOLD_INDEX_REGISTRY
    elif subset == "non-quantile":
        registry = NON_QUANTILE_THRESHOLD_INDEX_REGISTRY
    else:
        registry = INDEX_REGISTRY
    if print_msg or log_msg:
        logg_msg = (
            "Available creatable indices:\n"
            if subset == "all"
            else f"Available creatable {subset} indices:\n"
        )

        # Collect indices that require custom threshold
        requires_threshold = []

        for idx_id, cls in registry.items():
            long_name = cls.index_long_name
            # Check if this index requires a custom threshold
            if (
                hasattr(cls, "default_threshold")
                and cls.default_threshold is None
            ):
                logg_msg += f" - {idx_id}: {long_name} *,\n"
                requires_threshold.append(idx_id)
            else:
                logg_msg += f" - {idx_id}: {long_name},\n"

        # Add note if any indices require threshold
        if requires_threshold:
            logg_msg += (
                "\n* custom threshold X must be provided. "
                "Provide through kwargs = {'threshold': {index_ID: X}}.\n"
            )

        if print_msg:
            print(logg_msg)
        if log_msg:
            logger.info(logg_msg)

    return {idx_id: cls.index_long_name for idx_id, cls in registry.items()}


def get_creatable_quantiles(
    subset: str = "all", print_msg: bool = False, log_msg: bool = False
) -> dict:
    """Return a dictionary of creatable quantile index IDs to their long names.

    Parameters
    ----------
    subset : str, optional
        If 'all', return all creatable quantiles.
        If 'temperature', return only temperature quantiles.
        If 'precipitation', return only precipitation quantiles.
        by default "all"
    print_msg : bool, optional
        If True, print the available quantiles, by default False.
    log_msg : bool, optional
        If True, log the available quantiles, by default False.
    """
    if subset == "temperature":
        registry = TEMPERATURE_QUANTILE_REGISTRY
    elif subset == "precipitation":
        registry = PRECIPITATION_QUANTILE_REGISTRY
    else:
        registry = QUANTILE_REGISTRY
    creatable_registry = {
        idx_id: cls
        for idx_id, cls in registry.items()
        if getattr(cls, "is_generic_template", False)
    }
    if not creatable_registry:
        creatable_registry = registry
    if print_msg or log_msg:
        logg_msg = (
            "Available creatable quantiles:\n"
            if subset == "all"
            else f"Available creatable {subset} quantiles:\n"
        )

        requires_quantile = []

        for idx_id, cls in creatable_registry.items():
            long_name = cls.index_long_name
            if getattr(cls, "is_generic_template", False):
                logg_msg += f" - {idx_id}: {long_name} *,\n"
                requires_quantile.append(idx_id)
            else:
                logg_msg += f" - {idx_id}: {long_name},\n"

        if requires_quantile:
            logg_msg += (
                "\n* custom quantile values must be provided through "
                "compute_thresholds(quantiles={index_id: [q1, q2, ...]}).\n"
            )

        if print_msg:
            print(logg_msg)
        if log_msg:
            logger.info(logg_msg)

    return {
        idx_id: cls.index_long_name
        for idx_id, cls in creatable_registry.items()
    }


def resolve_indices(
    indices: str | list[str], impact_or_quantile: str = "impact"
):
    """Check and resolve the list of indices to compute.

    Parameters
    ----------
    indices : str | list[str]
        Which indices to request. 'all' for all creatable indices, else
        provide a single index ID or a list of index IDs.

    Raises
    ------
    ValueError
        If any requested index ID is not creatable / defined yet in the
        registry.
    """
    if impact_or_quantile not in ["impact", "quantile"]:
        err_msg = (
            f"Invalid value for impact_or_quantile: '{impact_or_quantile}'. "
            "Expected 'impact' or 'quantile'."
        )
        logger.error(err_msg)
        raise ValueError(err_msg)

    if impact_or_quantile == "impact":
        registry = INDEX_REGISTRY
        temp_registry = TEMPERATURE_INDEX_REGISTRY
        precip_registry = PRECIPITATION_INDEX_REGISTRY
    else:
        registry = QUANTILE_REGISTRY
        temp_registry = TEMPERATURE_QUANTILE_REGISTRY
        precip_registry = PRECIPITATION_QUANTILE_REGISTRY

    creatable_indices = sorted(list(registry.keys()))
    if indices == "all":
        index_list = list(registry.values())
    elif indices == "temperature":
        index_list = list(temp_registry.values())
    elif indices == "precipitation":
        index_list = list(precip_registry.values())
    elif indices == "quantile" and impact_or_quantile == "impact":
        index_list = list(QUANTILE_THRESHOLD_INDEX_REGISTRY.values())
    elif indices == "non-quantile" and impact_or_quantile == "impact":
        index_list = list(NON_QUANTILE_THRESHOLD_INDEX_REGISTRY.values())
    else:
        index_list = []
        if not isinstance(indices, list):
            indices = [indices]
        for index_id in indices:
            if index_id not in creatable_indices:
                available_list = [f"{idx_id}" for idx_id in creatable_indices]
                err_msg = (
                    f"Index '{index_id}' is not among the creatable indices.\n"
                    f"Available index IDs are:\n"
                    + "\n".join([f"  • {item}" for item in available_list])
                )
                logger.error(err_msg)
                raise ValueError(err_msg)
            index_list.append(registry[index_id])
    logger.debug(f"Resolved indices to compute: {index_list}")
    return index_list


# =========================================================================== #
# === Frequency registry ==================================================== #
# =========================================================================== #
ALL_FREQUENCIES = {}
UMBRELLA_FREQUENCIES = {}
SEASON_FREQUENCIES = {}
MONTH_FREQUENCIES = {}
SEASON_COMPONENTS = ("djf", "mam", "jja", "son")


def register_compute_frequency(cls):
    """Register a new compute frequency in the global registry.

    Parameters
    ----------
    frequency : CustomComputeFrequency
        The compute frequency to register.

    Raises
    ------
    ValueError
        If the frequency name is already registered.
    """
    if not hasattr(cls, "name"):
        raise ValueError(f"{cls.__name__} must define a 'name' attribute.")
    if (
        cls.name in UMBRELLA_FREQUENCIES
        or cls.name in SEASON_FREQUENCIES
        or cls.name in MONTH_FREQUENCIES
    ):
        raise ValueError(f"Frequency '{cls.name}' is already registered.")
    ALL_FREQUENCIES[cls.name] = cls
    if cls.fq_type == "umbrella":
        UMBRELLA_FREQUENCIES[cls.name] = cls
    elif cls.fq_type == "season":
        SEASON_FREQUENCIES[cls.name] = cls
    elif cls.fq_type == "month":
        MONTH_FREQUENCIES[cls.name] = cls
    else:
        raise ValueError(
            f"Invalid fq type '{cls.fq_type}' for fq '{cls.name}'."
        )

    return cls


def get_frequency_definition(compute_fq: str):
    try:
        return ALL_FREQUENCIES[compute_fq]
    except KeyError as exc:
        err_msg = (
            f"Unsupported compute_fq '{compute_fq}', expected one of: "
            f"{', '.join(sorted(ALL_FREQUENCIES))}"
        )
        logger.error(err_msg, stack_info=True)
        raise ValueError(err_msg) from exc


def resolve_frequencies(
    frequencies: str | list[str],
) -> list[str]:
    """Check and resolve the list of frequencies to compute.

    Parameters
    ----------
    frequencies : str | list[str]
        Which frequencies to request. 'all' for all supported frequencies,
        else provide a single frequency or a list of frequencies.

    Raises
    ------
    ValueError
        If any requested frequency is not supported.
    """
    supported_frequencies = list(ALL_FREQUENCIES.keys())
    mon_in_frequencies = (
        "mon" in frequencies
        if isinstance(frequencies, list)
        else frequencies == "mon"
    )
    season_in_frequencies = (
        "season" in frequencies
        if isinstance(frequencies, list)
        else frequencies == "season"
    )
    if frequencies == "all" or (
        isinstance(frequencies, list) and "all" in frequencies
    ):
        frequency_list = [
            fq for fq in UMBRELLA_FREQUENCIES if fq != "season"
        ] + list(SEASON_COMPONENTS)
    else:
        frequency_list = []
        if not isinstance(frequencies, list):
            frequencies = [frequencies]

        if mon_in_frequencies:
            # If "mon" is requested, remove individual months if present
            frequencies = [
                fq for fq in frequencies if fq not in MONTH_FREQUENCIES
            ]
        if season_in_frequencies:
            # The seasonal umbrella expands to its four components.
            frequencies = [
                fq
                for fq in frequencies
                if fq != "season" and fq not in SEASON_FREQUENCIES
            ]
            frequencies.extend(SEASON_COMPONENTS)

        for fq in frequencies:
            if fq not in supported_frequencies:
                err_msg = (
                    f"Frequency '{fq}' is not supported."
                    " Supported frequencies are:"
                )
                for freq in supported_frequencies:
                    err_msg += (
                        f"\n  • {freq}: "
                        f"{get_frequency_definition(freq).description}"
                    )
                logger.error(err_msg)
                raise ValueError(err_msg)

            frequency_list.append(fq)
    logger.debug(f"Resolved frequencies to compute: {frequency_list}")
    return frequency_list


def frequency_supported_by_index(
    fq: str, index_frequencies: list[str]
) -> bool:
    """Check whether an index supports a requested frequency.

    An index that declares the "mon" umbrella frequency implicitly supports
    every individual month (e.g. "feb"), even if not listed explicitly.
    """
    if fq in index_frequencies:
        return True
    if fq in MONTH_FREQUENCIES and "mon" in index_frequencies:
        return True
    if fq in SEASON_FREQUENCIES and "season" in index_frequencies:
        return True
    return False


def supported_frequencies_for_index(index_frequencies: list[str]) -> list[str]:
    """Returns a list of frequencies that the index supports, including any
    umbrella frequencies that imply support for additional frequencies. E.g.,
    if an index supports "mon", it implicitly supports all individual months.
    """
    supported = list(index_frequencies)
    if "mon" in index_frequencies:
        supported.extend(fq for fq in MONTH_FREQUENCIES if fq not in supported)
    if "season" in index_frequencies:
        supported.extend(fq for fq in SEASON_COMPONENTS if fq not in supported)
    return supported

from dataclasses import dataclass

from pyClimExtremes.indices.registry import register_compute_frequency


@dataclass
class CustomComputeFrequency:
    """Flexible compute frequency definition."""

    name: str  # e.g., "jja", "djf"
    fq_type: str  # e.g., "season", "month", "umbrella"
    months: list[int]  # e.g., [6, 7, 8] or [12, 1, 2]
    year_offset: int = 0  # For seasons spanning year boundary
    description: str | None = None  # Optional description of the frequency

    @classmethod
    def group_key_factory(cls):
        """Return a callable that constructs grouping keys."""
        raise NotImplementedError(
            f"Frequency '{cls.name}' does not define a group key factory."
        )

    def contains_month(self, month: int) -> bool:
        return month in self.months

    def get_season_id(self, month: int) -> int | None:
        """Return season id if month is in this season, else None"""
        if self.contains_month(month):
            return 0  # All months map to the same season
        return None


# === Umbrella frequencies ===


@register_compute_frequency
class mon(CustomComputeFrequency):
    """Monthly frequency (all months)"""

    name = "mon"
    fq_type = "umbrella"
    months = list(range(1, 13))
    description = "Monthly frequency (all months)"

    @classmethod
    def group_key_factory(cls):
        return lambda years, months: years * 12 + (months - 1)


def year_group_key_factory(years, months):
    """Group key factory for yearly frequency."""
    return years


@register_compute_frequency
class yr(CustomComputeFrequency):
    """Yearly frequency (all months aggregated to a single year)"""

    name = "yr"
    fq_type = "umbrella"
    months = list(range(1, 13))
    description = "Yearly frequency (all months aggregated to a single year)"

    @classmethod
    def group_key_factory(cls):
        return year_group_key_factory


@register_compute_frequency
class season(CustomComputeFrequency):
    """Seasonal frequency (standard seasons: DJF, MAM, JJA, SON)"""

    name = "season"
    fq_type = "umbrella"
    months = list(range(1, 13))
    description = "Seasonal frequency (standard seasons: DJF, MAM, JJA, SON)"


# === Specific seasonal and monthly frequencies ===
@register_compute_frequency
class djf(CustomComputeFrequency):
    """Winter season (December, January, February)"""

    name = "djf"
    fq_type = "season"
    months = [12, 1, 2]
    year_offset = 1
    description = "Winter season (December, January, February)"

    @classmethod
    def group_key_factory(cls):
        """Return a callable that constructs grouping keys for DJF."""

        def group_key(years, months):
            # Label DJF by the year containing January and February.
            adjusted_years = years + (months == 12) * cls.year_offset
            return adjusted_years

        return group_key


@register_compute_frequency
class mam(CustomComputeFrequency):
    """Spring season (March, April, May)"""

    name = "mam"
    fq_type = "season"
    months = [3, 4, 5]
    description = "Spring season (March, April, May)"

    @classmethod
    def group_key_factory(cls):
        return year_group_key_factory


@register_compute_frequency
class jja(CustomComputeFrequency):
    """Summer season (June, July, August)"""

    name = "jja"
    fq_type = "season"
    months = [6, 7, 8]
    description = "Summer season (June, July, August)"

    @classmethod
    def group_key_factory(cls):
        return year_group_key_factory


@register_compute_frequency
class son(CustomComputeFrequency):
    """Autumn season (September, October, November)"""

    name = "son"
    fq_type = "season"
    months = [9, 10, 11]
    description = "Autumn season (September, October, November)"

    @classmethod
    def group_key_factory(cls):
        return year_group_key_factory


def individual_month_group_key_factory(years, months, offset):
    """Group key factory for individual months."""
    return years * 12 + (offset)


class IndividualMonthFrequency(CustomComputeFrequency):
    """Base class for individual month frequencies."""

    fq_type = "month"

    @classmethod
    def group_key_factory(cls):
        return lambda years, months: individual_month_group_key_factory(
            years, months, cls.months[0] - 1
        )


@register_compute_frequency
class jan(IndividualMonthFrequency):
    """January month"""

    name = "jan"
    months = [1]
    description = "January month"


@register_compute_frequency
class feb(IndividualMonthFrequency):
    """February month"""

    name = "feb"
    months = [2]
    description = "February month"


@register_compute_frequency
class mar(IndividualMonthFrequency):
    """March month"""

    name = "mar"
    months = [3]
    description = "March month"


@register_compute_frequency
class apr(IndividualMonthFrequency):
    """April month"""

    name = "apr"
    months = [4]
    description = "April month"


@register_compute_frequency
class may(IndividualMonthFrequency):
    """May month"""

    name = "may"
    months = [5]
    description = "May month"


@register_compute_frequency
class jun(IndividualMonthFrequency):
    """June month"""

    name = "jun"
    months = [6]
    description = "June month"


@register_compute_frequency
class jul(IndividualMonthFrequency):
    """July month"""

    name = "jul"
    months = [7]
    description = "July month"


@register_compute_frequency
class aug(IndividualMonthFrequency):
    """August month"""

    name = "aug"
    months = [8]
    description = "August month"


@register_compute_frequency
class sep(IndividualMonthFrequency):
    """September month"""

    name = "sep"
    months = [9]
    description = "September month"


@register_compute_frequency
class oct(IndividualMonthFrequency):
    """October month"""

    name = "oct"
    months = [10]
    description = "October month"


@register_compute_frequency
class nov(IndividualMonthFrequency):
    """November month"""

    name = "nov"
    months = [11]
    description = "November month"


@register_compute_frequency
class dec(IndividualMonthFrequency):
    """December month"""

    name = "dec"
    months = [12]
    description = "December month"

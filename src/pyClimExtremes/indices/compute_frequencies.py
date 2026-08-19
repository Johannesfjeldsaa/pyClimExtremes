from dataclasses import dataclass

from pyClimExtremes.indices.registry import register_compute_frequency

@dataclass
class CustomComputeFrequency:
    """Flexible compute frequency definition."""
    name: str  # e.g., "jja", "djf"
    fq_type: str  # e.g., "season", "month", "umbrella"
    months: list[int]  # e.g., [6, 7, 8] or [12, 1, 2]
    year_offset: int = 0  # For seasons spanning year boundary (e.g., DJF needs -1 for Dec)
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

@register_compute_frequency
class yr(CustomComputeFrequency):
    """Yearly frequency (all months aggregated to a single year)"""
    name = "yr"
    fq_type = "umbrella"
    months = list(range(1, 13))
    description = "Yearly frequency (all months aggregated to a single year)"

    @classmethod
    def group_key_factory(cls):
        return lambda years, months: years

class season(CustomComputeFrequency):
    """Seasonal frequency (standard seasons: DJF, MAM, JJA, SON)"""
    name = "season"
    fq_type = "umbrella"
    months = list(range(1, 13))
    description = "Seasonal frequency (standard seasons: DJF, MAM, JJA, SON)"


# === Specific seasonal and monthly frequencies ===

class djf(CustomComputeFrequency):
    """Winter season (December, January, February)"""
    name = "djf"
    fq_type = "season"
    months = [12, 1, 2]
    year_offset = -1
    description = "Winter season (December, January, February)"
class mam(CustomComputeFrequency):
    """Spring season (March, April, May)"""
    name = "mam"
    fq_type = "season"
    months = [3, 4, 5]
    description = "Spring season (March, April, May)"
class jja(CustomComputeFrequency):
    """Summer season (June, July, August)"""
    name = "jja"
    fq_type = "season"
    months = [6, 7, 8]
    description = "Summer season (June, July, August)"
class son(CustomComputeFrequency):
    """Autumn season (September, October, November)"""
    name = "son"
    fq_type = "season"
    months = [9, 10, 11]
    description = "Autumn season (September, October, November)"

class jan(CustomComputeFrequency):
    """January month"""
    name = "jan"
    fq_type = "month"
    months = [1]
    description = "January month"
class feb(CustomComputeFrequency):
    """February month"""
    name = "feb"
    fq_type = "month"
    months = [2]
    description = "February month"
class mar(CustomComputeFrequency):
    """March month"""
    name = "mar"
    fq_type = "month"
    months = [3]
    description = "March month"
class apr(CustomComputeFrequency):
    """April month"""
    name = "apr"
    fq_type = "month"
    months = [4]
    description = "April month"
class may(CustomComputeFrequency):
    """May month"""
    name = "may"
    fq_type = "month"
    months = [5]
    description = "May month"
class jun(CustomComputeFrequency):
    """June month"""
    name = "jun"
    fq_type = "month"
    months = [6]
    description = "June month"
class jul(CustomComputeFrequency):
    """July month"""
    name = "jul"
    fq_type = "month"
    months = [7]
    description = "July month"
class aug(CustomComputeFrequency):
    """August month"""
    name = "aug"
    fq_type = "month"
    months = [8]
    description = "August month"
class sep(CustomComputeFrequency):
    """September month"""
    name = "sep"
    fq_type = "month"
    months = [9]
    description = "September month"
class oct(CustomComputeFrequency):
    """October month"""
    name = "oct"
    fq_type = "month"
    months = [10]
    description = "October month"
class nov(CustomComputeFrequency):
    """November month"""
    name = "nov"
    fq_type = "month"
    months = [11]
    description = "November month"
class dec(CustomComputeFrequency):
    """December month"""
    name = "dec"
    fq_type = "month"
    months = [12]
    description = "December month"

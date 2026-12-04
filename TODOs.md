**In no particular order:**

* Code quality/Some tools to introduce:
    * consistency with amount of comments, docstrings etc
    * way more code abstraction:
        * a lot of boilerplate code that makes the code not that readable
        * more early exits rather then if statements
        * reduce deep loops etc, never nesting
    * pydantic
* Bootstrap quantiles
* more debug logging
* look for duplicate code and pull out to utils
* implement more indices
    * sector keywords
    * https://www.climdex.org/learn/indices/
    * https://climate.copernicus.eu/sectoral-specific-challenges
* document
    * document for developers
    * document usage
    * document algs
* Better metadata handling for netcdf writing
* regression tests
* Test another backend: fortran, c++
* faster io
* logo
* threshold file computation for seasons and months, not fixing `prepare_time_groupings()` to "yr"
* require consecutive days in the input: `compute_indices` assumes a daily
  series without gaps, but does not check it. Across a gap (e.g. model output
  saved only for 2015–2130 and 2151–2285):
    * rolling windows (rx5day) join days that are not consecutive;
    * GSL puts Southern-Hemisphere seasons after the gap in the wrong year
      (`year_idx = yg - first_year`, while the group index from `np.unique`
      only counts the years present);
    * spells could continue across the gap.
  Either raise on non-consecutive time steps (and on duplicated days) or split
  the series into blocks of consecutive days internally. Workaround in the
  emis_overshoot_analysis production: compute per block, then concatenate.

## Unit tests

Collect needed tests here as we go; implement them later under `tests/`,
mirroring `src/pyClimExtremes/`. Synthetic inputs (e.g. the `noleap`
calendar, where Jan 1st = day 0, Jul 1st = day 181, Dec 31st = day 364)
keep the expected values easy to derive by hand. End-to-end checks against
climdex.pcic stay in `dev/compare_canesm_homemade.qmd`.

```
src/pyClimExtremes/
├── compute_backend/
│   ├── backend_registry.py
│   ├── python_backend.py
│   └── python_backend_helper_methods.py
├── indices/
│   ├── base_index.py
│   ├── compute_frequencies.py
│   ├── precipitation_indices.py
│   ├── quantile_indices.py
│   ├── registry.py
│   ├── temperature_indices.py
│   └── units_utils.py
├── io/
│   ├── data_wrapping.py
│   ├── netcdf_write.py
│   └── save_utils.py
├── logging/
│   └── setup_logging.py
└── scripts/
    ├── compute_indices.py
    └── compute_thresholds.py
```

* `compute_backend/`
    * `backend_registry.py`
    * `python_backend.py`
        * `PythonBackend.gsl`
            * northern and southern hemisphere cells always warm: 365 for
              complete years, southern hemisphere NaN for the last
              (Jul-Dec only) season
            * southern hemisphere season crossing Jan 1st (e.g. warm from
              Oct 1st to Mar 31st) is credited to the year it starts in
            * TG = (TX + TN) / 2, e.g. TX = 10.5, TN = 0.5 gives warm days
              although TN < 5
            * series starting on Mar 1st: first northern hemisphere year
              is NaN
            * `compute_fq != "yr"` raises `ValueError`
    * `python_backend_helper_methods.py`
        * `_first_run_start`
            * run starting on the first day of the slice gives 0
            * returns the first day of the run, not the 6th
            * 5-day run is ignored; no qualifying run gives -1; empty
              slice gives -1
            * vectorised over space (different answers per cell)
        * `complete_groups`
            * full calendar years are complete
            * series from Mar 1st to Jun 30th: first and last year
              incomplete
            * 360-day calendar (December has 30 days) is complete
            * July-June groups (`first_month=7, last_month=6`)
        * `growing_season_length`
            * always warm gives 365 (start day included, not 364)
            * always cold gives 0
            * TG exactly 5 is neither warm nor cold (strict `>` / `<`)
            * start and end found: end - start (end is the first cold day)
            * no end: season runs to the last day of the group
            * cold spell shorter than 6 days does not end the season
            * warm spell starting after Jul 1st does not start a season
            * warm spell straddling Jul 1st (4 days before) does not start
              a season
            * cold spell straddling Jul 1st (3 days after) does not end
              the season
            * warm spell straddling Jan 1st (3 + 3 days) does not start a
              season in the new year (spells do not continue across groups)
            * NaN in a group gives NaN; group without the transition month
              gives NaN
        * `max_spell_length_by_group`
        * `sum_spell_days_by_group`
        * temperature quantiles (`temperature_quantiles_estimation`,
          CPU and GPU kernels, Hyndman-Fan type 8)
        * `precipitation_quantiles_estimation`
* `indices/`
    * `base_index.py`
    * `compute_frequencies.py`
    * `precipitation_indices.py`
    * `quantile_indices.py`
    * `registry.py`
    * `temperature_indices.py`
        * `GSLIndex`
            * registered; resolves from the aliases `gsl`, `GSL` and
              `gslETCCDI`
            * `required_vars == ["tasmax", "tasmin"]`, `frequencies ==
              ["yr"]`
            * `mon`/`season` requests are skipped as unsupported
    * `units_utils.py`
* `io/`
    * `data_wrapping.py`
    * `netcdf_write.py`
    * `save_utils.py`
* `logging/`
    * `setup_logging.py`
* `scripts/`
    * `compute_indices.py`
        * `_check_spell_settings_targets`
            * `spells_can_span_groups={key: True}` for GSL raises, for
              `key` in `gslETCCDI`, `gsl` and `GSL`
            * `spell_convention={"gsl": "overflow"}` raises
            * `spell_convention="overflow"` (string for all spell indices)
              is allowed when GSL is requested
            * per-index settings for another index (e.g. `cddETCCDI`) are
              allowed when GSL is requested
    * `compute_thresholds.py`

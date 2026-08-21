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
* fix GSL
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


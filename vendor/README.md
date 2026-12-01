# Vendored dependencies

`etas/` is a copy of [lmizrahi/etas](https://github.com/lmizrahi/etas) (MIT
license) at the commit pinned in `etas-lock.json`. `src.fault_forecasting`
checks the listed file hashes before it imports the package, so do not edit
these files. To change ETAS behaviour, update the pin and the hashes together.

The upstream example datasets (`etas/input_data/` and `etas/etas/oef/data/`,
about 40 MB) are not included because this project does not use them.

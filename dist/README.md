# Submission bundles

Exact bundles uploaded to (or built for) Codabench. Each was built with the starter kit's
`scripts/build.py` by `scripts/release_sanjaya.sh` and passed every local check (layout, forbidden
content, runtime-only imports, `run_local.py` on val-sample twice: accuracy 0.375, coverage 1.0,
0 invalid, identical runs). Verify with `sha256sum -c SHA256SUMS`.

| Bundle | Track | Feature path | Estimators | Leaderboard result |
|---|---|---|---|---|
| `sanjaya-small-20261020-2134UTC.zip` | Small | legacy (batched with 5 rule-based variants) | v1 (training prior) | **0.50 (7/14)**, counting Small entry |
| `sanjaya-main-20261020-2134UTC.zip` | Main | legacy | v1 | see note |
| `sanjaya-small-20261020-2147UTC.zip` | Small | legacy | v2 (balanced prior, π' = 0.5) | 0.43 (6/14) |
| `sanjaya-small-20261021-2004UTC.zip` | Small | single-pass (`features.read_state`) | v1 | no result recorded |
| `sanjaya-main-20261021-2004UTC.zip` | Main | single-pass | v1 | see note |
| `sanjaya-small-20261026-0546UTC.zip` | Small | single-pass | v2 | 0.43 (6/14) |
| `sanjaya-main-20261026-0546UTC.zip` | Main | single-pass | v2 | **0.71 (15/21)**, counting Main entry |

Note: the Main-track result at the training-prior threshold (v1 estimators) was **0.48 (10/21)**.
Both v1 Main bundles share the same estimators and give the same decision on 250 of 252 official
cases. TODO (authors): confirm which of the two v1 Main bundles was uploaded (the build log
records `sanjaya-main-20261021-2004UTC.zip` as "assumed"; the paper appendix lists
`sanjaya-main-20261020-2134UTC.zip`).

SHA-256:

| Bundle | SHA-256 |
|---|---|
| sanjaya-small-20261020-2134UTC.zip | `a964e2e1c4617a672dfbe576e8b2d55ad8a715ff62444e651c4a01094efc35a7` |
| sanjaya-main-20261020-2134UTC.zip | `73c3067916110d67eda65b41ddf81fb75e33a8f614e9d766da8c7999a334eeab` |
| sanjaya-small-20261020-2147UTC.zip | `db3770241616c9ccf22403a03f15a94cb737d0ff381b32801dad951f10ea41b1` |
| sanjaya-small-20261021-2004UTC.zip | `1a258255abf6379292eff4ee4b772ec7caf9ae81fe3e24fb489a45bcc3bdca80` |
| sanjaya-main-20261021-2004UTC.zip | `faa575d481e07b41b23adb15d207fcb708f4f008fb1cc6a72fd4801d6c283edb` |
| sanjaya-small-20261026-0546UTC.zip | `62143bd98cb015adab13844e486cb22f3bc69748fea9d4c7ac2e2e15b1f47d12` |
| sanjaya-main-20261026-0546UTC.zip | `b6390cac5e8120fba6fee626c8544ae2db413bf966d421b5588df51676e8dc03` |

`sanjaya-main-20261026-0546UTC.zip` contains exactly `solutions/sanjaya/*.py` of this release and
the joblib files of `artifacts/releases/v2-20261020-2147UTC/` (byte-identical).

# Third-party licences

Vendored external code under `third_party/` is preserved with its upstream MIT licence intact. This file records the upstream repository, licence, and pinned commit hash for each vendored component.

| Component | Upstream | Licence | Pinned commit |
|---|---|---|---|
| `third_party/trajectron_pp/` | [StanfordASL/Trajectron-plus-plus](https://github.com/StanfordASL/Trajectron-plus-plus) | MIT | `1031c7bd1a444273af378c1ec1dcca907ba59830` |
| `third_party/mtrajrec/` | [huiminren/MTrajRec](https://github.com/huiminren/MTrajRec) | MIT | `f9c1f24311d77c68b1000bc6bb62e26d09841390` |

Both upstream licences are compatible with the MIT Licence used by this repository. Full upstream licence texts are preserved at [third_party/trajectron_pp/LICENSE](../third_party/trajectron_pp/LICENSE) and [third_party/mtrajrec/LICENSE](../third_party/mtrajrec/LICENSE).

## Scope of vendoring

- **Trajectron++.** Only the `trajectron/` subpackage is vendored for the wrapper adapter integration in `src/trac/baselines/trajectron_pp_adapter.py`. Upstream experiment scripts, configs, images, and requirements files were omitted.
- **MTrajRec.** Only the recovery-decoder modules (`models/`, `utils/`, `common/`) are vendored for `src/trac/baselines/mtrajrec_adapter.py`. Upstream map-matching heads, dataset loaders, standalone training scripts, and documentation assets were omitted.

See [third_party/COMMIT_HASHES.md](../third_party/COMMIT_HASHES.md) for the pinned commit record.

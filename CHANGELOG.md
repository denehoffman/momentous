# Changelog

## Unreleased

### Features

* Add explicit `ResponseModel` coordinates for grouped accepted MC, preserving the same-truth-coordinate default. Signed accepted estimator weights work automatically; generated exposure remains nonnegative.
* Support paired truth intensity and reconstructed test coordinates, including nonsymmetric responses and truth-coordinate importance density. The reconstructed diagonal option is an approximation that requires closure validation and does not correct general angular or mass-bin migration.
* Propagate signed hypotheses through physical-event numerator influences and retain independent generated exposure uncertainty and linked fixed-size covariance. Record policies, signed accepted counts/sums, event counts, exposure, and conditioning in serializable diagnostics.

## [0.3.0](https://github.com/denehoffman/momentous/compare/v0.2.0...v0.3.0) (2026-12-14)


### ⚠ BREAKING CHANGES

* **deps:** require laddu 0.34.0

### Miscellaneous Chores

* **deps:** Require laddu 0.34.0 ([9dd8b4d](https://github.com/denehoffman/momentous/commit/9dd8b4d4a4ff1a26f325aa0f00f0a07c7f5c11c9))

## [0.2.0](https://github.com/denehoffman/momentous/compare/v0.1.2...v0.2.0) (2026-12-06)


### ⚠ BREAKING CHANGES

* momentous now requires laddu 0.31.0 or newer.

### Bug Fixes

* Support laddu 0.31 ([5736c74](https://github.com/denehoffman/momentous/commit/5736c746eedb42388a595722420811396f32c7d3))

## [0.1.2](https://github.com/denehoffman/momentous/compare/v0.1.1...v0.1.2) (2026-11-04)


### Features

* Compute required uncertainty radius for wavesets ([7dc9df0](https://github.com/denehoffman/momentous/commit/7dc9df066e322f81cd2f6f049933681f729f7c98))

## [0.1.1](https://github.com/denehoffman/momentous/compare/v0.1.0...v0.1.1) (2026-10-10)


### Features

* **extraction:** Support grouped signed MC and explicit response models ([b638d99](https://github.com/denehoffman/momentous/commit/b638d99beae1c639c54d07b68c8a747e8cc4df81))

## 0.1.0 (2026-10-09)


### ⚠ BREAKING CHANGES

* on_check callbacks now receive a CheckProgress object as their third argument.
* replace the moments import and legacy interfaces with momentous; measurements use raw Wigner-D moments and labeled covariance, and event samples take costheta and phi with explicit event grouping.

### Features

* First commit ([300c4bd](https://github.com/denehoffman/momentous/commit/300c4bddac3a551ddfb172460265d80018990a4f))
* Prepare publication and improve search results ([4085c4a](https://github.com/denehoffman/momentous/commit/4085c4a217306a47871e124cee20d2110649deab))
* Unify momentous analysis and acceptance-corrected extraction ([46e18cf](https://github.com/denehoffman/momentous/commit/46e18cf1d2445223fb7f5661a33df7cf130d2f96))


### Performance Improvements

* Speed up waveset searches and add check callbacks ([890e11c](https://github.com/denehoffman/momentous/commit/890e11cefa8fd603cbbe18d832d92b39609d5e6e))

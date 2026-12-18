## R CMD check results

0 errors | 0 warnings | 0 notes

## Notes for CRAN reviewers

* `margotrs` is a pure-R (`NeedsCompilation: no`) command-line client for the
  separately distributed pure-Rust `margot-rs` executable
  (`SystemRequirements: margot-rs command-line executable (version >= 0.10.0)`).
* All offline specification, policy, learner-library, cluster-splitting,
  baseline policy heterogeneity, and base-R plotting examples and unit tests
  run directly without requiring the `margot-rs` binary.
* Examples that invoke the external `margot-rs` executable or install a
  prebuilt binary from GitHub Releases are wrapped in `\donttest{}` and write
  only to temporary directories created with `tempfile()`.

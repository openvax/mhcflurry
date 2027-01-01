## #317 · Live remote training status and performance reporting

The MHCflurry release maintainers own this work. The goal is to inspect a running or copied
release directory from the CLI without querying a provider. Based on #316
and the 2.5.49 fix in [#671](https://github.com/openvax/mhcflurry/pull/671).
The cloud extra and launch checks must agree on runplz 5.35.1.

- [x] Trace local, SSH, Brev and cloud entry points and saved work items.
- [x] Record atomic snapshots and event history at stage and model boundaries.
- [x] Verify resume, moving throughput, failure, GPU fallback and copied reports.
- [x] Exercise the provider configuration and controller offline. Preserve
      explicit cost confirmation, resource requests and cleanup semantics.

The local CLI read a copied queue at 166/512 and the full workflow
preserved a simulated preparation exit of 17. Simulated submissions returned
readable handles for both Modal and Slurm. All 298 targeted tests and 28
doctests passed. [PR #672](https://github.com/openvax/mhcflurry/pull/672)
adds [status tests](../test/test_training_status.py) and checks progress
in the existing serial and parallel integration suites. Verify the CI
matrix on the merged #671 base before release.

## #655 · Plan the MHCflurry 2.6 retrain on Hitlist

The MHCflurry release maintainers own this work. The goal is to define when a frozen Hitlist
refresh can be compared with the 2.3.0 replay. Depends on the Hitlist
export, source rights, release archives and sample lineage.

- [x] Check the existing adapter and the issue's coverage audit.
- [x] Specify the source reconciliation ledger, paired comparisons, and
      conditions that block starting a run or replacing the default.

[PR #672](https://github.com/openvax/mhcflurry/pull/672) includes the plan.
The [comparison plan](../scripts/release/hitlist-2.6.md) separates the
schema 2 training export from the historical v11 coverage audit. The next
step is to qualify a frozen generation and recover the sampled presentation
table. No fit or model publication is part of this planning step.

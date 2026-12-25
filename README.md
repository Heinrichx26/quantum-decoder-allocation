# Deadline-Aware Refinement for Reliable Quantum Feedback

A controller needs a correct logical bit at a deadline. This repository contains software for replaying decoder workloads, the resulting timing and error tables, and the editable figures for the study. A service failure is a wrong or missing bit at the decision time.

## Check the reported results

From the repository root, use Python 3.11 with NumPy and pandas. The first command summarizes a small set of recorded counts; the second checks the reported values against the stored results. Neither command requires hardware or a decoder build.

    python src/feedback_send.py smoke
    python src/verify_tdsc.py

| Quantity | Files under `results/feedback/` | Comparison |
| --- | --- | --- |
| Feedback latency | [clocks.csv](results/feedback/load_comparison/clocks.csv) | At 11 microseconds, 18 late decodes and 196 late end-to-end responses in 1,000 nine-round trials. |
| Deadline failures | [series.csv](results/feedback/attribution/series.csv) | Replaying the same 1.6 million shots twice gave 2,410 additional failures at 33 microseconds and 3,635 fewer at 63 microseconds with local inference. |
| Resuming revisions | [paired.csv](results/feedback/reservation_series/paired.csv) and [resume.csv](results/feedback/reservation_series/resume.csv) | Compare resumption with two-request lookahead in 18 settings. |
| Message traffic | [send.csv](results/feedback/reservation_series/send.csv) | Across 1.92 million requests per policy, the message count fell from 5,760,000 to 2,074,368, including first responses. The three deadlines score the same requests. |

The [surface-code experiments](https://doi.org/10.5281/zenodo.13273331) supply the shots. The [feedback measurements](https://zenodo.org/records/15364358) supply independent hardware timing records. The scheduling results use software replay. Raw records remain with the original repositories under their respective terms. Use a separate working copy to collect new timings, since the measurement scripts write to the result directories.

## Manuscript figures

With Matplotlib installed, this command reads the stored tables and regenerates ten quantitative figures as vector PDF, editable SVG and PNG files in [figures](figures). It runs independently of the decoder.

    python src/plot_paper.py

The first figure follows a request through the worker and receiver. Edit [system_architecture.drawio](figures/system_architecture.drawio) in diagrams.net and export to SVG. Inkscape produces the PDF with selectable text and the companion PDF and LaTeX files.

## First estimates, resumption and delivery

Use Python 3.11 with NumPy, pandas, Numba and Matplotlib. The two profile sets and fitted tables are in results/feedback. All paths are relative to this repository. Run the smoke checks first. The optional priority comparison evaluates decisions at 0.1 microsecond resolution and takes longer than the other checks.

    python src/feedback_reservation.py smoke
    python src/feedback_resume.py smoke
    python src/feedback_priority.py smoke
    python src/feedback_loss.py smoke
    python src/feedback_reservation_stats.py smoke
    python src/feedback_response_cost.py smoke
    python src/feedback_send.py smoke
    python src/feedback_delivery_loss.py smoke
    python src/feedback_prefix_loss.py smoke

After checking the small runs, repeat the nine commands using series in place of smoke. The response cost analysis uses paired counts from four policies at both endpoints of the miss cost interval. It constructs simultaneous bounds for 144 contrasts and checks the unit-cost totals against the original comparison. The following command rebuilds the figure directly from the tables. It requires no decoder execution.

    python src/plot_protected_service.py

The paired, resume and priority tables distinguish mandatory first passes from freely interruptible optional work. The scheduler receives category, current age and observed disagreement. Logical labels are used for scoring. Counts and contrasts cover 18 settings. The contrast file stores control failures minus failures with resumption per 1,000 requests, with simultaneous intervals over 162 comparisons. Time costs in the replay operate on a grid of tenths of a microsecond. The erasure tables give exact loss budgets for the fixed profiles. Receipt profiles and receipts summarize the separate measured queue-admission log. If the local raw receipts from the capacity runs are present, feedback_delivery_loss.py checks all four loss masks per request. Otherwise it aggregates the supplied per-file counts and cross-checks the measured failure totals.

The histories file records counts of timely prefixes by acquisition, basis, order and deadline. A prefix of length m has code 2^m plus its version bits in increasing order of significance. Bit zero is the earliest bit. The prefix-loss check uses these histograms to verify minimum transmission under one erasure per request, including loss of the first message. It exhaustively checks histories through six versions. The saving is relative to all timely messages.

The send tables use six repetitions per policy in a separate run on the first dataset. Each configuration computes all three versions. This timing test has a different denominator from the replay of timely updates. The commands without --timing use the supplied counts. For fresh timings use the Windows decoder build and archive preparation below, including the capacity and windows libraries, then run the following commands. Hardware timings vary across runs.

    python -c "import sys; sys.path.insert(0,'src'); import build; build.blossom('feedback_send')"
    python src/feedback_send.py smoke --timing
    python src/feedback_send.py series --timing



## Waiting limits and logical output errors

The controller uses two source workers, six pending decisions and a 63-microsecond deadline. It polls for up to 0, 1, 2, 4, 8, 16, 32 or 64 extra rounds. A timeout frees the slot and counts as an erasure. Otherwise the command controls an ideal flip on an independent logical memory. The target decoder is separate. All policies share the same conditional error probabilities for a given wait and target distance.

Use Python 3.11, NumPy, pandas, SciPy, Numba, Stim 1.15.0, PyMatching 2.4.0, h5py and Matplotlib. Run the following from the repository root. The stored target and decoder profiles suffice to reproduce the tables, checks and editable plot. Both the smoke and the full statistics use the complete 195-row target table.

    python src/feedback_bounded_wait.py smoke
    python src/feedback_wait_stats.py smoke
    python src/feedback_bounded_wait.py series
    python src/feedback_wait_stats.py series
    python src/plot_feedback_wait.py
    python src/verify_tdsc.py

To regenerate the target table, run the following two commands before the replay. The second command simulates 9.75 million trials. Independent seeds are recorded for all settings. Exact sample counts can depend on the Stim version, processor instruction set and batch size. The numerical checks use the archived draws.

    python src/feedback_stall_simulation.py smoke
    python src/feedback_stall_simulation.py series --shots 50000

The directory results/feedback/stall_simulation stores the circuit error table in target_series.csv. Each row of branches_series.csv indexes a matrix in outcomes_series.npz with columns for correct and wrong commands and rows for extra rounds. The first row corresponds to an on-time answer. The files totals_series.csv and contrasts_series.csv give expected output failures and gains per 1,000 relative to one successor. Positive gain means that one successor avoids failures. Intervals cover the full family of 336 contrasts. The omission_min column gives the smallest gain after removing a circular block of four acquisitions and varying each memory error probability from zero to 0.04. The plot reads the contrast table directly.

The source experiment on the feedback hardware is separate. The clock reconstruction described below also tabulates how often the conditional qubit readout changed, grouped by its preceding measurement and the commanded gate. The measured duration difference includes input handling, communication and conditional control. We use the nine-round mean as the control allowance in the bounded-wait model.

## Controller dependencies and timing windows

The controller simulation uses the stored 72-qubit decoder profiles in results/feedback/common/series and results/feedback/holdout_series. It reads the original calibration and fitted limits. From the repository root, run these checks in order. The short replay also checks an independent event calendar. The comparison of timing windows uses the two stored measurement tables directly.

    python src/feedback_branch.py smoke
    python src/feedback_branch_stats.py smoke
    python src/feedback_branch_frontier.py smoke
    python src/feedback_branch_bands.py smoke
    python src/feedback_window_check.py smoke

After the checks pass, regenerate the full comparisons in the same order.

    python src/feedback_branch.py series
    python src/feedback_branch_stats.py series
    python src/feedback_branch_frontier.py series
    python src/feedback_branch_bands.py series
    python src/feedback_window_check.py series

The first four programs write to results/feedback/branch_series. In paired.csv, times are multiples of 0.1 microseconds. For a release period of 11 microseconds and deadlines of 11, 22 and 63 microseconds, the minimum numbers of pending decisions are 1, 2 and 6. The other capacities are twice and four times each minimum. Zero identifies the periodic reference. All eight policies complete the first estimate even if work starts late, including in the periodic reference. A release waits for the decision one capacity earlier. The controller keeps the last timely answer or waits for the first estimate if none arrived on time. A wait still counts as a missed deadline. The delay column measures the displacement of the last release. Elapsed time extends through the last deadline or the last worker completion, whichever is later.

The policy names in the files are self (current only), one (one successor), lookahead (eight requests), guard (capped lookahead), blind (capped with a fixed gap), fixed (two thresholds), conditional (twelve thresholds) and plain (first matching pass). Summary and contrasts give counts, timely correct answers per millisecond and paired intervals. Frontier gives the empirical minimum of eventual errors plus the price times delay in periods. The price is measured in errors per extra period. Selection reports the fraction of paired draws attaining that minimum, including ties. The file rate_bands.csv covers the 36 comparisons of one successor with the current request alone and with twelve thresholds. The coefficients in cost_bands.csv give the excess error count and delay in periods per 1,000 requests for each competitor relative to one successor, their bootstrap covariance and the joint critical value at six pending decisions and 63 microseconds.

The window comparison reads weighted_series and compiled_series in results/feedback. The first window contains shots 25,001 through 27,500 and the second shots 45,001 through 50,000 per acquisition and basis, indexed from one. The builds differ and the acquisition groups recur. We compare methods within a build and resample the shared acquisitions together across windows. The 13 timed controls are seven matching schedules, three native matching implementations and three partial-sum policies. The five complete-prediction implementations are evaluated separately. The files in results/feedback/window_series give pointwise comparisons and a simultaneous band over 156 paired gains before selecting the best control. Regenerate the editable vector figure directly from the saved table with the following command.

    python src/plot_timing_windows.py

The completed-prediction comparison uses weighted_series/fallback_bounds.csv. To compare the original shot mix with an equal average over distances three, five and seven, run the following commands. Positive gains indicate fewer errors for the ranked decoder per 1,000 shots. The lower and upper columns vary fallback outcomes over all possibilities. The hypergraph comparison uses its own matched subset.

    python src/feedback_distance_balance.py smoke
    python src/feedback_distance_balance.py series

## Paired scheduling and horizon comparisons

Use Python 3.11 with NumPy, pandas, Numba and Matplotlib. From the repository root run the smoke checks before the full analysis. The figure can be regenerated directly from the saved CSV file.

    python src/feedback_load_comparison.py smoke
    python src/feedback_horizon_check.py smoke
    python src/feedback_paired_bands.py smoke
    python src/feedback_load_comparison.py series
    python src/feedback_horizon_check.py series
    python src/feedback_paired_bands.py series
    python src/plot_load_comparison.py

The directory results/feedback/load_comparison contains paired losses, comparisons with the better of two fitted threshold policies and maximum excess failures across seven periods. Each set has its own simultaneous bootstrap band. The repeated orders of a shot stay together within acquisition blocks. The ranked partial-sum controls and completed predictions come from results/feedback/weighted_series. The 105-qubit queue comparison uses results/tickets/held/outcomes.csv. At 63 microseconds, the paired differences are 2,992, 408 and 1 across the three allocations, totaling 3,401 in 1,680,000 requests.

To recover the hardware timing columns, put fast_feedback_raw_data.h5 and fig4b_decoding_response_time.csv from [the original record](https://zenodo.org/records/15364358) in data/ankaa. Install h5py and run the following commands.

    python src/feedback_receiver_clocks.py smoke
    python src/feedback_receiver_clocks.py series

## Periodic releases and timing comparisons

The two-worker comparison at 11 microseconds saves 592 of 7,276 failures and 3,018 of 25,830 against the lowest count among 13 controls on each data set. The grouped records, protocol and checksums are in [weighted_series](results/feedback/weighted_series). The files `order_sensitivity.csv` and `fallback_bounds.csv` give the order-specific results and the effect of replacing fallback predictions. The [dual checks](results/feedback/dual_check) compare signs and equal work limits. Completed-prediction comparisons use 56,000 shots, with a paired subset of 10,328 for hypergraph search.

[calendar_bands.csv](results/feedback/link_series/calendar_bands.csv) gives the maximum-deviation band for 96 comparisons with continuous immediate service: two collections, six implementations, four extra margins and two endpoint miss costs. Resampling uses common draws across windows and methods within each collection and independent draws between collections. The two acquisition identifiers and execution order appear in [calendar_pairs.csv](results/feedback/link_series/calendar_pairs.csv).

## Two-worker release schedules and delivery time

At a mean rate of one request every 11 microseconds, two sources may release their requests together or spread them evenly over 22 microseconds. A lookup indexed by the scheduled time to the next release saved 366 of 320,000 and 813 of 680,000 decisions when both requests arrived together. The two lookups are identical at uniform spacing. Subtracting their observed timing differences there gives 379 and 1,000 fewer failures. These measurements use consecutive experimental memory shots with a controlled release schedule.

The separate delivery experiment reserves time at the worker and scores the latest bit at the receiver. The nominal difference between the two hardware clocks is 3.0340032 microseconds. The 8-microsecond scheduling budget and the 11-microsecond receipt deadline apply to all 14 policies. In sets 1 and 2 the ranked sum reduced failures by 545 and 3,298. The records from the second device are grouped by distance. For each method the archived counts distinguish errors from missing answers.

## Workload sensitivity and shared delivery

The two-worker workload experiment keeps the recorded service profiles fixed. At a 22-microsecond budget the fixed table saves 5.233 and 5.482 failures per thousand at an 8-microsecond release period. At a 14-microsecond period the corresponding gains are 0.441 and 0.324. The baseline optimizes the current request. The new table accounts for one successor.

The shared-link experiment synchronizes individually recorded software streams in simulation. Each request has an 11-microsecond deadline. Each packet occupies the link for a controlled service time. The allowance from launch to receipt comes from an independent set of nine-round hardware measurements. Slots are counted backward from the last feasible launch. At two microseconds per packet, the first window gives 425 and 547 fewer failures at identical coverage in 160,000 and 340,000 requests. Preserving the original service order gives 425 and 542. With the original packet ready and each optional update subject to at most 0.50 microseconds of preparation, the worst net gains for this order are 205 and 191. Transmission delays and optional preparation delays act on different parts of the service.

Use Python 3.11 with NumPy, pandas and Numba. Matplotlib is required for the figure. These commands read the archived measurements. Run each group in order from the repository root.

    python src/feedback_pressure.py smoke
    python src/feedback_later.py smoke
    python src/feedback_link.py smoke --offline
    python src/feedback_link_check.py smoke
    python src/feedback_fixed_reference.py smoke
    python src/feedback_stagger.py smoke
    python src/feedback_link_confirm.py smoke --offline
    python src/feedback_alignment.py smoke
    python src/feedback_spacing.py smoke
    python src/feedback_replacement.py smoke
    python src/feedback_calendar.py smoke
    python src/feedback_payload.py smoke
    python src/verify_link.py smoke
    python src/plot_link.py smoke

    python src/feedback_pressure.py series
    python src/feedback_later.py series
    python src/feedback_link.py series --offline
    python src/feedback_link_check.py series
    python src/feedback_fixed_reference.py series
    python src/feedback_stagger.py series
    python src/feedback_link_confirm.py series --offline
    python src/feedback_alignment.py series
    python src/feedback_spacing.py series
    python src/feedback_replacement.py series
    python src/feedback_calendar.py series
    python src/feedback_payload.py series
    python src/verify_link.py series
    python src/verify_tdsc.py
    python src/plot_link.py series

All paths below are relative to `results/feedback/`.

- `pressure_series/summary.csv` reports direct and subsequent changes with fixed and recomputed schedules. Each resampled acquisition keeps both bases, both orders and all seven periods together.
- [compiled_series](results/feedback/compiled_series) contains measured outcomes from a separate build. Its original checksum file records four data files and a historical analysis script. The read-only verifier below checks the four data digests and reconstructs the 258 aggregates and 1,440 contrasts from grouped observations. The smoke check covers the aggregates and the first group of point estimates. The full check also compares the resampled intervals with a numerical tolerance of 1e-12. The analysis in `feedback_later.py` compares the ranked rule with 13 controls, a single auxiliary match and a precomputed variant.

      python src/verify_timing_window.py smoke
      python src/verify_timing_window.py series
- `link_series/streams.npz` uses zero-based shots 27500 through 29999. Each key identifies collection, acquisition, basis and order. Columns give two availability times in units of 0.0000001 microseconds, two bits and the reference bit. Negative entries mark absent versions. Software timestamps have 0.1-microsecond resolution. The five-method `link_confirm_series/streams.npz` prefixes the method to each key and uses shots 37500 through 39999 from the same acquisitions. The two timing windows are disjoint.
- `link_series/sensitivity.csv` includes 41 service times. `fixed_reference.csv` holds the immediate policy at its original allowance. `stagger.csv` uses offset streams with a deadline-ordered baseline. `clock_replay.csv` integrates the measured histogram of clock differences. Use `--refresh` with the stagger script and h5py to regenerate that histogram from the raw hardware records.
- `link_confirm_series/alignment.csv` compares the two windows at fixed packet order. `joint.csv` gives simultaneous bands across five methods and both sets. `spacing_series/summary.csv` distinguishes complete batches among those with four timely first bits from complete batches among all releases. In `minimum.csv` the minimum across five implementations is recomputed per replicate. Paired resampling uses contiguous blocks of two acquisition pairs.
- `replacement_series/summary.csv` reports the attainable extrema with bounded preparation delays and the result of requiring a fixed preparation margin. Bands are simultaneous over methods and delays separately within each window and collection. The smoke calculation enumerates all 16 endpoint patterns per four-stream batch.

- In `link_series/calendar.csv`, four streams have evenly spaced phases. Each request receives a reservation at its own latest feasible start. In the first window this saves 935 and 2,234 decisions against the immediate deadline rule at the same phases. `payload.csv` holds all reservations and packet counts fixed. Sending the latest bit in place of the first saves 1,596 and 2,667 errors with zero extra guard. `payload_pairs.csv` preserves the per-order measurements for this contrast. Each later band spans five implementations and four guards within a collection.

To collect new timings on Windows, build the delivery worker, prepare the raw data as described below and run both link capture scripts in a separate checkout with `smoke` and then `series`, omitting `--offline`. Recompute the dependent tables in the order above. The plotting command reads the summary alone.

## Offline analysis and verification

The summary and plot need Python 3.11, NumPy, pandas and Matplotlib. From the repository root run:

    python src/feedback_order_sensitivity.py smoke
    python src/feedback_fallback.py smoke
    python src/feedback_weighted_stats.py series
    python src/feedback_order_sensitivity.py series
    python src/feedback_fallback.py series
    python src/plot_feedback_weighted.py

The offset sweep uses NumPy, pandas and Numba. The other two analyses with `--offline` use grouped counts. Run the short checks before the full calculations.

    python src/feedback_release.py smoke
    python src/feedback_paired.py smoke --offline
    python src/feedback_communication.py smoke --offline
    python src/feedback_release.py series
    python src/feedback_paired.py series --offline
    python src/feedback_communication.py series --offline
    python src/plot_release.py

In `results/feedback/`, `release_series/contrasts.csv` contains the profile comparisons. Select `one` as the baseline and `phase` as the revised rule for the release-time figure. The timed contrasts use `paired_series/contrasts.csv`. The column `offset` gives microseconds or the difference of the two contrasts. In `communication_series/minimum_gain.csv`, `pooled` gives failures avoided per thousand against the best control across both orders. The minimum across orders, costs and controls is `nominal` for the fixed mean and `bounded` for independently varying delays. Blank interval cells identify patch totals. Each time a worker replay is run it replaces its own counts. Use a separate working copy for new timing measurements.

## Timed replay on Windows

These commands use the archived counts. The order check preserves both bases of each acquisition in each resampled block. The fallback check reports the extreme error counts obtained by assigning every unresolved shot correctly or incorrectly. Figures can be redrawn separately from the tables. To compile the Windows C++ workers and repeat the timed experiment, use MinGW-w64 g++ 13.2 and PyMatching 2.4.0 and Stim 1.15.0 source trees at the paths specified by src/build.py. Install the pinned Python packages pymatching==2.4.0, stim==1.15.0, numpy, pandas and numba. Run the compact checks before a full replay:

    python src/build.py blossom
    python src/build.py service
    python src/build.py windows
    python src/build.py capacity
    python src/build.py feedback
    python src/feedback_delivery_build.py
    python src/feedback_weighted_build.py
    python src/records.py --stage smoke
    python src/series_data.py smoke
    python src/feedback_other.py smoke
    python src/feedback_paired.py smoke

The calibration and evaluation records require the additional acquisition commands below. The delivery smoke test includes the first evaluation acquisition of set 2 and three code distances. The Python environment used Python 3.11.9, NumPy 2.4.6, pandas 2.3.3, Numba 0.68.0, Stim 1.15.0, PyMatching 2.4.0, ldpc 2.4.1 and requests. The original full-budget worker is in `src/`. The delivery worker in `src/communication/` also exposes per-publication timestamps for the receiver calculation. The delivery build links a separate library for this version.

    python src/records.py --stage raw
    python src/records.py --stage held
    python src/series_data.py pilot
    python src/series_data.py series
    python src/feedback_other.py series
    python src/feedback_communication.py smoke
    python src/feedback_rank_test.py smoke
    python src/feedback_post_test.py smoke
    python src/feedback_weighted_check.py smoke
    python src/feedback_order.py smoke
    python src/feedback_weighted_run.py smoke

After the short checks, the new timed experiments use `python src/feedback_paired.py series` and `python src/feedback_communication.py series`. Each experiment uses one receiver and its own worker pool. Run them separately.

After checking smoke outputs, python src/feedback_weighted_run.py series collects timed replay traces, python src/feedback_weighted_stats.py series rebuilds the summary, and python src/feedback_weighted_check.py series validates the two-graph sign bound on a direct-completion subset. python src/feedback_order.py series runs the independent equal-limit ordering test. These commands use archived experimental records and generate software timings on the host that runs them. The summary-only workflow above reproduces stored tables without rerunning the measurements.

Five independently implemented decoder comparisons are separately named in src/forest.py, src/gari.py, src/local_statistics.py, src/relay.py and src/hamld_run.py. Their settings, fallbacks and comparison counts are reported in the supplement. These wrappers use common archived records and preserve each library's convergence check. Unresolved outputs in the reference decoders are scored after correlated-matching fallback.


The optional rate decomposition separates a throughput change into the contribution from additional timely-correct decisions and the contribution from a shorter elapsed stream. Run `python src/feedback_rate_components.py smoke` after the branch smoke checks, then use `python src/feedback_rate_components.py series` after the full branch series. The output is `results/feedback/branch_series/rate_components.csv`.

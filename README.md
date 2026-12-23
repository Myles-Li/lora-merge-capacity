# LoRA Merge Capacity

Two adapters teach the same base model different skills. Your server can keep one adapter. How many rank units must it have to match both teachers within the limits you set?

In [this example](example.json), one teacher changes the first layer and the other changes the second. Every weighted average test can pass with **one** rank unit. A single update meeting both limits needs **two**. You can check both claims without running an optimizer.

**Which answers survive the merge?** We check classifiers that add scores from fixed features. In a handwriting test, the separate adapters got 497 of 541 held-out images right. With total rank at most two and a relative squared error limit of 0.90 per task, **every** feasible merge keeps at least 164 of those answers right. The same constraints force five correct answers to become mistakes. The selected merge got 388 right, below the base model's 425.

[Download v1.1.1 and checksums](https://github.com/Myles-Li/lora-merge-capacity/releases/tag/v1.1.1) · [Previous release](https://github.com/Myles-Li/lora-merge-capacity/releases/tag/v1.1.0) · [Earlier version](https://github.com/Myles-Li/lora-merge-capacity/commit/b61169f89e762d9b77fe3b61962be17c2093e03c)

[Research note (PDF)](note.pdf) · [LaTeX source](note.tex) · [Build instructions](BUILD.md) · [Certificate](example-report.json) · [Verifier](check.py) · [Lift proofs](LiftBlock.lean) · [Decision proofs](Decision.lean)

## What the bounds mean

We measure squared differences in layer outputs on **fixed calibration inputs**. A rank unit adds one input vector and one output vector to a layer. Each unit counts equally. Multiplying the factors into dense base weights changes the cost model.

* **B** is the smallest total rank budget at which every choice of task weights admits a fit whose weighted excess error is nonpositive. The fit can change with the weights.
* **R** is the smallest total rank of one update that meets every task's limit at once.

For *k* tasks, either both budgets are infinite or **B ≤ R ≤ B + k − 1**. The gap can reach *k − 1* at every positive B. For two tasks, fix the per-layer rank caps first and the weighted test becomes exact. Each allocation can have a different excluding weight. Just deciding between B and B + 1 is NP-hard for two tasks even with positive scalar teachers.

The note applies [matrix perspective relaxations](https://doi.org/10.1007/s10107-023-01933-9), [extreme-point theory](https://arxiv.org/pdf/2210.16191v3#page=11) and [fair PCA techniques](https://arxiv.org/abs/1902.11281). [Net Utility](https://arxiv.org/abs/2609.22237v1) already allocates rank across layers. [SLR-Merge](https://arxiv.org/abs/2612.16644v1) solves a regularized weighted fit. We ask for the least capacity under separate caps, give sharp examples and a reduction from Partition, and provide replayable evidence for small instances.

**Scope.** There is no guarantee about new prompts, end-to-end accuracy, speed or quantization. In the handwriting check below, all three certified merges scored *below the base* on both held-out tasks.

## Reproduce

Use a fresh Python 3.13 environment in the repository root. All computation here runs on CPU. Python 3.13.7 was used for the reference run.

```sh
python -m pip install -r requirements.txt
python check.py example.json example-report.json
python solve.py example.json -o new-report.json
python check.py example.json new-report.json
python reproduce.py
```

The standalone verifier only needs SymPy 1.14.0 and its dependency mpmath. The last command checks the example, runs the tests, reconstructs 240 synthetic trials and trains two small adapters on real handwriting. It prints the measurements and sampled process-tree memory. Lean and PDF builds are separate. Compare conclusions and errors across runs. Factor signs, witnesses, timings and numerical proposals may vary.

### Your own small instance

Follow [example.json](example.json). The top-level `tasks` array contains objects with positive `c`, nonnegative `t` and a nonempty `layers` array in **the same order** for every task. Shapes must agree across tasks at each layer. A task passes when its sum of squared Frobenius errors is at most `c * t`. Use `c = 1` for absolute errors. For relative squared errors use the teacher's total squared calibration output energy when positive.

Each layer supplies one of the following representations and one input field.

| Fields | Interpretation |
| --- | --- |
| `D` | Dense update of shape output × input |
| `B`, `A`, `scale` | Effective update is scale times B @ A. B is output × rank, A is rank × input. Include all scaling, for example alpha divided by rank if appropriate. |
| `X` | Input × samples, one sample per column |
| `G` | Symmetric positive semidefinite input Gram X @ X.T |

The checker uses exact integers, decimal tokens or strings like `"3/4"`. Supply exact values for the object being certified. A rounded Gram, a transposed factor or a different scaling can change the answer. The verifier cannot identify a mismatched base model. It verifies only the supplied arrays. Recheck any exported or rounded factors against the same inputs.

### Reading a report

`result.R` and `result.B` are inclusive intervals. A null upper end is unknown. The status concerns R. **exact** means its endpoints agree, **bounded** means a finite interval remains, **infeasible** means all capacities fail, and **unknown** means a finite upper bound has not been proved. A budget below the lower bound fails. A budget at least the upper bound suffices mathematically.

* `certificate.merge`, when present, is a concrete update. Each entry is null for zero or a pair of matrices B and A with unit multiplier. `result.ranks`, `errors` and `caps` are recomputed in raw units. Compare the sum of these ranks with your budget. A theorem can give a smaller existential upper bound than the cost of the stored update.
* `weights` supplies lower-bound witnesses. Each list is normalized by its sum. `exclude` supplies one weight vector per allocation at the specified budget, in the lexicographic order of `check.splits`. The checker covers every smaller allocation by monotonicity.
* `lift` stores rational P and V matrices. Its feasible trace gives an upper bound on B. The checker uses the tighter of the total and separate rank bounds from the note. An upper bound from a lift alone does not deliver factors.
* `diagnostics` describes search only. No solver status, raw floating-point ceiling or tolerance slack can certify a result. The verifier recomputes the report from the certificate. Use trusted, small inputs since exact arithmetic can be expensive.

[solve.py](solve.py) proposes weighted spectral fits and searches allocations. [lift.py](lift.py) optionally proposes a dense semidefinite solution. The search is incomplete. An irrational solution, a tight constraint, an ill-conditioned Gram or a missed weight can leave a gap. The code does not implement a general exact SDP solver or a guaranteed extraction algorithm. It skips the SDP when the sum of squared block sizes exceeds 1,200 and stops allocation enumeration above 128 splits per budget by default. Use `--no-sdp` or `--max-splits N` to control these stages. All paths still use dense matrices. Rational root isolation and combinatorial enumeration make this unsuitable for full transformer layers.

## Evidence and counterexamples

* [tests.py](tests.py) includes zero directions and budgets, repeated eigenvalues, a tie requiring a rotation, singular calibration, three tasks in one layer, infeasible instances, certificate tampering and tolerance errors below double precision. A separate concatenated least-squares and SVD implementation checks 60 weighted budget cases with rectangular matrices.
* [replay.py](replay.py) checks each support by rational inequalities on intervals of weights, including ties. At rank two, tuned truncation missed the exhaustive optimum in 160 of 240 pairs. Refitting after selection missed in 20. At rank three, the corresponding counts against the rank-three optimum are 107 and 5. Run `python replay.py --rows` for the individual trials.
* [digits_demo.py](digits_demo.py) trains a common five-class base and two rank-two-per-branch adapters on the scikit-learn digits sample. A preselected relative error cap of 0.75 was infeasible. An exploratory sweep gave infeasibility at 0.80 and exact ranks 4, 3 and 2 at 0.85, 0.875 and 0.90. The rank-two certificate gave 73.4% and 70.1% held-out accuracy versus 79.5% and 77.7% for the base. A simple 41-weight search also met each attainable target. See Sections 6–7 of the note for the matched budgets, timings and limitations.

```sh
python digits_demo.py --save
python check.py digits-9-10-input.json digits-9-10-report.json
```

This optional step writes five input/report pairs in the current directory, overwriting those filenames. No third-party weights are distributed.

## Which predictions have to agree?

[Sections 9–13](note.pdf) study a frozen additive classifier. The score vector is the base score plus the sum of the update matrices applied to a **supplied** feature vector per branch. The features, base and class order stay fixed. In the digits example the five labels group 0 with 1, 2 with 3, and so on. A separate teacher is chosen by task. The shared model receives no task identifier.

* **One fit.** A teacher's lead over the best rival must exceed the possible change in the score difference. For two branches, [compare](decisions.py) checks the separate branch energies, the norm after adding the changes, their coordinate range and finally every actual score difference. Equality can cause a tie. An exact tie goes to the lowest index when counting predictions. All guarantees require strict inequalities.
* **Every fit.** For each possible rank allocation, [validate](decisions.py) checks a quadratic bound or rules out that allocation. An actual fit must pass both calibration limits within budget. Each rival may have its own proof. The same leader must win against all rivals for every surviving allocation. A failed proof leaves the decision open. A pair of feasible updates with different winners proves disagreement.
* **Transfer.** The sum of the squared branch errors only pays for the batch on which it was measured. In this run the sorted-margin bound using that total alone guaranteed zero correct retentions on every task and split. To check a new image, the second test uses its features with the calibration Grams. A feature direction invisible to calibration can defeat the guarantee, even at zero calibration error.

[Margin certification](https://arxiv.org/pdf/1802.04034#page=3) is established. [MaLoRA](https://arxiv.org/pdf/2611.14397v1#page=8) studies margins for structured mixtures. Here we test all updates meeting separate error caps and a total rank budget, then look for explicit counterexamples with either the same budget or no rank limit.

### Reproduce the decision audit

```sh
python reproduce_decisions.py
```

To keep the evidence, give that command a new directory name, for example `python reproduce_decisions.py my-audit`. It runs [six tests](test_decisions.py), [rebuilds the fits](audit_digits.py), runs a [second verifier](recheck_decisions.py) and compares the main counts with the note. To repeat just the second check, run `python recheck_decisions.py my-audit`. The second implementation shares training and data loading. It rebuilds the splits, enumerates smaller rank vectors, tests PSD by characteristic polynomials and checks rational margins and individual reversals. No GPU, downloads of model weights or external solver services are needed.

| Held out, 541 images | Rank 2 | Rank 3 | Rank 4 |
| --- | ---: | ---: | ---: |
| Relative squared error cap for each task | 0.90 | 0.875 | 0.85 |
| Same winner proved across all feasible merges | 176 | 74 | 162 |
| Different winners demonstrated within budget | 42 | 181 | 203 |
| Unresolved | 323 | 286 | 176 |
| Teacher correct and guaranteed to stay correct, out of 497 | 164 | 72 | 146 |
| Of these, reversible without a rank limit | 137 | 14 | 6 |
| Teacher correct but forced to a particular wrong class | 5 | 2 | 10 |
| Selected merge correct | 388 | 389 | 392 |

Only the first three count rows partition the 541 images. At rank two the score-range test for the selected merge certifies 143 teacher successes. The family certificate protects 164. Just 99 images appear in both counts. The range test discards the directions of the score changes and can miss preserved decisions. Never add the two counts.

On the 256 calibration images, the teachers got 235 correct. At budget two we certified 75 of those successes for the whole family and found 18 images where two feasible merges disagreed. We evaluated the 541 held-out queries individually using the same calibration matrices. Each reversal can use a different merge. The number of protected teacher successes is a lower bound. Across columns both rank and cap change. For one rank-two merge, 373 teacher successes survived, 124 were lost and 15 errors were corrected. Four of the 143 prediction changes were switches between wrong classes. The base got 425 right. Task-aware routing got 497 right and requires both teachers. The results describe these fixed queries, without a claim of future accuracy or gains from shrinking rank.

[fit_regions.py](fit_regions.py) rounds floating-point proposals. For a surviving allocation it tries the tuned first-task weight and offsets of ±0.01, ±0.03 and ±0.06, clipped to the unit interval. Each branch uses a rounded multiple of the pooled Gram, guided by the first omitted singular value divided by the last retained one. There are 21 additional mixtures ignoring rank. [alternatives.py](alternatives.py) searches for a new mixture or a conflicting fit. Every accepted region, coefficient, pairwise comparison and reversed decision is checked with rational arithmetic. A numerical miss proves nothing. Different numerical libraries can propose different witnesses and change counts. Keep the original inputs for comparisons.

For an example, find zero-based index 1414 in the rows for `certificate2`. The correct class groups 8 and 9. It is forced under the rank budget. In `alternatives.json` use keys `2`, `0`, `reversals`, `1414` in order. The two rank-four matrices keep both caps but make the class for 2 and 3 win. For the 137 reversible teacher successes at budget two, a further search found 134 with a competing score over 0.1 higher in original logit units. This retrospective check depends on the score scale. The field `wide_reversal` records this test for fixed winners with a reversal.

* `summary.json` reports per-task counts for calibration and held-out images, including same-budget baselines. `rows.csv` gives the sample index, predictions, labels, margins, energies and decisions. `robust_class` is blank when no common class was proved. `feasible_flip` records a demonstrated disagreement. The two flags are distinct. The three selected fits use the identifiers `certificate2`, `certificate3` and `certificate4`.
* `regions.json` stores selected factors and proofs for all allocations. `alternatives.json` stores reversal witnesses and extra separating weights by budget, task and zero-based sample index. The audit uses features and scores multiplied by 256 and squared errors multiplied by 65,536. The resulting files include transformed data and fitted parameters. Keep the attribution below.
* For your own tiny additive head, pass a package with `budget`, `merge` and `plans` to `decisions.validate(data, package)`. Pass its output to `decisions.predict(live, X, base)`. Use exact SymPy matrices with columns in the same query order and units as calibration. See [a complete one-layer example](test_decisions.py). The search targets two tasks and nonsingular pooled Grams. The checker requires positive definite query metrics and does not handle dependent hidden states or changes in the base logits. A singular metric is allowed in the theorem when each query lies in its range.

## Lean proofs

*I need someone to Lean on*

Start with `LiftBlock.weighted` and `LiftBlock.shared` in [LiftBlock.lean](LiftBlock.lean). The open step in Proposition 2 is to **obtain a feasible lift from the universal weighted test**, including closedness and separation of the attainable upper set. Attainment of the minimum trace τ and the identity B = ⌈τ⌉ remain on paper.

The checked direction starts with a feasible lift. For each layer, the real symmetric block with rows `[P M]` and `[Mᵀ W]` and the matrix `I − P` must be positive semidefinite. Each task's sum of lifted errors must meet its cap. The proofs use common finite index sets for outputs, inputs and calibration columns. Outputs and inputs can have different dimensions. Padding unequal layers or sample counts remains a paper argument.

* With total trace at most an integer **b**, each nonnegative weighting admits its own fit at total rank at most **b**. Zero weights are allowed. The proof stacks calibration columns after scaling by the square roots of the weights, then compresses one loss. It also works layer by layer under separate integer trace caps. This proves the required existence without formalizing the paper’s binary exchange argument.
* With the same total trace bound and **k ≥ 1**, one fit meets all task caps at total rank at most **b + k − 1**. These are existence proofs. They neither identify the least budget B nor verify the Python search.

| Entry | What Lean checks |
| --- | --- |
| `from_psd`, `kernel_inclusion`, `factor_schur` | P x = 0 implies Mᵀ x = 0. With P explicitly symmetric, one V satisfies P V = M and yᵀ Vᵀ P V y ≤ yᵀ W y for every y. |
| `spectral`, `gram`, `sample`, `layer`, `directions` | Derive symmetry from the block, use one frame and factor per layer for all tasks, and bound directional losses by the paper's Gram expression with G = X Xᵀ. |
| `weighted`, `weighted_per_layer`, `shared` | The lift-to-test direction of Proposition 2 and the bound from a given lift in Theorem 3. M denotes the off-diagonal block and A denotes the fitted update. |
| [Capacity.lean](Capacity.lean) · `compress`, `bridge`, `matrixBound`, `inOriginalBasis` | Optimal extreme point on the fixed-loss slice, independence of fractional columns, support, matrix rank and original-coordinate error bounds. |
| `sharp`, `balanced` | Both budget predicates for the scalar tight family and the loss equivalence in Theorem 6 for a specified set of zeros. |
| [AdapterExample.lean](AdapterExample.lean) | Six checks for the opening example. |

[Decision.lean](Decision.lean) treats the new classification results separately. `enclosure` derives Theorem 7 from the PSD blocks, real matrix rank caps and calibration inequalities. `compare_models` proves the strict comparison in Corollary 8 when each query equals the corresponding metric times a witness vector. `full_budget` uses `pad` and `unanimous` to cover cheaper allocations given valid dimension limits and a proof for each allocation and rival. `failed`, `batch` and `cheapest` check the margin cost and the prefix argument. `tie` and `blind_direction` check the boundary arithmetic. Lean uses common finite dimensions and does not check the Python implementation, chosen weights or measured counts.

The weighted oracle, the refined bounds in Proposition 4 and Theorem 5, and the full hardness reduction are also outside the formalization. A rational regression test in [tests.py](tests.py) checks a singular 2-by-2 P with a 2-by-3 M, two valid factors and two tasks. The certificate stores P and V, which specify M = P V and the reduced W = Vᵀ P V.

Use Lean 4.36.0 and mathlib at [fc4f59e](https://github.com/leanprover-community/mathlib4/commit/fc4f59e577feb1a4956671bc04ac18aaaf8cd842). With Elan and Git, run these commands in the repository root. The first two initialize dependencies. Keep the generated `Capacity.olean` in Lake's search path for the next file.

```sh
lake update
lake exe cache get
mkdir -p .lake/build/lib/lean
lake env lean -j1 -o .lake/build/lib/lean/Capacity.olean Capacity.lean
lake env lean -j1 LiftBlock.lean
lake env lean -j1 AdapterExample.lean
lake env lean -j1 Decision.lean
```

All 73 theorems have `#print axioms` checks (21 in Capacity, 19 in LiftBlock, 6 in AdapterExample and 27 in Decision). They use only `propext`, `Classical.choice` and `Quot.sound`. We checked them locally with Lean, without separate kernel replay.

## Build the note

Version 1.1.1 changes the layout and build tools. The results, experiments and scope of the Lean proofs are unchanged from v1.1.0. The Lean package retains its code version. The manuscript uses the official JMLR preprint style. It is an independent research note.

With Tectonic on your PATH, run these commands from the repository root. The first build fetches the [pinned style](BUILD.md) from the official repository and checks its SHA-256 digest.

```sh
python -m pip install -r requirements-paper.txt
python -B build.py --fetch-style --output rebuilt.pdf
python -B check_pdf.py rebuilt.pdf
```

See [BUILD.md](BUILD.md) for offline use and the earlier [Typst source](note.typ).

## Attribution and licenses

The project maintainer set the research question and evaluation requirements. OpenAI Codex assisted with the derivations, experiments, formal proofs, implementation and writing. This is a research note without external peer review.

* The original Python and Lean source (including the decision audit, tests and [Decision.lean](Decision.lean)), configuration, command examples and synthetic JSON fixtures use the [MIT License](LICENSE). Keep the copyright and permission notices.
* The [note](note.pdf), its [LaTeX source](note.tex), [archived source](note.typ), original tables, README and build instructions use [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Credit *How Much Rank Does a Static LoRA Merge Need?*, the version (v1.1.1) or archive digest and [source repository](https://github.com/Myles-Li/lora-merge-capacity), link the license and indicate changes.
* The manuscript starter and the two paper utilities, [build.py](build.py) and [check_pdf.py](check_pdf.py), carry their own [MIT notice](STYLE-LICENSE). The official JMLR style is obtained separately and retains its upstream terms.
* Third-party works retain their terms. The handwriting demo uses E. Alpaydin and C. Kaynak, [Optical Recognition of Handwritten Digits](https://doi.org/10.24432/C50P49), UCI, 1998, [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/), through scikit-learn. We split the sample by parity, regroup labels and transform features. Retain this credit with derived data. Dependencies, fonts and cited works are outside the project's grants.

# LoRA Merge Capacity

Two adapters teach the same base model different skills. Your server can keep one adapter. How many rank units must it have to match both teachers within the limits you set?

In [this example](example.json), one teacher changes the first layer and the other changes the second. Every weighted average test can pass with **one** rank unit. A single update meeting both limits needs **two**. You can check both claims without running an optimizer.

[Research note (PDF)](note.pdf) · [Source](note.typ) · [Certificate](example-report.json) · [Verifier](check.py) · [Lean proofs](LiftBlock.lean)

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

The weighted oracle, the refined bounds in Proposition 4 and Theorem 5, and the full hardness reduction are also outside the formalization. A rational regression test in [tests.py](tests.py) checks a singular 2-by-2 P with a 2-by-3 M, two valid factors and two tasks. The certificate stores P and V, which specify M = P V and the reduced W = Vᵀ P V.

Use Lean 4.36.0 and mathlib at [fc4f59e](https://github.com/leanprover-community/mathlib4/commit/fc4f59e577feb1a4956671bc04ac18aaaf8cd842). With Elan and Git, run these commands in the repository root. The first two initialize dependencies. Keep the generated `Capacity.olean` in Lake's search path for the next file.

```sh
lake update
lake exe cache get
mkdir -p .lake/build/lib/lean
lake env lean -j1 -o .lake/build/lib/lean/Capacity.olean Capacity.lean
lake env lean -j1 LiftBlock.lean
lake env lean -j1 AdapterExample.lean
```

All 46 theorems have `#print axioms` checks (21 in Capacity, 19 in LiftBlock and 6 in AdapterExample). They use only `propext`, `Classical.choice` and `Quot.sound`. We checked them locally with Lean, without separate kernel replay.

## Build the note

```sh
python -c "import typst; typst.compile('note.typ',output='rebuilt.pdf',ignore_system_fonts=True,timestamp=1797724800)"
```

## Attribution and licenses

The project maintainer set the research question and evaluation requirements. OpenAI Codex assisted with the derivations, experiments, formal proofs, implementation and writing. This is a research note without external peer review.

* The original Python and Lean source (including [LiftBlock.lean](LiftBlock.lean)), configuration, command examples and synthetic JSON fixtures use the [MIT License](LICENSE). Keep the copyright and permission notices.
* The [note](note.pdf), its [source](note.typ), original tables and README prose use [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Credit *How Much Rank Does a Static LoRA Merge Need?*, the commit and [source repository](https://github.com/Myles-Li/lora-merge-capacity), link the license and indicate changes.
* Third-party works retain their terms. The handwriting demo uses E. Alpaydin and C. Kaynak, [Optical Recognition of Handwritten Digits](https://doi.org/10.24432/C50P49), UCI, 1998, [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/), through scikit-learn. We split the sample by parity, regroup labels and transform features. Retain this credit with derived data. Dependencies, fonts and cited works are outside the project's grants.

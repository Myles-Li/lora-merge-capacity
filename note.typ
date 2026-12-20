#set document(title: "How Much Rank Does a Static LoRA Merge Need?")
#set page(paper: "a4", margin: (x: 24mm, top: 24mm, bottom: 23mm),
  header: context [#set text(size: 8pt, fill: rgb("456477"))
    STATIC LoRA MERGING #h(1fr) CALIBRATION AND RANK BUDGETS
    #v(-4pt)#line(length: 100%, stroke: 0.45pt + rgb("95b3ba"))],
  footer: context [#set text(size: 8.5pt, fill: rgb("456477"))
  Research note #h(1fr) #counter(page).display() / #counter(page).final().at(0)])
#set text(font: "Libertinus Serif", size: 11.45pt, lang: "en")
#set par(justify: true, leading: .66em, spacing: 1em)
#let teal = rgb("0d5e64")
#show heading: set text(fill: teal)
#show heading.where(level: 1): set text(size: 17pt)
#show heading.where(level: 2): set text(size: 13pt)
#show link: set text(fill: teal)
#let boxnote(body) = block(width: 100%, fill: rgb("ecf5f4"), inset: 10pt, radius: 2pt, body)
#let tr = math.op("tr")
#let rk = math.op("rank")
#let T = math.upright("T")
#let ps = math.succ.eq
#let ls = math.prec.eq
#let FF = math.upright("F")
#let err = math.cal("U")
#let RR = math.bb("R")
#text(size: 24pt, fill: teal, weight: "bold")[How Much Rank Does a Static\
LoRA Merge Need?]
#v(5pt)
A model has a separate low-rank update for each of several tasks. The serving system can keep only one update. How small can it be if each task has its own error limit? A common way to search is to adjust task weights and fit a low-rank compromise. Even if every weighting admits a satisfactory average, different weightings may need different layers. The system has to choose once.

#boxnote[*Main result.* On fixed calibration inputs, with squared layer-output error and a common price per rank unit, let $B$ be the smallest budget that passes every weighted test. The minimum total rank $R$ of one simultaneous fit satisfies
$ B <= R <= B + k - 1 $
for $k$ tasks whenever a fit exists. Both endpoints are attainable. With two tasks, fixing the layer ranks before testing makes the test exact. Deciding whether the last unit is necessary is NP-hard even for scalar layers with positive teachers.]

We apply matrix perspective and extreme-point results to this deployment question. The accompanying CPU implementation verifies small rational instances and can leave a gap open. Its purpose is to distinguish a certificate of insufficient capacity from a failed search. On a small handwriting example, certified calibration fits still trail the base classifier on held-out accuracy.

= 1. The two budgets
Consider $k >= 1$ tasks and a finite list of real linear layers on the same base. In layer $ell$ the task update $D_(i ell)$ and the proposed shared update $M_ell$ have size $m_ell times n_ell$. The columns of $X_(i ell)$ are fixed input samples. Counts and dimensions may vary. Write $G_(i ell)=X_(i ell) X_(i ell)^T$, take $c_i>0$, $t_i>=0$, and set $s_i=c_i t_i$. Define
$ F_i (M) = sum_ell norm((M_ell - D_(i ell)) X_(i ell))_FF^2, quad C(M) = sum_ell rk(M_ell). $
$R$ is the least $C(M)$ with $F_i (M)<=s_i$ for every $i$. In contrast, $B$ is the least nonnegative integer $b$ satisfying
$ forall p in Delta_k quad exists M : quad C(M)<=b, quad sum_i p_i (F_i (M)-s_i)<=0, $ <test>
where $Delta_k$ is the probability simplex. An empty minimum means infinity. Using normalized residuals instead gives the same universal test by reweighting and renormalizing. It may change a test at a particular $p$. A rank unit costs $m_ell+n_ell$ stored scalars in a plain factorization. Total rank measures storage directly only when this price is constant.

*Example.* With two scalar layers, unit inputs and targets $(1,0)$ and $(0,1)$, set both caps to $3/4$. Putting $1/2$ on the more heavily weighted coordinate passes the average test. Any fixed one-coordinate fit incurs at least one unit of error on the other task. Using $(1/2,1/2)$ gives both errors $1/2$. Thus $B=1$ and $R=2$.

#pagebreak()
= 2. What a weighted test certifies
*Proposition 1 (weighted oracle).* Fix $p$. Suppress the layer index and put
$ A = sum_i p_i G_i, quad Y = sum_i p_i D_i G_i, quad V=Y A^dagger, quad K=V A V^T. $
Take $a=sum_i p_i (F_i (0)-s_i)$. The minimum weighted excess at budget $b$ is $a$ minus the sum of the largest $b$ eigenvalues pooled across all $K_ell$, padding with zeros. With separate integer rank caps $r_ell$, take the top $r_ell$ in each layer instead.

*Proof.* A vector in $ker A$ lies in $ker G_i$ whenever $p_i>0$, so $V A=Y$, even on the boundary of the simplex. Completing the square leaves, per layer,
$ norm((M-V)A^(1/2))_FF^2 - tr K $
in addition to the constant. If the columns of $M$ lie in the range of an orthogonal projector $Q$, orthogonal decomposition shows that $M=Q V$ minimizes this term and saves $tr(Q K)$ from the zero fit. In an eigenbasis the diagonal of $Q$ lies in the unit cube and sums to its rank. Selecting the largest gains attains the bound, including ties and zero directions. This proves attainment. Only $min(m_ell,n_ell)$ eigenvalues per layer can matter. $square$

== A simultaneous relaxation
Use one symmetric $P_ell$ on the output space and one symmetric $W_ell$ on the input space. In every layer require
$ 0 ls P ls I, quad mat(P,M; M^T,W) ps 0. $ <block>
With $⟨ A,B ⟩ = tr(A^T B)$ define the affine quantities
$ H_i = sum_ell ⟨ G_(i ell), W_ell - M_ell^T D_(i ell) - D_(i ell)^T M_ell + D_(i ell)^T D_(i ell) ⟩. $
Define $tau$ as the minimum of $sum_ell tr P_ell$ subject to these blocks and $H_i<=s_i$. A genuine fit lifts by taking $P$ to project onto its column space and $W=M^T M$. Conversely, increasing $P$ to $I$ gives $W ps M^T M$, so $F_i (M)<=H_i$. This compares feasibility without rank limits.

*Proposition 2.* $B=ceil(tau)$, including infinite values. Equivalently, the test at $b$ holds precisely when a lift meets the caps with total trace at most $b$. The same equivalence holds for separate rank and trace caps.

*Proof, closedness.* Under either trace restriction let $err$ consist of vectors $y$ with a lift satisfying $H_i<=y_i$. This nonempty convex upper set is closed. To see this, compress each input space onto the span of all sample columns by $M arrow.r M Pi$, $W arrow.r Pi W Pi$, with $Pi$ the orthogonal projector. Congruence preserves the blocks and every loss. For any convergent sequence of upper bounds the actual errors bound all $M X_i$. Also
$ H_i - F_i = sum_ell tr((W_ell - M_ell^T M_ell)G_(i ell)) $
is bounded with nonnegative summands.

#pagebreak()
Consequently $tr(W sum_i G_i)$ is bounded in each layer. On the compressed space $sum_i G_i$ is positive definite, hence $W$ and $M$ are bounded. A zero space needs neither variable. Since $0 ls P ls I$, a convergent subsequence gives a lift at the limit. The same argument gives attainment of finite $tau$.

*Separation.* If $s in.not err$, strict separation of a point from a closed convex set gives $p != 0$ with $inf_(y in err) p^T y > p^T s$. Upward closure forces $p>=0$. Normalize its sum to one. Every actual fit lifts, so this weighting refutes the test. There is no strict feasibility assumption.

*The converse.* In a feasible block, test $(t x,z)$ for $x in ker P$ and all real $t$. The coefficient $2 x^T M z$ of $t$ must vanish for every $z$. Thus $ker P subset.eq ker M^T$. By symmetry each column of $M$ lies in the range of $P$. Choose any $V$ with $P V=M$, even for singular $P$. Testing $(-V z,z)$ gives $W ps V^T P V$. Replacing $W$ by this lower bound preserves positivity, since the new block form at $(x,z)$ is $(x+V z)^T P (x+V z)$. Since $G_i=X_i X_i^T$, no $H_i$ increases.

Diagonalize $P$ in each layer. Index the orthonormal output directions $u_j$ across layers with layer tags and denote their eigenvalues by $q_j$. For a direction in layer $ell$ write $a_(i j)=u_j^T D_(i ell) X_(i ell)$ and $v_(i j)=u_j^T V_ell X_(i ell)$. The new affine errors are
$ L_i (q) = sum_j ((1-q_j) norm(a_(i j))^2 + q_j norm(v_(i j)-a_(i j))^2) <= s_i. $
For fixed weights, minimize $sum_i p_i L_i (z)$ over the cube with the same trace restrictions. Select the most negative slopes up to the integer cap, globally or within each layer. This binary choice is optimal by linearity and exchange, and is no worse than $q$. It gives a genuine fit for this weighted test via
$ M_ell (z) = sum_(j in ell) z_j u_j u_j^T V_ell. $
Indeed, at binary values the affine losses equal the true losses. This proves Proposition 2. $square$

= 3. One fit for every task
*Theorem 3 (total rank).* If $B$ is finite, $B<=R<=B+k-1$. Otherwise $R$ is infinite.

*Proof.* A shared fit passes every test. For the upper bound take the directions above at $b=B$ and minimize $sum_j z_j$ on the cube subject to $L_i (z)<=s_i$. This nonempty compact polytope has an optimal extreme point. Its cost is at most $B$. No budget row is needed. At an extreme point the columns of task slopes for the strictly fractional coordinates are independent. A dependence would permit small shifts of both signs that preserve every loss and stay in the cube. Thus there are at most $k$ fractional coordinates, or at most the rank of the slope matrix. The same argument works if the losses are fixed to $L_i (q)$.

If any coordinate is fractional, at most $B-1$ others can equal one. Otherwise at most $B$ are nonzero. Keep the fractions as coefficients and charge one rank unit per nonzero term. Orthogonality and
$ (1-z) norm(a)^2 + z norm(v-a)^2 - norm(z v-a)^2 = z(1-z) norm(v)^2 >= 0 $
give every required inequality for the same matrices. $square$

#pagebreak()
== Sharpness at every positive budget
For any $b,k>=1$, take $b-1$ common and $k$ private scalar layers with unit inputs. Teacher $i$ wants all common entries equal to one and private vector $e_i$. Set every cap to $1-1/k^2$. A point mass on one task forces $b$ entries. For any weights take $j$ with $p_j>=1/k$, set common entries to one and use private vector $e_j/k$. Its weighted error is $1+1/k^2-2p_j/k$, so $B=b$. Every simultaneous fit needs all entries, and the all-$1/k$ private vector gives error $1-1/k$ with the common entries set to one. Thus $R=b+k-1$. Identical teachers can instead give $R=B$ at any budget. At $B=0$, testing point masses gives $R=0$.

= 4. Where the gap comes from
The scalar construction spreads uncertainty across layers. Within a layer, a symmetric perturbation can also rotate directions. This gives a sharper result for small numbers of layers.

*Proposition 4 (block refinement).* For a finite total budget $B$, one can choose a feasible fit with
$ R <= C(M) <= B + max(0, sum_ell f_ell - 1), quad
  sum_ell f_ell dot (f_ell+1)/2 <= k, $
where the $f_ell$ count fractional eigenvalues at a trace-minimizing extreme point, with $0<=f_ell<=m_ell$. In particular, a single layer and two tasks give $R=B$.

*Proof.* Hold $V$ fixed after reducing $W$. Vary the symmetric contractions $P$ with $M=P V$, $W=V^T P V$. The losses $H_i$ are affine in $P$. Minimize total trace under the $k$ caps at an extreme point. If $f_ell$ eigenvalues are strictly between zero and one, perturbations supported on that eigenspace have dimension $f_ell dot (f_ell+1)/2$. Small perturbations of either sign preserve the spectral bounds. More than $k$ dimensions overall would give a nonzero perturbation preserving all caps, contradicting extremality. Count unit eigenvalues as before and use $rk(P V)<=rk(P)$. $square$

*Theorem 5 (fix the allocation first).* Suppose every weighting passes with the same vector of integer rank caps $r$, allowing the fit to depend on the weights. There exists a single fit satisfying all task limits with
$ sum_ell max(0,rk(M_ell)-r_ell) <= floor((k-1)/2). $
For two tasks this characterizes feasibility at $r$ exactly.

*Proof.* Use Proposition 2 for the separate caps and again fix $V$. Minimize $H_1$ subject to the other $k-1$ losses, the contraction bounds and the separate trace caps. The initial point ensures the first cap at an optimal extreme point. In each fractional block retain only traceless perturbations, even if its trace cap is slack. The same two-sided argument gives
$ sum_(ell : f_ell > 0) (f_ell dot (f_ell+1)/2 - 1) <= k-1. $
A fractional block contains at most $r_ell-1$ unit eigenvalues. Its excess rank is at most $f_ell-1$, at most half the corresponding summand. Integral blocks have no excess. $square$

#pagebreak()
For two tasks one can therefore enumerate the maximal allocations allowed by a total budget. A different weight may exclude each allocation. This order of choices also works for any finite downward-closed family of rank vectors, including unequal layer prices. The unit-price bound itself does not transfer to money. Pricing both layers of the opening example at ten changes the gap to ten. With one scalar layer of price two, unit input, target one and cap $1/2$, the cheapest passing budget costs two, while rounding the minimum priced trace up gives one.

*Three tasks already differ.* Take one two-dimensional layer, $D_i=I$, one unit input per task, respectively $(1,0)^T$, $(3/5,4/5)^T$ and $(3/5,-4/5)^T$, and caps $1/2$. The lift $P=M=W=I/2$ works, so $B=1$. A rank-one output line with unit vector $(a,b)$ must have $a^2>=1/2$ by the first task. The smaller absolute projection of the other two inputs is
$ abs(abs(3a/5)-abs(4b/5)) <= max(3/5,4/(5 sqrt(2))) < 1/sqrt(2). $
Even the best projection onto the line violates a cap. The identity works, so $R=2$. This is the familiar three-group obstruction from fair PCA in calibration coordinates.

= 5. The last unit can be hard to decide
*Theorem 6.* Deciding whether $R=B$ is NP-hard even for two tasks with positive rational scalar teachers, unit inputs, equal caps, and the correct value of $B$ given.

*Proof.* Start with a Partition instance of $n>=1$ positive integers of sum $A$. Append $n$ zeros to form $w$ and set
$ v_j=(2 n w_j-A)/(4 n A), quad D_+=bold(1)+v, quad D_-=bold(1)-v, quad
  s=n+norm(v)^2. $
The encoding has polynomial length. The entries of $v$ sum to zero and have magnitude below one. A size-$n$ subset sums to zero in $v$ exactly when the corresponding original entries sum to $A/2$, with zeros available for padding.

For any $x$ the average loss is $norm(x-bold(1))^2+norm(v)^2$. The uniform test rules out fewer than $n$ active coordinates. Take any complementary pair of size-$n$ supports and put ones on the chosen support. Averaging these two fits gives expected loss $s$ for each task since $sum_j v_j=0$. Each weighting therefore admits one of the two, proving $B=n$.

A simultaneous fit of cost at most $n$ must attain equality in the average. Thus it has exactly $n$ zeros and ones elsewhere. With zero set $S$, its losses are $s plus.minus 2 sum_(j in S) v_j$. Both pass precisely for a balanced subset. Theorem 3 leaves $R=n+1$ in the negative case. $square$

This reduction from Partition gives no strong hardness or constant-factor inapproximability claim. The discrete choice survives even though the fit can freely change all selected coefficients.

#pagebreak()
= 6. Evidence a user can check
The reference program treats decimal tokens as rationals. A LoRA factor pair is interpreted as $D = alpha B_0 A_0$ with an explicit effective multiplier. Gram inputs must be positive semidefinite. The verifier computes exactly over these inputs, before any conversion to deployment precision.

*Lower bounds.* Each witness gives nonnegative rational weights. For the weighted oracle take independent pivot columns $J$ of $A$. The matrix $A_(J J)$ is positive definite on these indices and $K=Y_(: J) A_(J J)^(-1) Y_(: J)^T$ because all remaining columns obey the same dependencies in $A$ and $Y$. The empty case gives zero. The verifier isolates the real roots of the characteristic polynomial over the rationals, counts multiplicities and uses upper endpoints for gains. A strictly positive residual lower bound excludes the budget. At full rank this certifies conflict at every capacity. Failure to exclude does not certify feasibility.

*Upper bounds.* A submitted factorization is multiplied back out. Exact matrix ranks and all task residuals determine acceptance. A separate witness $(P,V)$ uses $M=P V$ and $W=V^T P V$. The verifier checks both contraction inequalities by rational elimination and checks the affine errors. A ceiling of this feasible trace bounds $B$ from above only. Theorem 3 can also supply an existential upper bound for $R$. The report distinguishes a stored merge from such a bound.

*Search.* Dense semidefinite optimization, weighted spectral fits and an optional enumeration of layer allocations propose witnesses. For two tasks, the difference of the two excess losses at an optimal fit is a supergradient of the concave weighted value. Bisection searches for a high lower bound. At an eigenvalue tie, one may need a rotation within the tied subspace. For example, take the identity teacher and two separate coordinate inputs with caps $1/2$. Projecting onto either axis fails. The line $(1,1)$ works. The program tries rotations and rational reconstructions, with no completeness guarantee. Theorem 5 concerns all weights, including those missed numerically.

== A controlled check of weighting and refitting
We generated 80 pairs per regime from independent Gaussian five-vectors normalized to unit length, seed 2761. Given $a,z$, normalize $z$, $a+z$ or $-a+z$ for the second teacher $b$. Inputs are one. On support $S$, the weighted fit has entries $b_j+p(a_j-b_j)$ on $S$ and zero elsewhere. Its errors are $f+c(1-p)^2$ and $g+c p^2$, with $f,g$ the omitted energies and $c=norm((a-b)_S)^2$. Clipping their crossing to an interval minimizes the worse error there. For $c=0$ both are constant.

We split at coordinate sign changes and solve all pairwise magnitude inequalities for each support, including isolated ties. This enumerates the weights where truncation can select it. Refitting lets $p$ range over the entire unit interval after selection. Exhaustive refitting over all supports gives the reference optimum by convexity or Theorem 5. Computations use rational arithmetic on the generated binary64 values and a $10^(-8)$ reporting threshold.
#pagebreak()
#let tbl(cols, ..cells) = {
  set text(size: 10.5pt)
  table(columns: cols, align: (x,y)=>if x==0 {left} else {right},
    stroke: none, inset: (x: 5pt,y: 4pt),
    fill: (x,y)=>if y==0 {rgb("cfe8e7")} else if calc.even(y) {rgb("f1f5f5")},
    ..cells)
}
#tbl((1fr,auto,auto,auto,auto),
  [*Misses at total rank two*],[Independent],[Similar],[Opposed],[All],
  [Weighted bound strictly below optimum],[57],[45],[58],[160],
  [Tuned truncation misses optimum],[57],[45],[58],[160],
  [Refit after selection misses optimum],[8],[5],[7],[20])
Across 240 pairs the median gap between the rank-two optimum and the worst weighted minimum was 0.00410 (maximum 0.11916). At rank three, tuned truncation still missed that rank-two bound 52 times and refitting missed it zero times. Against the stronger rank-three optimum the corresponding counts were 107 and 5. This is a diagnostic with instance-specific targets, not a failure rate for deployed systems.

= 7. A small deployment check
Using the 1,797-image handwriting sample in scikit-learn [13], split digits by parity. Each task predicts the integer quotient of the digit by two. Use 500 training and 128 calibration images per task and hold out the remaining 263 even and 278 odd images. Seed 674 fixes the split and initialization. Fit eight whitened principal coordinates on pooled training data. Each of two parallel linear branches maps four coordinates to five logits. Sum the branches. Train the shared base, freeze it, and train rank-two factors per branch separately on each task. Round features to multiples of $1/256$ and factors to multiples of $1/1024$. Use the task update energy as scale.

The initial cap of 0.75 on each relative squared error was infeasible even at full rank. A sensitivity sweep added 0.80 (also infeasible) and 0.85, 0.875, 0.90, with certified minimum ranks 4, 3, 2 respectively. Below, errors are the worse task's energy-normalized losses on each split. Accuracies are percentages on held-out images.

#tbl((1fr,auto,auto,auto,auto,auto,auto),
  [*Method*],[Rank],[Cal.],[Held],[Even],[Odd],[Merge ms],
  [Base],[0],[1.000],[1.000],[79.5],[77.7],[–],
  [Separate, parity known],[4 each],[0],[0],[93.9],[89.9],[–],
  [Mean then SVD],[2],[0.945],[0.905],[70.3],[65.8],[0.13],
  [Equal normalized weights],[2],[0.940],[0.902],[74.9],[68.0],[0.51],
  [41-weight search],[2],[0.898],[0.860],[73.0],[69.8],[11],
  [All splits, refit],[2],[0.897],[0.859],[73.0],[69.8],[38],
  [Certified at 0.90],[2],[0.898],[0.861],[73.4],[70.1],[427],
  [41-weight search],[3],[0.873],[0.844],[74.9],[67.6],[12],
  [All splits, refit],[3],[0.864],[0.836],[74.5],[68.0],[53],
  [Certified at 0.875],[3],[0.869],[0.837],[74.1],[69.8],[394],
  [41-weight search],[4],[0.838],[0.813],[73.8],[69.4],[12],
  [All splits, refit],[4],[0.835],[0.810],[73.8],[69.4],[64],
  [Certified at 0.85],[4],[0.847],[0.811],[74.9],[70.1],[400])

#pagebreak()
The grid uses global truncation at 41 equally spaced weights. The refit baseline uses 45 bisections per allocation. Both can meet the three attainable targets here. Certification adds evidence about smaller budgets and costs substantially more. Each unit stores nine scalars. Keeping two separate adapters costs 72 scalars and requires knowing the task. *All three certified merges trail the unadapted base on both tasks.* Small branchwise discrepancies need not preserve cancellation or classification margins.

One single-thread CPU run on Windows with Python 3.13 took 5.78 s for the entire handwriting script including imports, preparation (0.23 s), all searches and scoring, with about 188 MiB peak sampled process-tree RSS. Batch scoring from precomputed features took 124–137 microseconds for both held-out sets together (median of 15 per method). The scalar replay took 1.52 s and 20 MiB. These are indicative local costs, without a service stack, routing overhead or a language model.

= 8. Relation to earlier results and scope
LoRA [1] supplies the factor model. Net Utility [2, Eq. 2] uses a layerwise proxy and allocates a global budget across existing components. SLR-Merge [3, Thm. 1] gives a regularized single-layer weighted solution. Proposition 1 uses the same regression geometry with singular inputs allowed. Compress then Merge [4] compresses before combination. CT-Merging [5] studies common directions and residual scaling. FRA [6] budgets a fleet of separate adapters. Bit-rate bounds [7, Thms. 3–4] ask a different coding question.

The lift specializes Bertsimas, Cory-Wright and Pauphilet [8, Eqs. 6–7], especially their strengthened regression block. The dimension count is an application of Li and Xie [9, Lemma 1]. Related techniques include sparse-program rounding [10, Thm. 2.1] and fair PCA [11, Thms. 1.1 and 1.7]. The single-layer count follows the latter approach. Keeping separate blocks prevents artificial cross-layer mixing. The hardness argument is related to two-scenario robust selection [12]. Here the continuous fit is forced to a binary choice at equality. We claim an application of these tools, including the allocation-specific certificate and sharp examples, without a priority claim for the optimization machinery.

*Limits.* The guarantees concern frozen inputs and real updates. For instance, two scalar layers with base weights one, unit input and zero teacher updates can both change by $epsilon$ at calibration cost $2 epsilon^2$, while their composed output changes by $2 epsilon+epsilon^2$. Recomputing downstream activations changes the model of error. Unseen directions can be unconstrained. Rounding factors in deployment requires a new check. Dense SDP blocks and exact polynomial root isolation are for small instances. Folding a merge into dense weights need not accelerate inference.

*Formal verification.* For common finite dimensions, Lean derives the factorization, quadratic bound, spectral directions and loss inequalities from a feasible lift. Given trace budget $b in NN$, Lean proves the existence of a shared fit of cost at most $b+k-1$. Each weighting also admits its own fit of cost at most $b$. Lean stacks columns scaled by $sqrt(p_i)$ and compresses one loss as in Section 3. The weighted result also holds with separate caps.

Lean checks the scalar tight family and balancing identity. The test-to-lift direction of Proposition 2, including closedness and separation, remains on paper, as do trace attainment, unequal shapes, the weighted oracle, refined bounds and the full complexity argument.

*Disclosure.* OpenAI Codex assisted with the code, proofs and writing. The experiments are local reproductions and have not undergone external peer review.

#pagebreak()
= References
#let ref(n, body, url, label) = block(above: 1em, below: 1em,
  grid(columns: (2em,1fr), [#text(fill: teal, weight: "bold", str(n))], [#body #link(url)[#label]]))
#ref(1,[E. J. Hu et al. LoRA: Low-Rank Adaptation of Large Language Models. ICLR, 2022.],
"https://arxiv.org/abs/2106.09685","arXiv:2106.09685")
#ref(2,[A. Amballa et al. Not All Ranks Are Equal: Budget-Aware LoRA Merging Across Tasks. 2026.],
"https://arxiv.org/abs/2609.22237v1","arXiv:2609.22237v1")
#ref(3,[G. Aharoni and L. Wolf. Implicit Orthogonal Routing in LoRA Merging. 2026.],
"https://arxiv.org/abs/2612.16644v1","arXiv:2612.16644v1")
#ref(4,[Z. He et al. Compress then Merge: From Multiple LoRAs into One Low-Rank Adapter. ICML, 2026.],
"https://proceedings.mlr.press/v306/he26h.html","PMLR 306, 41212–41243")
#ref(5,[K. Ryum and J. Kang. CT-Merging: Consensus Directions and Task-Specific Scaling for LoRA Adapter Merging. 2026.],
"https://arxiv.org/abs/2607.20561v2","arXiv:2607.20561v2")
#ref(6,[S. Li and T. Voigt. LoRA on a Budget: Function-Aware Post-Hoc Compression for Adapter Fleets. 2026.],
"https://arxiv.org/abs/2610.36386v1","arXiv:2610.36386v1")
#ref(7,[S. Pathak and S. Garg. A Rate-Distortion Function for Model Merging. 2026.],
"https://doi.org/10.5281/zenodo.20503108","doi:10.5281/zenodo.20503108")
#ref(8,[D. Bertsimas, R. Cory-Wright and J. Pauphilet. A new perspective on low-rank optimization. Mathematical Programming.],
"https://doi.org/10.1007/s10107-023-01933-9","doi:10.1007/s10107-023-01933-9")
#ref(9,[Y. Li and W. Xie. On the Exactness of Dantzig-Wolfe Relaxation for Rank Constrained Optimization Problems.],
"https://arxiv.org/pdf/2210.16191v3#page=11","arXiv:2210.16191v3, p. 11")
#ref(10,[A. Askari, A. d’Aspremont and L. El Ghaoui. Approximation Bounds for Sparse Programs.],
"https://doi.org/10.1137/21M1398677","doi:10.1137/21M1398677")
#ref(11,[U. Tantipongpipat et al. Multi-Criteria Dimensionality Reduction with Applications to Fairness. NeurIPS, 2019.],
"https://proceedings.neurips.cc/paper_files/paper/2019/file/2201611d7a08ffda97e3e8c6b667a1bc-Paper.pdf","Proceedings PDF")
#ref(12,[A. Kasperski, A. Kurpisz and P. Zieliński. Approximating the min–max (regret) selecting items problem. Information Processing Letters.],
"https://doi.org/10.1016/j.ipl.2012.10.001","doi:10.1016/j.ipl.2012.10.001")
#ref(13,[E. Alpaydin and C. Kaynak. Optical Recognition of Handwritten Digits. UCI Machine Learning Repository, 1998. CC BY 4.0. Subset supplied by scikit-learn, repartitioned and transformed here.],
"https://doi.org/10.24432/C50P49","doi:10.24432/C50P49")
#v(6pt)
#line(length: 100%, stroke: 0.45pt + rgb("95b3ba"))
#text(size: 9.5pt)[Original text and tables licensed under #link("https://creativecommons.org/licenses/by/4.0/")[CC BY 4.0]. Cite by title, version and #link("https://github.com/Myles-Li/lora-merge-capacity")[repository]. Third-party materials remain under their own terms.]

# From task descriptions to linear text classifiers

*Literature review for Instant-SVM · 13 December 2026*

How much of the work of understanding a classification rule can we do once, before seeing the texts to classify? Instant-SVM imposes a particularly strict constraint. A description $p$ must yield a vector and a bias, and every task must use the same cached text embeddings.

$$
(w_p,b_p)=H_\theta(p), \qquad f_p(x)=w_p^\top\varphi(x)+b_p.
$$

With E5-base, the entire rule occupies 769 floats. That constraint makes three questions especially important. Can the compiler infer the relevant distinction from the description? Can one hyperplane express it in the frozen representation? Can the compiler place zero at a useful decision boundary without seeing labelled examples of the new task?

**The strongest case for the next experiment is to vary the rule while holding the texts fixed.** Recent retrieval studies use this design to distinguish instruction following from topic matching. It also gives Instant-SVM a way to test whether the generated classifier changes when it should and stays stable when only the wording changes.

This is a selective review of classifier generation, instruction following and retrieval. It includes 2026 preprints. Results from other domains motivate experiments here. The numerical comparisons for Instant-SVM come from the repository's saved runs.

## 1. What should the description generate?

[Elhoseiny, Saleh and Elgammal (2013), *Write a Classifier*](https://www.mohamed-elhoseiny.com/Write_a_classifier.pdf), studied how to predict visual classifiers for unseen categories from class descriptions. They explored regression, domain adaptation and a constrained formulation. The distinction matters when interpreting the [Instant-SVM baselines](../instant_svm/baselines.py). The ridge baseline tests one route from text to supervised weights. Its performance says little about the other formulations in that paper.

[Ba et al. (2015)](https://arxiv.org/abs/1506.00511) trained the text-to-classifier mapping end to end on visual classification outcomes. [HyperNetworks](https://arxiv.org/abs/1609.09106) supplied a general framework for learning one network that produces the parameters of another. [Text2Model](https://arxiv.org/abs/2210.15182) adds a particularly relevant idea. The descriptions of competing classes jointly determine the induced classifier. A good description of a positive class can leave its nearest rival unspecified. Naming the rival tells the compiler which differences matter.

Consider a detector for job postings. Separating postings from casual messages rewards recognising recruitment language. Separating fully remote postings from hybrid postings requires ignoring much of that language. An experiment inspired by Text2Model would give the compiler both the intended class and a named near-miss, then compare it with an equally detailed positive-only prompt. Both can still produce one plane.

### What the local comparisons establish

In the [v1 comparison](../README.md#results), regression onto supervised weights reached 0.896 AUC on five unseen tasks. The frozen-encoder head trained on classification outcomes reached 0.908, and the full fine-tuned model reached 0.943. The latter comparison changes several components. On OOD-40, [weight regression](../results/bench_wregress.json) and [conditional flow matching](../results/bench_wflow.json) reached 0.772 and 0.767, against [v2](../results/bench_hypernet_v2.json) at 0.857.

There is a geometric reason to expect these objectives to differ. Weight regression penalises deviations even in directions along which the observed texts barely vary. A loss on scores measures the effect of those deviations on examples. Conversely, a score loss can miss errors in regions absent from training. The evidence favours keeping classification outcomes as the main objective while improving the coverage of examples used to evaluate each rule.

## 2. Which computations can be reused?

Several lines of work share the cost of processing a task description across many examples. What remains to be computed for each example differs substantially.

| Research direction | What changes with the task | Consequence for a cached corpus |
|---|---|---|
| [E5](https://arxiv.org/abs/2212.03533) with a description as a query | Query vector | Reuse passage vectors. Similarity alone supplies no task-specific threshold. |
| [INSTRUCTOR](https://arxiv.org/abs/2212.09741) | The instruction conditions the embedding | Vectors must be recomputed when the instruction used to encode the corpus changes. |
| [Hypter](https://arxiv.org/abs/2101.00420) and [HINT](https://arxiv.org/abs/2212.10315) | Instructions generate task-specific transformer components | Instruction processing is shared. Each input still goes through the adapted model. |
| [Text-to-LoRA](https://arxiv.org/abs/2506.06105) and [SHINE](https://arxiv.org/abs/2602.06358) | A description or context generates low-rank updates | The updates are reusable across inputs. Applying them still requires the underlying model. |
| [Instant-SVM](../instant_svm/model.py) | The final direction and intercept | Reuse every text vector and apply an affine score. |

The adapter literature demonstrates that substantial task information can be compiled ahead of time. Its reported gains include the ability to change intermediate representations. That option disappears once the corpus vectors are fixed. For Instant-SVM, a useful diagnostic is to fit a supervised linear model on those same vectors and ask where it succeeds.

### Evidence from the frozen representation

The following are macro-average canonical AUCs over ten tasks per group, computed from the [v2 predictions summary](../results/bench_hypernet_v2.json), [cross-encoder summary](../results/bench_cross_e5base.json) and [five-fold supervised results](../evals/ood_v2/oracle.json). The first two models receive no labels from the task. The supervised model has access to labels in each training fold.

| OOD-40 group | Instant-SVM v2 | Cross-encoder | Supervised linear SVM |
|---|---:|---:|---:|
| Workplace | 0.941 | 0.955 | 0.942 |
| Other genres | 0.754 | 0.827 | 0.903 |
| Tone and stance | 0.926 | 0.963 | 0.862 |
| Compositional logic | 0.807 | 0.654 | 0.974 |

The supervised result is a small-sample reference. Tone illustrates why it cannot serve as a ceiling. For logic, however, it shows that a linear rule can often separate the supplied examples. On *bug report excluding crashes*, the difference is 0.526 versus 0.916. On *NOT about weather*, it is 0.606 versus 1.000. A larger prompt encoder and a [four-plane mixture](../results/bench_hypernet_k4.json) both stayed within 0.005 AUC of v2 overall in single runs. The mixture implements a soft OR, so this experiment leaves open what an explicit exclusion operator could accomplish.

A related retrieval study, [*Beyond Dimensionality* (2026)](https://arxiv.org/abs/2603.29519), finds that distribution shift and the mismatch between similarity and relevance can explain apparent single-vector limitations. It also finds that specialisation can damage performance on earlier tasks. The corresponding safeguard here is to track workplace and tone performance while improving genres and logic.

## 3. Teach the distinction by changing the instruction

[FollowIR (2024)](https://arxiv.org/abs/2403.15246) evaluates how rankings change when relevance instructions change. A model can retrieve documents about the right subject and still ignore the user’s restriction. The pairwise evaluation makes this visible even when aggregate retrieval metrics look good.

[*Natural Hard-Negative Mining from Positives* (2026)](https://arxiv.org/html/2610.36900v1) turns that observation into training data. The authors find alternative instructions under which a previously relevant passage becomes a useful negative and another passage becomes relevant. Their ablations on instruction-following retrieval identify the original positive as an important source of contrast. This design controls for writing style because the passage itself stays fixed.

[*When Hard Negatives Hurt* (2026)](https://arxiv.org/html/2606.01304v1) identifies a complementary risk. Generated negatives can drift away from the distinction of interest, or their style can reveal how they were generated. The paper constructs negatives by violating individual requirements and investigates shortcuts tied to generation source. The experiments use one backbone, so the magnitude of the effect on E5 remains uncertain.

Together, these papers suggest generating a labelled matrix of related rules and shared texts. A small illustrative family follows.

| Text | Reports a bug | Reports a crash | Reports a bug excluding crashes |
|---|:---:|:---:|:---:|
| “The app closes every time I upload a photo.” | Yes | Yes | No |
| “The receipt lists the same charge twice.” | Yes | No | Yes |
| “Please add a receipt export button.” | No | No | No |

The first row tests whether the exclusion has an effect. The second tests whether the effect is selective. The third guards against solving the task by predicting the complement of *crash*. Split entire families before training so shared texts and related prompts cannot span training and evaluation.

### A confound in the current training recipe

The [synthetic data loader](../instant_svm/datasets_builder.py) stores a full task idea in `phrase`. The [training sampler](../instant_svm/train.py) places that value in templates written for short concepts. All 200 ideas in the [held-out phrasing file](../evals/phrasings_heldout.jsonl) begin with “Detect”. Inserting the first into a negation template gives “Detect when a piece of text is NOT about Detect when a message offers or requests an available parking space.”

There is a label issue even after repairing the grammar. A message can discuss parking without offering or requesting a space. It satisfies the complement of the original predicate but fails an “unrelated to parking” instruction. The default sampler selects OR augmentation with probability 0.20 and negation with probability 0.05. Those probabilities describe exposure to the augmentation paths. The fraction of malformed training prompts remains unmeasured.

A clean first ablation would compare the original recipe, augmentation disabled, and semantically checked compositions at the original sampling rates. Keep the optimiser, step budget and seeds matched. This isolates the value of repairing the prompts before expanding the dataset.

## 4. When should two classifiers agree?

[Contrastive Instruction Tuning (2024)](https://arxiv.org/abs/2402.11138) uses paraphrases to bring equivalent instruction–example representations closer and separate distinct ones. [DEO (2026)](https://arxiv.org/abs/2603.09185) decomposes retrieval queries into positive and negative components and optimises the query embedding at inference time. The two approaches suggest different constraints for a classifier generator.

| Relationship | Desired behaviour on shared examples | Candidate test |
|---|---|---|
| Equivalent wording | Preserve scores or decisions | Agreement and worst-phrasing F1 |
| Exact complement | Reverse decisions except at ties | Fraction of non-tied scores with opposite signs, alongside accuracy |
| Narrower rule | Remove only the excluded positives | Accuracy on changed and unchanged labels separately |

For a true complement, negating both $w$ and $b$ reverses every nonzero score. This gives a useful diagnostic without retraining. Compile the affirmative rule, invert its score, and compare it with direct compilation of the negated instruction. A large gap implicates interpretation of the instruction. Poor performance for both points toward the affirmative rule or the representation.

For training, one could penalise the squared difference between paraphrase scores and the squared sum of scores for verified complements. Both penalties admit the all-zero solution on their own, so retain the supervised classification objective. Score equality is also stricter than decision agreement. Measure whether it improves accuracy over a weaker sign or ranking constraint.

For an exclusion, subtracting a scaled second plane preserves the deployment format. It cannot in general express the intersection of two half-spaces. Compare it with a two-plane reference using the minimum of the inclusion score and the negated exclusion score. This measures the cost of requiring one plane. DEO supplies motivation for decomposition, while its retrieval gains leave the one-plane classification question open.

## 5. Distil rankings and evaluate the decision boundary separately

[Hofstätter et al. (2020)](https://arxiv.org/abs/2010.02666) transferred ranking behaviour across architectures by matching differences between teacher scores. For Instant-SVM, let $T$ be the existing cross-encoder and let $x^+,x^-$ be a positive and a hard negative for the same prompt. A candidate auxiliary loss is

$$
\mathcal L_{\mathrm{pair}} =
\big[(f_p(x^+)-f_p(x^-))-(T(p,x^+)-T(p,x^-))\big]^2.
$$

The intercept cancels. This objective cannot directly teach the student where to place zero. Keep the labelled pointwise loss and compare an unrestricted teacher with a teacher used only on correctly ordered training pairs. The cross-encoder's advantage on genres and weakness on logic make indiscriminate transfer risky.

The [v2 results](../results/bench_hypernet_v2.json) contain a useful example. The database connection failure task achieves 0.830 AUC and 0.087 F1 at zero. Inspecting signed score distributions would show whether an intercept shift can recover useful precision and recall. AUC alone cannot answer that question.

[Guo et al. (2017)](https://arxiv.org/abs/1706.04599) study probability calibration and find temperature scaling effective in several settings. Dividing a margin by a positive temperature preserves its sign. Consequently, temperature scaling alone cannot change F1 at zero. An intercept correction can. Instant-SVM already subtracts the projection of the background mean from the bias. A natural follow-up is to measure whether that global correction leaves systematic errors by genre. Estimate any new correction on development tasks and report target-labelled threshold fitting separately as a diagnostic.

## 6. Experimental priorities

| Order | Comparison | Primary evidence to look for |
|---|---|---|
| 1 | Original, disabled and repaired composition augmentation | Better performance on verified complements and exclusions without losing affirmative accuracy |
| 2 | Independent tasks versus shared-text families at matched training cost | Better decisions on examples whose labels change, with stable performance on unchanged examples |
| 3 | Label supervision alone versus paraphrase and complement penalties, added separately | Better worst-phrasing F1 and fewer incorrect negations |
| 4 | No teacher, full teacher and filtered pairwise distillation | Improved genre AUC without a decline in logic |
| 5 | Existing background correction versus a learned intercept correction | Improved F1 at zero and hard-negative rejection at comparable recall |

Use a development set for model selection and reserve a fresh, independently authored test set for the final comparison. [OOD-40](../evals/ood_v2/README.md) was generated by a different model from the training generator and has already informed these hypotheses. It remains valuable for regression testing. Include real texts where possible and keep all variants of a task together when estimating uncertainty. Report paired differences across task families and variation across training seeds separately.

The decisive result would be a model that changes its decision on the right examples when a constraint is added, preserves decisions under equivalent wording, and still deploys as a single affine score over the existing cache.

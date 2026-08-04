# Generalization test protocol

`data/generalization_test_draft.json` is a human-review draft. Do not run an
NL2PLN program or optimizer against it before it is reviewed and frozen.

The draft contains 30 examples and 59 questions across 30 tagged phenomena.
It was written after inspecting `data/all.json` and the learned GEPA prompt, so
it deliberately tests transfer away from their concrete entities and wording.
It is not independent evidence until a human checks the intended semantics and
freezes the file before the first scored run.

## Review and freeze

1. Review every sentence, question, expected answer, and constraint for a
   single defensible intended meaning. Ambiguous examples must explicitly say
   which readings and confidence ordering are acceptable.
2. Make all corrections before examining any model output on the draft.
3. Rename the approved file to `data/generalization_test.json` and commit that
   rename separately. The resulting Git blob identifies the frozen test set.
4. Evaluate the baseline and the already-trained GEPA pilot once and save the
   aggregate and per-phenomenon results.
5. Do not use per-example test failures to edit or select prompts. Prompt
   distillation must use `data/all.json` and a separate development set.
6. Run the frozen test again only for a final candidate selected without test
   feedback. Report the in-sample score, frozen-test score, and their gap.

The bootstrap-generated holdout may be used as an auxiliary development or
stress suite after auditing its older representation constraints. It is not a
substitute for this human-reviewed test set.

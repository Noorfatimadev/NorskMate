# NorskMate tutor benchmark (Bokmål learner errors)

80 minimal pairs in 14 error categories that are typical for learners of Norwegian
(V2 word order, placement of *ikke*, subordinate clause order, adjective agreement,
definiteness, noun gender, verb tense, *å* with infinitives, prepositions, *sin*,
pronouns and reflexives, plurals, formal subject *det*, word choice).

Each line in `tutor_pairs_nob.jsonl` has: `id`, `category`, `incorrect`, `correct`,
and `explanation` (the grammar rule in English, for use as tutor feedback).

## Two sets
- `tutor_pairs_nob.jsonl` (80 pairs, 14 categories): basic learner errors in short sentences.
  The 1.6B M4 model already gets all of them right, so it mostly works as a sanity check.
- `tutor_pairs_nob_hard.jsonl` (73 pairs, 13 categories): longer sentences and subtler errors
  (V2 after a subordinate clause, adverbs in long subordinate clauses, indirect questions,
  agreement at a distance, fixed determiner forms, less common genders, tense in context,
  fixed prepositions, sin with du/vi, reflexive verbs, da/når, om/hvis, enn/som, split compounds).

## Evaluation
Three tests per pair, all reported per category:
- `pair_sum` / `pair_norm`: the correct sentence gets a higher log-probability than the
  incorrect one (summed / per-token normalised).
- `locate_top1` / `locate_top2`: given only the incorrect sentence, the word with the highest
  surprisal (or one of the top two) is the erroneous word. Error words come from a word diff
  between the incorrect and correct sentence.
- `correct_exact`: with a 4-example prompt (`Feil: ... / Riktig: ...`) the model's greedy
  correction matches the reference exactly.

The pair test saturates quickly (the 1.6B M4 model gets 100% on both sets), so the
localisation and correction tests are the ones that separate models.

    sbatch eval_tutor.slurm /cluster/projects/nn12345k/teams/tnn/m4_base_model/hf

Hard set: `sbatch eval_tutor.slurm MODEL_DIR results/NAME_hard tutor_pairs_nob_hard.jsonl`

Results go to `results/<model>_summary.json` and `results/<model>_pairs.csv`.

## Notes
- The sentences should be checked by a native speaker; new pairs can be added in the same format.
- This complements NoCoLA (real learner errors) with a small, controlled set where each
  category can be inspected separately, and the explanations can later be used to test
  whether the instruction-tuned model gives correct feedback.

# Phase 10 Reproducibility Checklist

Generated 2026-11-28 02:07 UTC by `scripts/phase10_reproducibility.py`.

## 1. Environment used for Phase 10

- [x] Python 3.13.7 (Windows AMD64)
- [x] pandas 3.1.1
- [x] numpy 2.5.4
- [x] scikit-learn 1.9.1
- [x] scipy 1.18.1
- [x] matplotlib 3.11.2
- [x] No GPU, network or API key needed: every Phase 10 script reads only saved files.
- [ ] **To do (team):** on the Windows machine that produced the Phase 1–9 results, run `python scripts/capture_environment.py` and commit the JSON it writes to `results/environment/`. The midterm versions were never logged.

## 2. Randomness

- [x] Seed 42 everywhere: bootstrap resampling (`numpy.random.default_rng(42)`), logistic regression `random_state`, annotation-sheet sampling and shuffling.
- [x] Bootstrap sizes: 2,000 (matched comparison), 500 (corpus-scale topic × claim changes).
- [x] LLM inference used temperature 0 (Qwen via Ollama: `num_ctx=4096, num_predict=220`; Gemini: `temperature=0`, 30 s timeout). Gemini temperature-0 output is not guaranteed to be bit-identical across API versions.

## 3. Models and prompts (saved predictions reused; nothing re-run)

| Run | Model identifier | Code | Prompt source | Examples |
|---|---|---|---|---|
| Qwen zero-shot | `qwen2.5:3b` (Ollama tag) | `scripts/phase5_llm.py --mode zero-shot` | `TOPIC_SYSTEM`, `CLAIM_SYSTEM` constants in the script | none |
| Qwen few-shot | `qwen2.5:3b` | `scripts/phase5_llm.py --mode few-shot --k 3` | same + first 3 rows of the dev files | `results/phase5/split/dev_topics.csv`, `dev_claims.csv` (pilot papers; disjoint from the 64/128 set, checked by the script) |
| Gemini zero-shot | `gemini-3.1-flash-lite` | `scripts/phase5_gemini.py --model gemini-3.1-flash-lite` | instructions in the script | none |
| TF-IDF + LR | scikit-learn | `scripts/phase10_matched_evaluation.py` | — | fitted on the 50 Phase 3 pilot papers only |
| Rule lexicon | — | `scripts/phase4_baselines.py::classify` (imported, unchanged) | — | — |

- [~] The exact command lines for the three Phase 6 LLM runs were not saved. README §7 (Workflow B, step 6c) gives **reconstructed** commands inferred from script arguments and output folders. **To do (team):** confirm them against shell history.
- [ ] **To do (team):** the Ollama model digest was not recorded. `scripts/capture_environment.py` captures it automatically when run on the machine with Ollama installed.
- [ ] **To do:** save raw model text *before* schema validation (see `error_analysis/error_summary.md` §3).

## 4. Frozen reference check

- [x] papers: manifest `5bda5f1bf8c69115…` — raw file `5bda5f1bf8c69115…`, CRLF-normalised `5bda5f1bf8c69115…` → content matches: **True**
- [x] sentences: manifest `846a5e3df049fede…` — raw file `846a5e3df049fede…`, CRLF-normalised `846a5e3df049fede…` → content matches: **True**
- Note: the raw hashes differ only because the checkout has LF line endings. Adding `.gitattributes` (`*.csv -text`) stops Git from rewriting line endings in future.

## 5. Input hashes (SHA-256)

| File | SHA-256 |
|---|---|
| `results/cleaned_corpus.csv` | `fa0e5be03d360c0ba8c0508552aca7cf6d7c0953749d0f2160a796f3abc84d33` |
| `results/phase6/independent_annotation/papers_for_review_annotated.csv` | `5bda5f1bf8c69115154b2085ba4347b1f4fce815b4265f8c203910475fec7376` |
| `results/phase6/independent_annotation/sentences_for_review_annotated.csv` | `846a5e3df049fede5921b21ffe16664a4188827de9ae11f2a7b992addc0c394a` |
| `results/phase6/independent_annotation/annotation_manifest.json` | `72518de28c33fdbebbbbe9cddbe16caca334f7c25f4967aae16ad5aa20b5cd1a` |
| `results/phase3/topics_reviewed.csv` | `aee88fe9e554a6fe262be5ef832014691b1bf92f708ec0f4f8678b9d9e88366b` |
| `results/phase6/papers_to_annotate.csv` | `0d9798e38aa26c9eda14bcaf86b2a503c42b7422bc9698433b90a7f2bd730cc5` |
| `results/phase6/sentences_to_annotate.csv` | `87520f007044d18104a9ffa36448d836262d1af28bb0e87dfd80073691660d2d` |
| `results/phase7/period_comparison.csv` | `c9521c14132d8af9e2b738288d3a2a4ed313ae2cbf5f4f7438db42fb43369295` |
| `results/phase7/topic_keyword_trends.csv` | `f6f81db329d30d0ffcc3ecef10cd45ebe7ce9fc166ae75fe4fd4fb2afb14cf93` |
| `results/phase7/claim_cue_trends.csv` | `c00f61a9b1622494c63bd625ea43a4e7f617accba005f1f9ea671199dbb49414` |
| `results/phase8/venue_sensitivity.csv` | `11b12509242dcd44f5636ea41dc92de6c09e994e37b651c3bcd4c591f7a79a15` |
| `results/phase9/independently_verified_metrics.csv` | `2a7fae6a2b09d4909464e6a8e879638b70103628ae3297194e04d08152d6f7be` |
| `results/phase6/qwen_zero/zero-shot/qwen2.5_3b/qwen_zero_topic_predictions.csv` | `ddb41da803cd7dcf721f19a5c0c84dd219b2360b63135c52208275e9540e7bc2` |
| `results/phase6/qwen_zero/zero-shot/qwen2.5_3b/qwen_zero_claim_predictions.csv` | `99905a0785bbb3f8b3b38e95ad63ca0b8c855519b5cfa724addaeb7855dc6392` |
| `results/phase6/qwen_few/few-shot/qwen2.5_3b/qwen_few_topic_predictions.csv` | `8ed5bc88d3aeaabe76a3e217354980759c6517232f9b7d60ed9f8f2bde17f0bb` |
| `results/phase6/qwen_few/few-shot/qwen2.5_3b/qwen_few_claim_predictions.csv` | `c6cd9981599c981c2dd98f78524f1dc2863adb14a1f4970c1d42363b0861aa34` |
| `results/phase6/gemini_zero/gemini-3.1-flash-lite/gemini_zero_topic_predictions.csv` | `4fd3cf1bf08be9182c2e280c47b9148aa486337061e2000f5bc0f81010b792a9` |
| `results/phase6/gemini_zero/gemini-3.1-flash-lite/gemini_zero_claim_predictions.csv` | `efe63e2244630d799f573b637390912ec03e21d08947a146b01e580e7cf175ad` |
| `results/phase10/annotations/reference_v2_papers.csv` | `57b7f2c4c15b5d3c12b01f6c5fa2f6885ab96378e66ba0e30cdee7717ae202e4` |
| `results/phase10/annotations/reference_v2_sentences.csv` | `b8469546b36362a0ffe89830b00ba308a51c60f8bec2bdef6bacdd57e67c4a3d` |
| `results/phase10/annotations/reference_v2_manifest.json` | `97d8795663763e73fe35140c4a5f5824cca045a5a3d53230fddff6cdc3735e17` |
| `results/phase5/split/dev_topics.csv` | `bfedd2682d35842b633db5d8166f38b8bddb4b8c8d59b3eee7d826bca1d5e57a` |
| `results/phase5/split/dev_claims.csv` | `85e806398ebda86f7b7e4a80ff9de5b4948e2e73d9d0790e26c1ae5729ab912e` |
| `results/phase10/llm_v2/qwen_zero/zero-shot/qwen2.5_3b/topic_predictions.csv` | `1e03a7d973293e13fac3ec49257bcf08990716df3c1910f200346e79f89bab1b` |
| `results/phase10/llm_v2/qwen_zero/zero-shot/qwen2.5_3b/claim_predictions.csv` | `83ef83e0a93c4f7dac738649e4c635ba7f9c3bffab81bc332f65271278152bb8` |
| `results/phase10/llm_v2/qwen_few/few-shot/qwen2.5_3b/topic_predictions.csv` | `c9593a69f643bd7ae5e414c8d396cefcce442925233e3c9efa58b3303ae299e4` |
| `results/phase10/llm_v2/qwen_few/few-shot/qwen2.5_3b/claim_predictions.csv` | `7ffdd1ae417ab82f3efd1149a91974787a68541316ea54a24b3a71f018119bb4` |

## 6. Phase 10 commands (run from repo root, in this order)

```bash
python scripts/phase10_annotation_review.py build        # refuses to overwrite filled sheets
python scripts/phase10_annotation_review.py agreement
python scripts/phase10_matched_evaluation.py
python scripts/phase10_topic_claim_analysis.py           # ~40 s
python scripts/phase10_temporal_robustness.py            # ~60 s
python scripts/phase10_error_analysis.py                 # needs matched_evaluation outputs
python scripts/phase10_reproducibility.py                # writes this file
```

Built-in checks that make each run fail loudly:
- the frozen reference files match the manifest;
- the Phase 9 verified LLM metrics are reproduced to within 1e-6;
- the Phase 7 annual keyword counts are reproduced exactly;
- there is no paper-ID or title overlap between TF-IDF training papers and evaluation papers;
- the reference labels inside each saved prediction file equal the frozen reference.

## Expanded v2 evaluation

- [x] Expanded frozen reference manifest verified.
- [x] Reference contains 400 papers and 700 sentences.
- [x] Both Qwen configurations evaluated on identical items.
- [x] Expanded error analysis completed.
- Labels are AI-assisted and human-reviewed by one annotator.
- Independent inter-annotator agreement was not established.
- Expanded Gemini inference was discontinued due to API reliability issues.
- Historical Gemini results are retained separately.
- Temporary backups and incomplete experiments are excluded from final output hashes.

### Reproduce expanded evaluation from saved predictions

```bash
python scripts/phase10_matched_evaluation.py --reference v2 --qwen-only
python scripts/phase10_topic_claim_analysis.py --reference v2
python scripts/phase10_error_analysis_v2.py
python scripts/phase10_reproducibility.py
```

## 7. Output hashes (SHA-256)

| File | SHA-256 |
|---|---|
| `results/phase10/annotations/ai_annotation_review_queue.csv` | `d994e3cf63a461b8fdc6811cb957244e08483394659a13a56a277664bc977ae8` |
| `results/phase10/annotations/annotation_agreement.csv` | `e13977293d190300d5dc74e78f3e7ce0e4029438685c1413df094f5f9508c8e1` |
| `results/phase10/annotations/annotator_A_papers_ai_draft.csv` | `760f24d11452db867a401ea607862f167831c0b4ddd64a3d8161ffd74862d4cf` |
| `results/phase10/annotations/annotator_A_papers_blind.csv` | `117deac5130c57ccb6b0d0ec527a73cf4c7deb706e842d18791d9f6af4a20216` |
| `results/phase10/annotations/annotator_A_sentences_ai_draft.csv` | `89d27ee99f87d3b6526687ac90fcc6ba4c2a6512827e14f6f8f7aaf98c4b0bf1` |
| `results/phase10/annotations/annotator_A_sentences_blind.csv` | `17f77751eebb3b18e648eb5503ed4385ccdb85b5b0b784766324659bc019b984` |
| `results/phase10/annotations/annotator_B_papers_blind.csv` | `7d079f3ef87f144d2cfa611c22e4b197bfd5adf65c0ff8539100877a142cbd14` |
| `results/phase10/annotations/annotator_B_sentences_blind.csv` | `ec7a130422b8ada60df78306fc119cae07c17f0acabab41923a74cf67a0dd107` |
| `results/phase10/annotations/build_summary.json` | `8eadabb354bb639f90733a1813a2c33a2f7086575e5b558f0b13197df65f21c5` |
| `results/phase10/annotations/papers_reviewed_v2.csv` | `0e82d964a62b1b3f53d21f647bd487288a031949766eb608f0f21c5554916125` |
| `results/phase10/annotations/reference_v2_manifest.json` | `97d8795663763e73fe35140c4a5f5824cca045a5a3d53230fddff6cdc3735e17` |
| `results/phase10/annotations/reference_v2_papers.csv` | `57b7f2c4c15b5d3c12b01f6c5fa2f6885ab96378e66ba0e30cdee7717ae202e4` |
| `results/phase10/annotations/reference_v2_sentences.csv` | `b8469546b36362a0ffe89830b00ba308a51c60f8bec2bdef6bacdd57e67c4a3d` |
| `results/phase10/annotations/sentences_reviewed_v2.csv` | `4cd50cbdbc0300852efc19e9ec86873d46742b926f76e73439754d2417fb0566` |
| `results/phase10/comparison/claim_per_class_metrics.csv` | `c316dd3c885a84e756fa69138884c9b7c6cf9c2648864b9aa63f0e202fede116` |
| `results/phase10/comparison/eval_set_manifest.json` | `3945430632c5526bc8fb21094049e9e49f099bb57ad813f2a587c3ea0f46290d` |
| `results/phase10/comparison/final_model_comparison.csv` | `c3a93166a1959872730459d4963533eddd778cc7fd3f317b7ece70e8baa35dee` |
| `results/phase10/comparison/paired_bootstrap_differences.csv` | `29ae945944951e55274c572a67f29e609ab5273d8ea7278a6defab72619e3967` |
| `results/phase10/comparison/rule_claim_predictions.csv` | `79be03e2f3444a4944eb85af8588b918732a2886bc7527f294328f78f96d1c3b` |
| `results/phase10/comparison/run_summary.json` | `b30be4e5c61e87b87d121c0b27faf14df8b5aeb4c0e6de633421321220dab458` |
| `results/phase10/comparison/tfidf_topic_predictions.csv` | `c30cbebcb4bd24f22b6ff740717e7e347d3cb4ab795d24e76d569036cb7e806f` |
| `results/phase10/comparison/topic_per_class_metrics.csv` | `4db0dbe07bea16b158fd473f46f6bb3e3aa6d6b643f904f5409c30b861134817` |
| `results/phase10/comparison_v2_qwen_only/baselines_full_v2.csv` | `461c508eb4fcd6fb1baf866f72d850226e4ab4408abb4844285eee4fb7e3fd30` |
| `results/phase10/comparison_v2_qwen_only/claim_per_class_metrics.csv` | `317d569858595b045500e70e15df68e63fc9f63080d8e8ea87e716011e90b2ab` |
| `results/phase10/comparison_v2_qwen_only/eval_set_manifest.json` | `dbea11203dc016460d8fa92c0c6579713995c3264a4dcccd4df8b1cd05a54451` |
| `results/phase10/comparison_v2_qwen_only/final_model_comparison.csv` | `74709dc7374ef271719c08ea3c9390e7d73f91e9baf3cde0860b1ea292a15e90` |
| `results/phase10/comparison_v2_qwen_only/paired_bootstrap_differences.csv` | `9a20c517fe9bac87975bfe8da62c35c3ece7496340a04a8a89e3aea28e95bb38` |
| `results/phase10/comparison_v2_qwen_only/rule_claim_predictions.csv` | `e50cf458ea55120c9091e36c26cdcccc7b85fa9288525cd6d95c492fcd843491` |
| `results/phase10/comparison_v2_qwen_only/run_summary.json` | `5ddc8673fff52d3248c12881d673f3977659879914b9bab651c68a26bb91a30e` |
| `results/phase10/comparison_v2_qwen_only/tfidf_topic_predictions.csv` | `f0c586da1b80aad6fcf3af287523b40bbac5135979c4ca97e32d045e9faa9889` |
| `results/phase10/comparison_v2_qwen_only/topic_per_class_metrics.csv` | `bae18894b3add2e7d8d77aaf79291633b36638ee37a5a2dda8ea262ebc107379` |
| `results/phase10/error_analysis/claim_items_all_llms_wrong.csv` | `f47750a9c9889cc3448245d4ebd44aab9f22fc7b68718b63e46c80ead45e8ec7` |
| `results/phase10/error_analysis/error_cases.csv` | `256662a3485fd60f88eee165206a93a616748316c5567ca37711d2cd91888208` |
| `results/phase10/error_analysis/error_summary.json` | `9781519d8a0328653bf0ea1ee376ba96e9eea0108ee02dcbff38ffc726f12712` |
| `results/phase10/error_analysis_v2_qwen_only/claim_both_models_wrong.csv` | `984f374bb0519d301df98090296f62af65c228c3a023e7e4a471cd5c4ebd3465` |
| `results/phase10/error_analysis_v2_qwen_only/claim_error_details.csv` | `ce152fdd8a973ec59859c1697a868ec297d5f43af68e4f17c89a7d00bef4a5d8` |
| `results/phase10/error_analysis_v2_qwen_only/claim_error_summary.csv` | `227f6cbb48cd994b7890a27492e86e8b6f627de7e5c4d79635f2796656b165f3` |
| `results/phase10/error_analysis_v2_qwen_only/claim_misclassification_patterns.csv` | `b129fa89bb22694e6f9ba8bdfdfc2e85ef722ed722b9c2117515e1c5ba9a3812` |
| `results/phase10/error_analysis_v2_qwen_only/error_analysis_summary.json` | `989f1b287c141136257e24a3ff634e5c358553ee8c66da8a7044503703ac0bcd` |
| `results/phase10/error_analysis_v2_qwen_only/few_shot_error_comparison.csv` | `01042984215baa72d34e9307c6598a36341f801834ff4879869c44e0b46e6165` |
| `results/phase10/error_analysis_v2_qwen_only/topic_both_models_wrong.csv` | `fa4270b42c261c7941aaeca830eba55f9748483ae7660094a6a970ff3a237603` |
| `results/phase10/error_analysis_v2_qwen_only/topic_error_details.csv` | `837023ee1d1ffe142f21ab70b325e53c643aea5f9a30ce7de6babb4ed44a8103` |
| `results/phase10/error_analysis_v2_qwen_only/topic_error_summary.csv` | `98653edf890ff1411ee44c84a74706e2b98c6e7cde770d2162a22d44d4c0cc4f` |
| `results/phase10/llm_v2/qwen_few/few-shot/qwen2.5_3b/claim_predictions.csv` | `7ffdd1ae417ab82f3efd1149a91974787a68541316ea54a24b3a71f018119bb4` |
| `results/phase10/llm_v2/qwen_few/few-shot/qwen2.5_3b/metrics.json` | `f37bb879999aa2e687b47fb526d60e9193b1f1f67df8dbb8b4a571b80e74f54d` |
| `results/phase10/llm_v2/qwen_few/few-shot/qwen2.5_3b/topic_predictions.csv` | `c9593a69f643bd7ae5e414c8d396cefcce442925233e3c9efa58b3303ae299e4` |
| `results/phase10/llm_v2/qwen_zero/zero-shot/qwen2.5_3b/claim_predictions.csv` | `83ef83e0a93c4f7dac738649e4c635ba7f9c3bffab81bc332f65271278152bb8` |
| `results/phase10/llm_v2/qwen_zero/zero-shot/qwen2.5_3b/metrics.json` | `110a5672d6aff5a1509c3334a87a39c2f82fe1333f81b04297e50aff6b67c75a` |
| `results/phase10/llm_v2/qwen_zero/zero-shot/qwen2.5_3b/topic_predictions.csv` | `1e03a7d973293e13fac3ec49257bcf08990716df3c1910f200346e79f89bab1b` |
| `results/phase10/temporal/annual_per_sentence_claim_cues.csv` | `a91915983d0233df6bcab6f86a0807fb55d37f9ec2246b05e64efd803c608b17` |
| `results/phase10/temporal/annual_trends.csv` | `71c9bb2036e4fcfe1c76065cd9beded4acd430816a63973a098e8afb59394e07` |
| `results/phase10/temporal/length_adjusted_claim_cues.csv` | `6f029154325676073b2869778edcca49ac7d078fc866312d9e786385a74b304f` |
| `results/phase10/temporal/period_comparison_bh.csv` | `9a8d52cf521da5a6f4e73980a8f43530f51358239ce7529dff0e429c369dd8c0` |
| `results/phase10/temporal/run_summary.json` | `a88a495dc885ba6dd07f4c02f4b0502c29a380f2d75e33f6cfbf23e7df10b506` |
| `results/phase10/temporal/venue_adjusted_trends.csv` | `329d94524819c1f532ffd0117c255bac3037faa0e925696565f95e55391b3839` |
| `results/phase10/temporal/venue_family_weights.csv` | `feef76c24269f33d9dc7b94461e42744a2b3af929344cf2a7189e9f82b4f2449` |
| `results/phase10/temporal/within_family_changes.csv` | `a49933ff95e963d693186d4b36c76f7e0296e5aa9dfd0c10d33b3d639b5e58bf` |
| `results/phase10/topic_claim/predicted_topic_claim_distribution.csv` | `c1b0ce61a26d142eaf7387a7372003fc71d6be5925b00a95dbd6538b7218a66f` |
| `results/phase10/topic_claim/reference_exploratory_tests.csv` | `5db1eda8705e2154a6a75a4f0b207a842bdf00accbdaae8814adbd0ceb99edcb` |
| `results/phase10/topic_claim/run_summary.json` | `b79dc767eda48231cae7899ec04b2176ed74fed4d2a9bb72e3db842485e9cab5` |
| `results/phase10/topic_claim/topic_claim_distribution.csv` | `f9b16f99033257d6a284574deae34860f857304564d4bfeefe789a7fe38ac8bc` |
| `results/phase10/topic_claim/topic_claim_joined.csv` | `12168d333024b30df0968594cd9eadac72684119c09b9f2dcf7df53d77ef6076` |
| `results/phase10/topic_claim/topic_claim_largest_changes.csv` | `e455d7b04e9fe521e97cfce8e5066322901103f6b600a17205ec22038624e061` |
| `results/phase10/topic_claim_v2/reference_exploratory_tests.csv` | `adec2b732c8ddce9630ec89baa7d2be5c21ef4ca05f3e7010f9216d0f886082a` |
| `results/phase10/topic_claim_v2/run_summary.json` | `bddc36853fb713368606db07c0fdac40cf79964fe87dbf51118c49e51360db68` |
| `results/phase10/topic_claim_v2/topic_claim_distribution.csv` | `fa6971636565dfa2464dd9b3a4334effc2cf4bcf2606a8f3b9afa8b804d9366e` |
| `results/phase10/topic_claim_v2/topic_claim_joined.csv` | `2c7dc7e9613a5216621319397f1fcdf8e6affd85c8d5d757c5a963a4ec102804` |
| `results/phase10/topic_claim_v2/topic_claim_period_distribution.csv` | `d1a64af4a73d22f82b824d9ad52ee0f4bfde0325aeb7687fd0ffa9a859f39245` |

PNG figures are omitted because Matplotlib output is not byte-stable across versions; they are regenerated by the commands above.

## 8. Secrets and data

- [x] No API keys in code or outputs. `.env` and `.venv/` are listed in `.gitignore`; `.env.example` holds a placeholder only.
- [ ] Confirm the licence terms before committing `results/cleaned_corpus.csv` (check the ACL Anthology licence for each year range and keep the attribution).

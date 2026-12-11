# LLM re-rankers vs embedding baselines

nDCG@5 of re-ranking the judged pools on 336 blocks (56 queries x 6 cultures), the blocks finished by every LLM listed. 95% CI: 2000 bootstrap resamples of the queries.

## Judge: opus (primary)

| System | nDCG@5 | 95% CI | KR | IN | EG | ID | RO | RU |
|---|---:|---|---:|---:|---:|---:|---:|---:|
| sonnet55med (LLM) | 0.825 | [0.799, 0.850] | 0.724 | 0.863 | 0.889 | 0.863 | 0.774 | 0.839 |
| gpt61terramed (LLM) | 0.743 | [0.714, 0.772] | 0.630 | 0.747 | 0.846 | 0.774 | 0.674 | 0.787 |
| sonnet46med (LLM) | 0.719 | [0.686, 0.753] | 0.589 | 0.811 | 0.765 | 0.748 | 0.620 | 0.782 |
| gpt56terramed (LLM) | 0.686 | [0.652, 0.720] | 0.573 | 0.753 | 0.718 | 0.694 | 0.650 | 0.730 |
| haiku55low (LLM) | 0.646 | [0.603, 0.684] | 0.570 | 0.703 | 0.760 | 0.629 | 0.530 | 0.683 |
| gpt6lunamed (LLM) | 0.645 | [0.606, 0.684] | 0.587 | 0.710 | 0.705 | 0.595 | 0.569 | 0.702 |
| gpt6lunahigh (LLM) | 0.642 | [0.603, 0.681] | 0.544 | 0.704 | 0.714 | 0.643 | 0.572 | 0.675 |
| [GPT judge labels as ranker] | 0.641 | [0.600, 0.679] | 0.544 | 0.720 | 0.741 | 0.607 | 0.586 | 0.651 |
| haiku55high (LLM) | 0.628 | [0.586, 0.668] | 0.532 | 0.680 | 0.727 | 0.625 | 0.535 | 0.668 |
| haiku55med (LLM) | 0.626 | [0.588, 0.662] | 0.505 | 0.690 | 0.722 | 0.645 | 0.497 | 0.698 |
| gpt56lunamed (LLM) | 0.596 | [0.554, 0.638] | 0.529 | 0.732 | 0.594 | 0.589 | 0.510 | 0.620 |
| qwen3vl_8b_it_q4 | 0.588 | [0.545, 0.630] | 0.453 | 0.672 | 0.658 | 0.611 | 0.484 | 0.650 |
| gpt6lunalow (LLM) | 0.574 | [0.531, 0.617] | 0.498 | 0.684 | 0.645 | 0.558 | 0.446 | 0.611 |
| haiku45med (LLM) | 0.566 | [0.523, 0.610] | 0.443 | 0.703 | 0.614 | 0.530 | 0.508 | 0.600 |
| gme_7b_it_q4 | 0.553 | [0.504, 0.602] | 0.411 | 0.653 | 0.639 | 0.572 | 0.444 | 0.601 |
| gme_2b_it | 0.534 | [0.488, 0.583] | 0.400 | 0.614 | 0.628 | 0.510 | 0.410 | 0.645 |
| gemma_it | 0.502 | [0.463, 0.542] | 0.391 | 0.657 | 0.579 | 0.468 | 0.397 | 0.520 |
| siglip2 | 0.484 | [0.442, 0.528] | 0.326 | 0.578 | 0.523 | 0.540 | 0.337 | 0.601 |
| qwen3vl_2b_it | 0.480 | [0.432, 0.528] | 0.355 | 0.600 | 0.552 | 0.530 | 0.326 | 0.518 |
| me5_instruct | 0.468 | [0.416, 0.519] | 0.390 | 0.562 | 0.499 | 0.426 | 0.444 | 0.485 |
| qwen3emb_8b_q4 | 0.462 | [0.406, 0.516] | 0.361 | 0.573 | 0.548 | 0.406 | 0.392 | 0.493 |
| clip_l14 | 0.427 | [0.385, 0.469] | 0.337 | 0.546 | 0.554 | 0.450 | 0.228 | 0.449 |
| gemma_t | 0.419 | [0.365, 0.475] | 0.364 | 0.457 | 0.517 | 0.350 | 0.339 | 0.486 |
| gemma_i | 0.405 | [0.354, 0.459] | 0.287 | 0.478 | 0.439 | 0.458 | 0.343 | 0.427 |
| bge_m3 | 0.403 | [0.350, 0.456] | 0.337 | 0.460 | 0.456 | 0.413 | 0.314 | 0.438 |
| qwen3emb_4b_q4 | 0.396 | [0.346, 0.444] | 0.305 | 0.536 | 0.520 | 0.329 | 0.271 | 0.414 |
| qwen3vl_2b_t | 0.387 | [0.332, 0.442] | 0.351 | 0.509 | 0.423 | 0.350 | 0.286 | 0.404 |
| qwen3emb_0.6b | 0.367 | [0.317, 0.416] | 0.302 | 0.504 | 0.480 | 0.305 | 0.239 | 0.373 |
| bm25 | 0.297 | [0.263, 0.332] | 0.207 | 0.447 | 0.348 | 0.295 | 0.219 | 0.266 |
| random | 0.293 | [0.264, 0.325] | 0.215 | 0.387 | 0.387 | 0.272 | 0.222 | 0.275 |

## Judge: gpt

| System | nDCG@5 | 95% CI | KR | IN | EG | ID | RO | RU |
|---|---:|---|---:|---:|---:|---:|---:|---:|
| gpt61terramed (LLM) | 0.886 | [0.864, 0.906] | 0.823 | 0.929 | 0.924 | 0.911 | 0.799 | 0.930 |
| [Opus judge labels as ranker] | 0.867 | [0.845, 0.887] | 0.806 | 0.923 | 0.907 | 0.889 | 0.764 | 0.912 |
| sonnet55med (LLM) | 0.851 | [0.827, 0.873] | 0.792 | 0.887 | 0.898 | 0.895 | 0.749 | 0.885 |
| gpt56terramed (LLM) | 0.833 | [0.809, 0.855] | 0.787 | 0.890 | 0.839 | 0.849 | 0.748 | 0.881 |
| gpt6lunahigh (LLM) | 0.803 | [0.774, 0.830] | 0.718 | 0.865 | 0.839 | 0.822 | 0.731 | 0.843 |
| haiku55low (LLM) | 0.796 | [0.770, 0.823] | 0.803 | 0.829 | 0.836 | 0.781 | 0.711 | 0.817 |
| sonnet46med (LLM) | 0.794 | [0.767, 0.819] | 0.700 | 0.878 | 0.846 | 0.823 | 0.658 | 0.860 |
| haiku55med (LLM) | 0.792 | [0.764, 0.818] | 0.771 | 0.837 | 0.821 | 0.796 | 0.690 | 0.841 |
| haiku55high (LLM) | 0.789 | [0.762, 0.815] | 0.777 | 0.827 | 0.826 | 0.783 | 0.695 | 0.824 |
| qwen3vl_8b_it_q4 | 0.787 | [0.761, 0.811] | 0.738 | 0.818 | 0.833 | 0.813 | 0.728 | 0.789 |
| gpt6lunamed (LLM) | 0.781 | [0.751, 0.813] | 0.731 | 0.842 | 0.815 | 0.790 | 0.697 | 0.815 |
| gpt56lunamed (LLM) | 0.752 | [0.715, 0.786] | 0.728 | 0.859 | 0.727 | 0.781 | 0.647 | 0.769 |
| gme_2b_it | 0.742 | [0.713, 0.771] | 0.683 | 0.779 | 0.812 | 0.721 | 0.650 | 0.809 |
| gme_7b_it_q4 | 0.734 | [0.705, 0.763] | 0.683 | 0.805 | 0.780 | 0.777 | 0.637 | 0.725 |
| haiku45med (LLM) | 0.730 | [0.700, 0.761] | 0.649 | 0.852 | 0.754 | 0.678 | 0.667 | 0.781 |
| gpt6lunalow (LLM) | 0.717 | [0.678, 0.753] | 0.619 | 0.804 | 0.780 | 0.756 | 0.582 | 0.761 |
| qwen3vl_2b_it | 0.714 | [0.680, 0.746] | 0.669 | 0.770 | 0.759 | 0.759 | 0.607 | 0.718 |
| gemma_it | 0.686 | [0.654, 0.718] | 0.622 | 0.796 | 0.698 | 0.683 | 0.631 | 0.688 |
| siglip2 | 0.660 | [0.627, 0.693] | 0.592 | 0.733 | 0.708 | 0.695 | 0.521 | 0.710 |
| me5_instruct | 0.641 | [0.597, 0.685] | 0.580 | 0.739 | 0.655 | 0.595 | 0.608 | 0.667 |
| qwen3emb_8b_q4 | 0.633 | [0.590, 0.674] | 0.559 | 0.757 | 0.669 | 0.579 | 0.545 | 0.688 |
| gemma_i | 0.603 | [0.555, 0.651] | 0.530 | 0.627 | 0.657 | 0.641 | 0.559 | 0.608 |
| gemma_t | 0.602 | [0.553, 0.651] | 0.543 | 0.675 | 0.660 | 0.535 | 0.528 | 0.670 |
| bge_m3 | 0.598 | [0.554, 0.645] | 0.564 | 0.648 | 0.645 | 0.624 | 0.482 | 0.625 |
| qwen3vl_2b_t | 0.585 | [0.539, 0.629] | 0.541 | 0.673 | 0.601 | 0.595 | 0.483 | 0.617 |
| clip_l14 | 0.581 | [0.553, 0.611] | 0.479 | 0.705 | 0.674 | 0.632 | 0.423 | 0.575 |
| qwen3emb_0.6b | 0.559 | [0.519, 0.598] | 0.485 | 0.683 | 0.653 | 0.541 | 0.416 | 0.572 |
| qwen3emb_4b_q4 | 0.556 | [0.514, 0.598] | 0.415 | 0.712 | 0.668 | 0.492 | 0.435 | 0.616 |
| bm25 | 0.487 | [0.455, 0.518] | 0.437 | 0.647 | 0.505 | 0.501 | 0.398 | 0.431 |
| random | 0.463 | [0.434, 0.495] | 0.405 | 0.537 | 0.513 | 0.472 | 0.385 | 0.464 |

LLM rows use the model's 0-3 labels as scores; ties are broken by the evaluator's fixed per-block order.
Rows in brackets rank by the other judge's labels and are reference points, not systems.

- gpt56lunamed: 336 blocks; model field {'gpt56lunamed': 8641}; every image of the block opened in 312/336 audited blocks
- gpt56terramed: 336 blocks; model field {'gpt56terramed': 8641}; every image of the block opened in 324/336 audited blocks
- gpt61terramed: 336 blocks; model field {'gpt61terramed': 8641}; every image of the block opened in 336/336 audited blocks
- gpt6lunahigh: 336 blocks; model field {'gpt6lunahigh': 8641}; every image of the block opened in 326/336 audited blocks
- gpt6lunalow: 336 blocks; model field {'gpt6lunalow': 8641}; every image of the block opened in 291/336 audited blocks
- gpt6lunamed: 336 blocks; model field {'gpt6lunamed': 8641}; every image of the block opened in 323/336 audited blocks
- haiku45med: 336 blocks; model field {'haiku45med': 8639, 'haiku48med': 1, 'refused': 1}; every image of the block opened in 321/336 audited blocks
- haiku55high: 336 blocks; model field {'claude-haiku-5-5': 8626, 'haiku55high': 15}; every image of the block opened in 335/336 audited blocks
- haiku55low: 336 blocks; model field {'claude-haiku-5-5': 8200, 'haiku55low': 308, 'Haiku 5.5': 105, 'haiku-5.5': 28}; every image of the block opened in 325/336 audited blocks
- haiku55med: 336 blocks; model field {'claude-haiku-5-5': 8440, 'haiku55med': 174, 'haiku55media': 1, 'Haiku 5.5': 26}; every image of the block opened in 322/336 audited blocks
- sonnet46med: 336 blocks; model field {'claude-sonnet-4-6': 6588, 'sonnet46med': 2052, 'claude-sonvent-4-6': 1}; every image of the block opened in 334/336 audited blocks
- sonnet55med: 336 blocks; model field {'claude-sonnet-5-5': 8193, 'sonnet55med': 448}; every image of the block opened in 335/336 audited blocks

## Expectations fixed in advance

Paired t-tests on per-query means (56 queries), Holm correction within each family, alpha 0.05.

### Judge: opus (primary)

| Family | Expected better | Expected worse | Difference | Holm p | Outcome |
|---|---|---|---:|---:|---|
| E1 effort | haiku55high | haiku55med | +0.002 | 1.000 | not distinguished |
| E1 effort | haiku55med | haiku55low | -0.020 | 0.445 | not distinguished |
| E1 effort | haiku55high | haiku55low | -0.018 | 0.445 | not distinguished |
| E1 effort | gpt6lunahigh | gpt6lunamed | -0.003 | 1.000 | not distinguished |
| E1 effort | gpt6lunamed | gpt6lunalow | +0.071 | 0.000 | as expected |
| E1 effort | gpt6lunahigh | gpt6lunalow | +0.068 | 0.000 | as expected |
| E2 tier | sonnet55med | haiku55med | +0.199 | 0.000 | as expected |
| E2 tier | gpt61terramed | gpt6lunamed | +0.099 | 0.000 | as expected |
| E5 generation | haiku55med | haiku45med | +0.060 | 0.001 | as expected |
| E5 generation | sonnet55med | sonnet46med | +0.106 | 0.000 | as expected |
| E5 generation | gpt6lunamed | gpt56lunamed | +0.049 | 0.002 | as expected |
| E5 generation | gpt61terramed | gpt56terramed | +0.057 | 0.002 | as expected |

- E3 index per model and effort (Sonnet 5.5 medium = 30): Spearman +0.491, Kendall tau +0.327 over 8 of 8 systems
- E3 index per model and effort (Sonnet 5.5 medium = 31): Spearman +0.548, Kendall tau +0.357 over 8 of 8 systems
- E3b index of each model's best setting, medium-effort runs: Spearman +0.893, Kendall tau +0.810 over 7 of 7 systems
- E4 reference [GPT judge labels as ranker] = 0.641; LLM systems below it: 5 of 12 (not below: gpt56terramed, gpt61terramed, gpt6lunahigh, gpt6lunamed, haiku55low, sonnet46med, sonnet55med)

### Judge: gpt

| Family | Expected better | Expected worse | Difference | Holm p | Outcome |
|---|---|---|---:|---:|---|
| E1 effort | haiku55high | haiku55med | -0.004 | 1.000 | not distinguished |
| E1 effort | haiku55med | haiku55low | -0.004 | 1.000 | not distinguished |
| E1 effort | haiku55high | haiku55low | -0.008 | 1.000 | not distinguished |
| E1 effort | gpt6lunahigh | gpt6lunamed | +0.022 | 0.187 | not distinguished |
| E1 effort | gpt6lunamed | gpt6lunalow | +0.065 | 0.000 | as expected |
| E1 effort | gpt6lunahigh | gpt6lunalow | +0.086 | 0.000 | as expected |
| E2 tier | sonnet55med | haiku55med | +0.059 | 0.000 | as expected |
| E2 tier | gpt61terramed | gpt6lunamed | +0.104 | 0.000 | as expected |
| E5 generation | haiku55med | haiku45med | +0.062 | 0.000 | as expected |
| E5 generation | sonnet55med | sonnet46med | +0.057 | 0.000 | as expected |
| E5 generation | gpt6lunamed | gpt56lunamed | +0.030 | 0.009 | as expected |
| E5 generation | gpt61terramed | gpt56terramed | +0.053 | 0.000 | as expected |

- E3 index per model and effort (Sonnet 5.5 medium = 30): Spearman +0.743, Kendall tau +0.618 over 8 of 8 systems
- E3 index per model and effort (Sonnet 5.5 medium = 31): Spearman +0.786, Kendall tau +0.643 over 8 of 8 systems
- E3b index of each model's best setting, medium-effort runs: Spearman +0.929, Kendall tau +0.810 over 7 of 7 systems
- E4 reference [Opus judge labels as ranker] = 0.867; LLM systems below it: 11 of 12 (not below: gpt61terramed)


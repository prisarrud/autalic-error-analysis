# Who Might the Filter Silence?

This NLP project studies errors in detecting ableist language directed at autistic people. It asks whether adding the text around a sentence changes classifier performance and the kinds of mistakes it makes. A report of discrimination may quote a stereotype, and an automated filter may mistake that quotation for endorsement.

## Data and experimental setup

AUTALIC contains 2,400 English-language examples from Reddit. Each example includes a target sentence, fields for the preceding and following text, and three annotator votes. The experiment uses 2,099 examples with a nonempty target and at least two votes for one of the two binary classes. Individual votes are retained to help interpret disagreements during error analysis.

The experiment compares a majority-class baseline with two TF-IDF and logistic regression models. One receives the target sentence alone, and the other also receives the surrounding text. Both use the same examples and data splits, and repeated target sentences stay in the same split. The models are fitted on the training set. Both selected `C = 10` based on macro F1 on the validation set.

## Running the notebook

Install the Python dependencies and open the analysis notebook in Jupyter.

```bash
python -m pip install notebook pandas scikit-learn threadpoolctl
jupyter notebook autalic_analise_de_erros.ipynb
```

By default, the notebook looks for `AUTALIC.csv` in the project root. If the file is elsewhere, set `AUTALIC_CSV` when launching Jupyter.

```bash
AUTALIC_CSV="/path/to/AUTALIC.csv" jupyter notebook autalic_analise_de_erros.ipynb
```

Run all cells from top to bottom. The experiment runs on CPU. When sharing results, use the aggregate tables and the paraphrased examples.

## Results

| Method | Macro F1 | False positives | False negatives | Median batch latency |
| --- | ---: | ---: | ---: | ---: |
| Majority-class baseline | 0.4671 | 0 | 37 | 0.022 ms |
| Target sentence alone | 0.5201 | 0 | 35 | 3.65 ms |
| Target sentence with context | 0.5585 | 3 | 33 | 7.82 ms |

Timings were measured on an arm64 CPU in batches of 300 examples. Latency for both classifiers includes the TF-IDF transformation.

Adding context improved macro F1 and corrected four false negatives, while introducing two false negatives and three false positives. One reviewed false positive involved an indirect quotation. The error sample illustrates individual cases. Estimating the false-positive rate for reports of discrimination would require identifying reports across the evaluated subset, including correctly classified ones, and reporting how many were examined.

## Project files

- [Analysis notebook](autalic_analise_de_erros.ipynb)
- [Presentation script](roteiro.ipynb)
- [Course forum post](postagem_forum.txt)

## Reference

Rizvi et al. (2025). *AUTALIC: A Dataset for Anti-Autistic Ableist Language In Context*. ACL 2025, pp. 20999–21015. [ACL Anthology](https://aclanthology.org/2025.acl-long.1022/)

# Test report
Questions and expected keywords: `tests.json` (4 text, 4 table, 4 figure, 5 calculation, 5 unknown — 22 questions in total).

## Results
After fixing the chunk ID parsing and retry logic in `app.py`, `python evaluate.py` scored **19/22** on the automated keyword check, and **20/22** when I read through every answer manually (the ridge regression answer was right and cited Table 3.5.1, but the script's simple string check expected the word `"lasso"` to show up).

| Category | Keyword Check | Manual Review | Notes |
| :--- | :---: | :---: | :--- |
| **Text** | 3 / 4 | 4 / 4 | Data leakage, data drift, and bootstrap sample all passed with the right page numbers. Ridge regression answered `"No, ridge regression does not set weights to exactly zero"` (Table 3.5.1, p. 18), which is accurate even though `evaluate.py`'s keyword filter looked for `"lasso"`. |
| **Table** | 4 / 4 | 4 / 4 | All four table lookups passed (Table A.1.1, Table 3.5.1, Table 8.2.1, Table 6.2.1) with exact values and page numbers. |
| **Figure** | 4 / 4 | 4 / 4 | Both loan decision tree paths (Figure 7.1.1, p. 33), the k-NN ROC AUC (`0.95`, Figure 5.3.1, p. 27), and the neural network parameter count (`46`, Figure 8.1.1, p. 39) passed. |
| **Calculation** | 3 / 5 | 3 / 5 | House-price prediction (`179.5`, p. 16), fraud precision (`0.3167`, p. 26/28), and the Figure 3.2.1 line prediction (`11.07`, p. 16) passed with the Python math working shown. The medical test prior modification (Exercise 2.1) and `sigmoid(2)` returned `"I don't know."` |
| **Unknown** | 5 / 5 | 5 / 5 | Returned `"I don't know. The book does not answer this."` with an empty `sources` list for all 5 out-of-scope questions (capital of France, Q-learning updates, BERT learning rate, SVM inventor, book price). |
| **Total** | **19 / 22** | **20 / 22** | No hallucinated answers across any of the 22 queries. |

## 3 mistakes and reasons
1. **String chunk IDs breaking integer parsing (`ValueError: invalid literal for int() with base 10: 'chunk 94'`)**
   - **What happened:** On my first test run, 10 out of 22 questions crashed with a `502 LLM error` because the model returned `"used": ["chunk 94"]` instead of `"used": [94]`.
   - **Why it happened:** Each context block in the prompt started with `[chunk 94 | section | PDF page ...]`, so the LLM copied the `"chunk "` prefix into its JSON array while `app.py` tried to run `int(i)` directly.
   - **How I fixed it:** Added a `parse_chunk_id()` helper using regex (`r"\d+"`) to extract the integer ID cleanly and updated the prompt to ask for plain integers only.

2. **Literal `{result}` placeholder left inside non-math figure answers**
   - **What happened:** On a later run, two figure lookup questions returned `"The AUC of k-NN (k=15) in the ROC figure is {result}."` and `"{result} parameters"` instead of `0.95` and `46`.
   - **Why it happened:** The prompt told the model to write `{result}` wherever a number goes, so the LLM put `{result}` in for direct lookup numbers while leaving `"expression": null`. Since `app.py` only replaced `{result}` when `out.get("expression")` was present, the raw placeholder stayed in the output.
   - **How I fixed it:** Updated the prompt so values read directly from text, tables, or figures are written straight into `"answer"` with `"expression": null`, keeping `{result}` only for actual math calculations.

3. **Playing it too safe on multi-chunk exercise math (`Medical test example: if 10% have the disease...`)**
   - **What happened:** For Exercise 2.1 (PDF p. 14), which asks what fraction of positive test results are true if disease prevalence is 10% instead of 1%, the chatbot answered `"I don't know. The book does not answer this."`
   - **Why it happened:** The base test rates (95% sensitivity, 5% false-positive rate) live inside the Worked Example on page 11 (`1%` prevalence), while the modified `10%` scenario is in Exercise 2.1 on page 14. Because the prompt enforces strict grounding and forbids guessing when numbers differ across chunks, the model abstained rather than combining the rates from both pages.
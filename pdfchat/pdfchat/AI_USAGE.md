# AI usage

- **Tools used:** Claude and Gemini.
- **What AI wrote:** Claude generated the first version of the FastAPI app (`app.py`, `ingest.py`, `evaluate.py`), the `figures.json` descriptions, the initial 22 test questions in `tests.json`, and the base documentation files. I used Gemini while setting up the project locally in VS Code to help migrate the LLM call to the Gemini API and debug errors from the evaluation run.
- **What I changed myself:**
  - Switched the backend from Groq to Google Gemini (`gemini-3.5-flash-lite`) using the native `generateContent` endpoint after Groq blocked account sign-up on my end.
  - Added a `parse_chunk_id()` helper using regex so that if the model returns strings like `"chunk 94"` instead of plain integers, it still parses the ID cleanly instead of crashing.
  - Added retry handling with short delays for `429`/`503` capacity errors and SSL timeouts so `evaluate.py` wouldn't fail mid-run during back-to-back requests, and updated the exception handler to show the actual HTTP error details.
  - Adjusted the system prompt so false-premise answers also mention the right method from the book (like Lasso vs. Ridge), avoid printing internal `"chunk X"` labels in the final answer, and only use the `{result}` placeholder when an actual math expression is needed.
  - Configured the local `.venv` environment in VS Code, ran the 22-question test suite, and verified the API responses manually in Swagger UI.
- **AI idea I rejected, and why:**
  - Keeping Groq as the default provider or routing Gemini through an OpenAI-compatible chat completions URL. Groq sign-up was blocked for my account, and using Google's native `generateContent` endpoint with `gemini-3.5-flash-lite` worked directly with my Google AI Studio key format and avoided deprecated model errors.
- **AI mistake I found, and how:**
  - When I first ran `python evaluate.py`, almost half the tests crashed with `ValueError: invalid literal for int() with base 10: 'chunk 94'`. Because the prompt labeled each context block as `[chunk 94 | ...]`, the LLM echoed `"chunk 94"` in the `"used"` list, while the original code assumed every item would already be a raw integer. In a later run, the model also put `{result}` in answers for direct figure lookups (`0.95` and `46`) even though `"expression"` was `null`, leaving literal `{result}` text in the response. I caught both issues by reading the `evaluate.py` failure output and updated the parser and prompt rules to handle them.
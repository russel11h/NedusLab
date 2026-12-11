# PDF chatbot
    pip install -r requirements.txt
    cp .env.example .env      # add your Groq key
    uvicorn app:app
    python evaluate.py        # second terminal

## Main choices
- Tables: cropped between their ruled lines, kept as one chunk with column layout.
- Figures: descriptions written by Claude (vision), saved in figures.json, joined to the caption.
- Chunks: split at bold headings (definition, term, example), merged to about 900 characters, so one idea stays whole.
- Search: TF-IDF plus MiniLM embeddings in FAISS, combined by rank.
- Maths: the LLM writes the expression, Python computes it.
- Unknowns: the model must say found=false, and an answer without sources is rejected.

## Known limits
- Stacked fractions extract badly.
- Text inside drawn diagrams can leak into text chunks.
- An answer that crosses a page can be split.
- The index is rebuilt at each start.

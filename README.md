# ollama movie rag tinker
A locally run movie recommender using RAG, work-in-progress.

- **Embedding model:** `qwen3-embedding:0.6b`
- **LLM:** `qwen3:8b`
- **Libraries:** pandas, NumPy, Ollama
- **Data:** TMDB 5000 movies (4,803 movies currently not using the API, just from a csv)

## Setup

1. Download `tmdb_5000_movies.csv` from [Hugging Face](https://huggingface.co/datasets/adeel10/tmdb-movies/tree/main).
2. [Install Ollama](https://docs.ollama.com/quickstart#run-a-model-locally)
3. Download models:

    ```bash
    ollanm pull qwen3:8b
    ollama pull qwen3-embedding:0.6b
    ```

4. Install Python libraries:

    ```bash
    pip install ollama pandas numpy
    ```

## Usage

```bash
python preprocess.py    # clean the dataset
python embed_movies.py  # create embeddings
python retrieval.py     # test semantic retrieval
python main.py          # run the recommender (type "exit" to quit)
```

Other Scripts:

| Script | Purpose |
| --- | --- |
| `analyze_dataset.py` | Profile the dataset, includes attempt to search for sad romantic movies in the dataset |
| `try_qwen_instruction.py` | Compare retrieval with and without a query instruction |
| `test_data.py` | Inspect the stored NumPy embeddings |
| `test_similarity.py` | Find the movies most similar to a given movie |

## The problem

Retrieval works well when the query names a concrete subject:

- **"Movies about artificial intelligence and robots"** returns *Automata*, *I, Robot*, *Ex Machina*, *Chappie* and *A.I. Artificial Intelligence*. All five fit.
- **"Space exploration and alien civilizations"** returns *Independence Day: Resurgence*, *Earth to Echo*, *Stargate: The Ark of Truth*, *Lost in Space* and *Aliens*. All fit.

It struggles when the query depends on tone. These were the original top five **"Sad romantic movies about heartbreak"**:

| Movie | Similarity | Fit (from reading about each, not watching) |
|---|---|---|
| America's Sweethearts | 0.521 | Weak: a light romantic comedy |
| Not Easily Broken | 0.497 | Weak: seems relatively light |
| Trust the Man | 0.493 | Weak: nothing particularly sad |
| Lovely, Still | 0.492 | Partial: reportedly a bittersweet, heartbreaking ending |
| Yes | 0.489 | Partial: bittersweet more than heartbreaking |

19 of the top 20 results were tagged Romance, so the genre came through far better than the sadness. "Dark depressing gangster movies" shows a similar pattern: crime films come back but the mood seems to count for less thant the subject.

## Dataset analysis

### Missing values

| Field | Missing | Share |
|---|---|---|
| Title | 0 | 0.0% |
| Genres | 28 | 0.6% |
| Keywords | 412 | 8.6% |
| Overview | 3 | 0.1% |
| Tagline | 844 | 17.6% |

Genre coverage is broad. Sport, Musical and Biography are not among the genres, which shouldn't be a problem for this.

### Are there sad romantic movies in this dataset?

Yes there are, so a lack of relevant movies isn't the main explanation for the weak results.

- 894 movies (18.6%) are tagged Romance, and 75 of them have no keywords.
- Through searching the dataset I was able to find sad romantic movies such as: *Brokeback Mountain*, *Eternal Sunshine of the Spotless Mind*, *The Bridges of Madison County*

So, simply not containing sad romantic movies in the dataset is not the problem.

## Experiment: query instruction

Qwen3 embedding models accept a task instruction on the query (not on the movie text), so movies don't need re-embedding.

```text
Instruct: Given a movie request, retrieve movies that match its themes and emotional tone
Query:Sad romantic movies about heartbreak
```

| Metric | Baseline | With instruction |
|---|---|---|
| Relevant movies in top 20 | 4 of 15 | 5 of 15 |
| Relevant movies in top 50 | 6 of 15 | 9 of 15 |
| Median rank | 200 | 37 |

| Movie | Baseline rank | Instruction rank |
|---|---|---|
| Two Lovers | 12 | 1 |
| The Best of Me | 7 | 8 |
| Blue Valentine | 49 | 10 |
| Random Hearts | 14 | 11 |
| P.S. I Love You | 113 | 17 |
| Poetic Justice | 10 | 23 |
| Brokeback Mountain | 29 | 30 |
| A Walk to Remember | 205 | 37 |
| Eternal Sunshine of the Spotless Mind | 471 | 46 |
| Closer | 200 | 118 |
| Her | 850 | 177 |
| Revolutionary Road | 222 | 197 |
| Leaving Las Vegas | 217 | 298 |
| 2046 | 282 | 446 |
| The Bridges of Madison County | 416 | 588 |

Seems like an overall gain.

## Metadata inspection

The text of three low-ranked movies shows why they are hard to find:

| Movie | What the text says |
|---|---|
| The Bridges of Madison County | Overview gives no hint of sadness. "Farewell" and "adultery" are buried among many keywords. |
| 2046 | Has "break-up" and "lovesickness", mixed with "kung fu", "android" and "murder". |
| Leaving Las Vegas | Clearly bleak, but reads more as a story about alcoholism than heartbreak. |

The metadata describes subjects and events better than how a movie feels. The embedding model and the mixing of fields might also contribute.

## End-to-end RAG observations

Early runs of the full pipeline, without the instruction, one run per setting:

| K (movies given to the LLM) | Observation |
|---|---|
| 5 | Weak: too few candidates |
| 15 | Good: the LLM picked better matches from the pool |
| 30 | Good: broader coverage, including *Brokeback Mountain* |
| 50 | Mixed: drifted toward ratings and general romance |

These results are tentative:

- Context-length might be a problem, and the 50 movies may have gone over. Needs to be checked.
- There are also accuracy issues observed, such as conflicting rating numbers generated by the LLM. Needs to be checked.

## Next steps

- [ ] Add the query instruction to `retrieval.py` and `main.py`.
- [ ] Try using reviews to get better emotional information.
- [ ] If raw reviews don't help, try short LLM-written mood summaries of them.
- [ ] Label the current top 20 and add more emotional test queries.
- [ ] Check context size and `prompt_eval_count`, then rerun the K experiments.
- [ ] Check correctness of information generated by LLM based on the dataset.
- [ ] Add a `requirements.txt`.

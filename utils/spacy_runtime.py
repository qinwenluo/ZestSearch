"""Shared, required spaCy NER pipeline for proposer training and generation."""

from functools import lru_cache


class SpacyRuntimeError(RuntimeError):
    """A required spaCy pipeline could not load or run."""


@lru_cache(maxsize=4)
def get_spacy_ner_nlp(spacy_model: str = "en_core_web_sm"):
    """Load once per process; cache only after single and batch NER succeed."""
    try:
        import spacy

        nlp = spacy.load(
            spacy_model,
            disable=["tagger", "parser", "lemmatizer", "attribute_ruler"],
        )
        if "ner" not in nlp.pipe_names:
            raise ValueError(f"model has no active ner component: {nlp.pipe_names}")

        smoke_text = "Barack Obama visited Paris."
        doc = nlp(smoke_text)
        batch_docs = list(nlp.pipe([smoke_text], batch_size=1))
        if (
            not doc.has_annotation("ENT_IOB")
            or len(batch_docs) != 1
            or not batch_docs[0].has_annotation("ENT_IOB")
        ):
            raise ValueError("NER smoke test did not produce entity annotations")
    except Exception as exc:
        raise SpacyRuntimeError(
            f"Required spaCy NER model {spacy_model!r} failed to initialize: {exc!r}. "
            "Install spaCy and the configured model in the Python environment used by the job "
            "(for en_core_web_sm: python -m pip install spacy; "
            "python -m spacy download en_core_web_sm). "
            "Refusing to continue without spaCy NER."
        ) from exc

    print(
        f"[spaCy NER] model={spacy_model} status=ready "
        f"pipes={','.join(nlp.pipe_names)} smoke_test=passed",
        flush=True,
    )
    return nlp


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Load and smoke-test the job's spaCy NER pipeline.")
    parser.add_argument("--model", default="en_core_web_sm")
    get_spacy_ner_nlp(parser.parse_args().model)

"""Try dataset_selection on its own, from the project root:

    python -m components.dataset_selection

It needs the UD metadata (ud_treebank_metadata.json in the project root) and, to
show the local file of each selected treebank, the UD data in UD_data/.
The API key is read from .env (OPENAI_API_KEY for "openai/..." models).
"""
from dotenv import load_dotenv

from llm_backends import MirascopeLLM

from . import DatasetSelectionError, TreebankCatalog, select_treebanks

if __name__ == "__main__":
    load_dotenv()
    client = MirascopeLLM("openai/gpt-6-luna")
    catalog = TreebankCatalog.from_file("ud_treebank_metadata.json", data_root="UD_data")
    query = "What is the dominant word order in Slovenian and Croatian?"

    try:
        result = select_treebanks(query, client, catalog)
    except DatasetSelectionError as error:  # no attempt produced a usable selection
        raise SystemExit(f"Selection failed: {error}")

    for choice in result.selections:
        print(f"{choice.language}: {choice.treebank} ({choice.num_sentences} sentences, "
              f"genres: {', '.join(choice.genres) or '-'}) -> {choice.local_path or 'not found locally'}")
    for note in result.notes:
        print(f"note: {note}")
    print(f"\n{len(result.attempts)} attempt(s); prompt: {result.prompts[0].origin} ({', '.join(result.prompts[0].files)})")
    print(f"\nThe generated selection code:\n{result.code}")

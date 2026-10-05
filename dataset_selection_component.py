""" Component that selects which UD treebanks the system needs based on the input query. """
import json

import pandas as pd
from dotenv import load_dotenv
from mirascope import llm

PROMPT = \
"""
Define a Python function `select_treebank`. 
The function selects treebanks for all languages that are required to answer the User Query. \
First, rephrase the User Query using your own words. \
Then, the function first selects all treebanks for the languages required to answer the User Query. \
Second, it only keeps the treebanks as specified by the Treebank Constraints.

The function accepts a single input, a dictionary `treebank_metadata`.
One item in the dictionary is made up of the language (str) and the language metadata (dict). The language metadata \
contains details about the language itself and its treebanks contained in the Universal Dependencies database.
The function returns the selected treebanks as a dictionary where the key is a language (str) and the values are the \
names of the treebanks (name_long) selected for the language (list of str).

Treebank Constraints:
- select only one treebank per language;
- first priority for the selected treebank is the highest number of sentences in the treebank;
- second priority for the selected treebank is the highest number of domains in the treebank.

Return only the generated code without explanation.

Here is how the dictionary `treebank_metadata` might look like:
{{
    "Slovenian": {{
        "language_family": "IE, Slavic",
        "num_treebanks": 2,
        "language_stats": {{
            "num_tokens": 365490,
            "num_words": 365490,
            "num_nodes": 365490,
            "num_sentences": 19556
        }},
        "treebanks": [
            {{
                "name_short": "SSJ",
                "name_long": "UD_Slovenian-SSJ",
                "genres": [
                    "fiction",
                    "news",
                    "nonfiction"
                ],
                "statistics": {{
                    "num_tokens": 267097,
                    "num_words": 267097,
                    "num_nodes": 267097,
                    "num_sentences": 13435
                }},
                "annotations": [
                    "lemmas",
                    "features"
                ]
            }},
            {{
                "name_short": "SST",
                "name_long": "UD_Slovenian-SST",
                "genres": [
                    "spoken"
                ],
                "statistics": {{
                    "num_tokens": 98393,
                    "num_words": 98393,
                    "num_nodes": 98393,
                    "num_sentences": 6121
                }},
                "annotations": [
                    "lemmas",
                    "features"
                ]
            }}
        ]
    }}
}}

Each language contains the following metadata:
- language_family (str): hierarchical description of the language family to which the language belongs to{maybe_language_family_options};
- num_treebanks (int): number of treebanks the language has in the Universal Dependencies database;
- language_stats (dict): language statistics: number of tokens (num_tokens, int), number of words (num_words, int), number of nodes (num_nodes, int), and number of sentences (num_sentences, int); 
- treebanks (list of dicts): metadata for each treebank belonging to the language. \
For each treebank the following metadata is available: \
short name (name_short, str), long name (name_long, str), \
genres of texts contained in treebank (genres, list of str) = can contain 'academic', 'blog', 'email', 'fiction', 'government', 'legal', 'news', 'nonfiction', 'social', 'spoken', 'web', 'wiki',\
treebank-specific statistics (statistics, dict containing keys num_tokens, num_words, num_nodes, num_sentences)\
annotation types present in the treebank (list of str) = can contain 'lemmas', 'features', 'secondary dependencies'

User Query: {user_query}
"""

@llm.call(provider="openai", model="gpt-5-nano", call_params={"safety_identifier": "openai-joze"})
def query2code(query: str) -> str:
    return PROMPT.format(user_query=query, maybe_language_family_options="")
    # return PROMPT.format(user_query=query, maybe_language_family_options=f". Possible values: {lang_family_options}")  # TODO: make this callable from outside

def exec_code(ud_metadata, code_to_execute: str):
    namespace = {"ud_metadata": ud_metadata}
    code_to_exec = f"{code_to_execute}\n\nfunc_output = select_treebank(ud_metadata)"
    exec(code_to_exec, namespace)
    return namespace["func_output"]

def run_dataset_selection(user_query: str):
    with open("ud_treebank_metadata.json", "r") as f:
        ud_metadata = json.load(f)

    res_dict = {}
    selection_code = query2code(user_query).content
    res_dict.update({"code": selection_code})
    exec_res = exec_code(ud_metadata, code_to_execute=selection_code)
    res_dict.update({"output": exec_res})
    return res_dict

def _ground_truth_optimal_treebank_lang(metadata: dict, lang: str):
    _choices = metadata[lang]["treebanks"]
    # Criteria#1: max sentences, criteria#2: most genres
    _sorted_choices = sorted(_choices, key=lambda _tb_dict: (-_tb_dict["statistics"]["num_sentences"],
                                                             -len(_tb_dict["genres"])))

    return {lang: [_sorted_choices[0]["name_long"]]}

def _ground_truth_optimal_treebank_langgroup(metadata, langgroup: str):
    pass


if __name__ == "__main__":
    load_dotenv()

    with open("ud_treebank_metadata.json", "r") as f:
        ud_metadata = json.load(f)

    lang_family_options = set()
    for _lang_data in ud_metadata.values():
        lang_family_options.add(_lang_data["language_family"])

    preds = {
        "query_template": [],
        "query": [],
        "generated_code": [],
        "pred_answer": [],
        "correct_answer": []
    }

    # TODO: replace this with pre-constructed queries
    templates = [
        "What is the dominant word order in the {language_name} language?",
        "What is the most common lemma in the {language_name} language?"
    ]

    for query_template in templates:
        print(query_template)
        for _lang in ud_metadata:
            print(f"\t- {_lang}:")
            q = query_template.format(language_name=_lang)
            print(q)
            res = query2code(q)
            func_output = None  # this is placeholder code for the exec call below
            code_to_exec = f"{res}\n\nfunc_output = select_treebank(ud_metadata)"
            exec(code_to_exec)
            print(f"\t{func_output}")

            preds["query_template"].append(query_template)
            preds["query"].append(q)
            preds["generated_code"].append(code_to_exec)
            preds["pred_answer"].append(json.dumps(func_output, ensure_ascii=False))
            preds["correct_answer"].append(_ground_truth_optimal_treebank_lang(ud_metadata, _lang))
            break

    preds = pd.DataFrame(preds)
    preds.to_json("preds_dataset_selection.jsonl", orient="records", lines=True)

    exit(0)

    # q = "What is the dominant word order in the Slovenian language?"
    # res = query2code(q)
    # print(res)

    # q = "What is the dominant word order in languages spoken by Swiss people?"
    # res = query2code(q)
    # print(res)

    # q = "What is the dominant word order in languages starting with the letter B?"
    # res = query2code(q)
    # print(res)

    q = "What is the dominant word order the Slavic language family?"
    res = query2code(q)
    print(res)

    # q = "What is the dominant word order the Indic language family?"
    # res = query2code(q)
    # print(res)

    # Note: usually fails with gpt-5-nano, succeeds with gpt-5
    # q = "What is the dominant word order in the language whose anthem is written by France Prešeren?"
    # res = query2code(q)
    # print(res)

    # q = "What is the dominant word order in the languages with at least 10 000 sentences?"
    # res = query2code(q)
    # print(res)

    # q = "What is the dominant word order in Klingon?"
    # res = query2code(q)
    # print(res)

    # TODO: uncomment me and save result
    # func_output = None  # this is placeholder code for the exec call below
    # code_to_exec = f"{res}\n\nfunc_output = select_treebank(ud_metadata)"
    # exec(code_to_exec)
    # print(func_output)

#!/usr/bin/env python3
"""The two search commands of the BrowseComp-Plus task.

This file is copied into the sandbox as `bcp_search` and `bcp_get_document` (it looks at the name
it was called by). It only needs the standard library, and talks to the service in
infra/bcp_retriever.py through BCP_URL and BCP_TOOL_KEY.
"""

import json
import os
import sys
import time
import urllib.error
import urllib.request


def call(path: str, payload: dict) -> dict:
    request = urllib.request.Request(
        os.environ["BCP_URL"].rstrip("/") + path, json.dumps(payload).encode(),
        {"Authorization": f"Bearer {os.environ['BCP_TOOL_KEY']}", "Content-Type": "application/json"})
    problem = ""
    for _ in range(3):                       # at most ~96 s, under the harness's command timeout
        try:
            with urllib.request.urlopen(request, timeout=30) as response:
                return json.load(response)
        except urllib.error.HTTPError as error:
            if error.code == 404:
                sys.exit(json.load(error).get("detail", "not found"))
            problem = f"HTTP {error.code}"
        except (urllib.error.URLError, TimeoutError) as error:
            problem = str(error)
        time.sleep(2)
    sys.exit(f"the search service did not answer ({problem}); run the command again")


def search(query: str) -> str:
    hits = call("/search", {"query": query, "k": 10})["results"]
    return "\n\n".join(f"[{rank}] docid: {hit['docid']}  score: {hit['score']}\n{hit['snippet']}"
                       for rank, hit in enumerate(hits, 1))


def get_document(docid: str) -> str:
    document = call("/get_document", {"docid": docid})
    note = "\n[document cut off at 8192 tokens]" if document["truncated"] else ""
    return f"docid: {document['docid']}\n{document['text']}{note}"


def main() -> None:
    name, arguments = os.path.basename(sys.argv[0]), sys.argv[1:]
    if "get_document" in name:
        if len(arguments) != 1:
            sys.exit("usage: bcp_get_document <docid>")
        print(get_document(arguments[0]))
    else:
        if not arguments or not " ".join(arguments).strip():
            sys.exit('usage: bcp_search "<query>"')
        print(search(" ".join(arguments)))


if __name__ == "__main__":
    main()

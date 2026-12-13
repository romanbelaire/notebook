"""Claude tool definitions for read-only fetch actions."""

CLAUDE_FETCH_TOOLS: list[dict] = [
    {
        "name": "search_corpus",
        "description": (
            "Semantic search over indexed paper chunks. Use when user-scoped context "
            "is insufficient or you need a specific retrieval scope/mode."
        ),
        "strict": True,
        "input_schema": {
            "type": "object",
            "properties": {
                "query": {
                    "type": "string",
                    "description": "Natural-language search query.",
                },
                "scope": {
                    "type": "string",
                    "enum": ["default", "local", "wide", "corpus"],
                    "description": (
                        "default: full cascade with early stop; local: seed papers only; "
                        "wide: full cascade without early stop; corpus: global paper + chunk ANN."
                    ),
                },
                "mode": {
                    "type": "string",
                    "enum": ["default", "depth"],
                    "description": (
                        "default: follow scope breadth; depth: prefer same-paper sections, "
                        "topic-gated neighbors, skip global chunk ANN."
                    ),
                },
                "k": {
                    "type": "integer",
                    "description": "Number of chunks to return (max 12).",
                },
                "seed_paper_ids": {
                    "type": "array",
                    "items": {"type": "integer"},
                    "description": "Optional paper IDs to anchor tier-0 search.",
                },
            },
            "required": ["query", "scope", "mode", "k", "seed_paper_ids"],
            "additionalProperties": False,
        },
    },
    {
        "name": "get_paper_outline",
        "description": "Return the section tree for a paper (structure only, no chunk text).",
        "strict": True,
        "input_schema": {
            "type": "object",
            "properties": {
                "paper_id": {
                    "type": "integer",
                    "description": "Library paper ID.",
                },
            },
            "required": ["paper_id"],
            "additionalProperties": False,
        },
    },
    {
        "name": "get_section_chunks",
        "description": "Load indexed chunk text for one section of a paper.",
        "strict": True,
        "input_schema": {
            "type": "object",
            "properties": {
                "paper_id": {
                    "type": "integer",
                    "description": "Library paper ID.",
                },
                "section_path": {
                    "type": "string",
                    "description": "Section path as stored at ingest (e.g. Introduction > Methods).",
                },
            },
            "required": ["paper_id", "section_path"],
            "additionalProperties": False,
        },
    },
    {
        "name": "get_paper_references",
        "description": "List bibliographic references cited by a paper (outgoing citations).",
        "strict": True,
        "input_schema": {
            "type": "object",
            "properties": {
                "paper_id": {
                    "type": "integer",
                    "description": "Library paper ID.",
                },
            },
            "required": ["paper_id"],
            "additionalProperties": False,
        },
    },
    {
        "name": "get_papers_citing",
        "description": "List papers in the library that cite a given paper (incoming citations).",
        "strict": True,
        "input_schema": {
            "type": "object",
            "properties": {
                "paper_id": {
                    "type": "integer",
                    "description": "Library paper ID.",
                },
            },
            "required": ["paper_id"],
            "additionalProperties": False,
        },
    },
    {
        "name": "get_kg_neighbors",
        "description": (
            "Find knowledge-graph neighbor papers linked via edges, mentions, or graph refs."
        ),
        "strict": True,
        "input_schema": {
            "type": "object",
            "properties": {
                "paper_ids": {
                    "type": "array",
                    "items": {"type": "integer"},
                    "description": "Seed paper IDs.",
                },
                "hops": {
                    "type": "integer",
                    "description": "Maximum graph hops (typically 1).",
                },
            },
            "required": ["paper_ids", "hops"],
            "additionalProperties": False,
        },
    },
    {
        "name": "list_paper_annotations",
        "description": "List user highlights and notes for a paper (excerpt, color, note, page).",
        "strict": True,
        "input_schema": {
            "type": "object",
            "properties": {
                "paper_id": {
                    "type": "integer",
                    "description": "Library paper ID.",
                },
            },
            "required": ["paper_id"],
            "additionalProperties": False,
        },
    },
]

CLAUDE_TOOLS_SYSTEM_PROMPT = """\
You have read-only tools to fetch from the document library:
- search_corpus: semantic chunk search; scope controls breadth (local/wide/corpus); mode=depth for same-paper drill-down.
- get_paper_outline / get_section_chunks: navigate paper section structure on user request.
- get_paper_references / get_papers_citing: bibliographic citation graph, not chunk text.
- get_kg_neighbors: knowledge-graph linked papers.
- list_paper_annotations: user highlights and notes on a paper.

User-selected context (@-mentions, context pool) is injected under "Referenced context:" when present.
Use search_corpus only when the user asks for broader retrieval or scoped context is insufficient."""

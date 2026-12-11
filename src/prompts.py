"""Prompt templates shared by teacher generation, student training and evaluation."""

MODES = ["none", "rag", "graph"]


def context_block(row, mode):
    if mode == "none":
        return ""
    block = "Passages:\n" + row["rag_ctx"] + "\n\n"
    if mode == "graph":
        paths = "\n".join(f"P{i+1}: {p}" for i, p in enumerate(row["graph_paths"])) or "(none)"
        block = "Knowledge graph paths:\n" + paths + "\n\n" + block
    return block


def student_prompt(row, mode):
    return (
        f"{context_block(row, mode)}Question: {row['question']}\n"
        "Answer the multi-hop question. End with a line 'Answer: <short answer>'."
    )


TEACHER_PATH = """{ctx}Question: {question}

Answer the multi-hop question using the knowledge graph paths and passages.
Respond in exactly this format:
Path: <the chain from the question entity to the answer, as entity --[relation]--> entity --[relation]--> answer; reuse graph hops where they fit and add hops from the passages where the graph is missing them; for comparison questions write one Path line per compared entity, ending at the compared attribute>
Reasoning: <one or two short sentences linking the path to the answer>
Answer: <short answer only: an entity, date, number, or yes/no>"""

TEACHER_COT = """{ctx}Question: {question}

Answer the multi-hop question using the passages and graph.
Respond in exactly this format:
Reasoning: <two or three short plain sentences, step by step; do not use arrows or graph notation>
Answer: <short answer only: an entity, date, number, or yes/no>"""

TEACHER_EVAL = """{ctx}Question: {question}

Answer the multi-hop question. Think briefly, then end with a line 'Answer: <short answer>' (an entity, date, number, or yes/no)."""

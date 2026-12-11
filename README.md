# GraphRAG-Distill

**Distilling graph-grounded multi-hop reasoning from a large teacher LLM into a 1.5B student with LoRA.**

A 26B MoE teacher (Gemma-4-26B-A4B-it) reads retrieved context, either dense passages or knowledge-graph paths, and writes supervision in three formats: plain answer, chain-of-thought, and explicit reasoning path. Qwen2.5-1.5B-Instruct is then LoRA-tuned on each format. We evaluate on HotpotQA (distractor) and 2WikiMultiHopQA in three retrieval settings: no retrieval, passage RAG and graph paths.

## Method

![Method overview](results/fig1_method.png)

1. **Data:** fixed subsets of HotpotQA and 2WikiMultiHopQA (600 train / 400 test each, seed 42).
2. **Graph construction:** the teacher pulls `(head | relation | tail)` triples from every paragraph, then entities are normalised.
3. **Retrieval:**
   - *Passage RAG:* BGE-small-en-v1.5, top-3 paragraphs.
   - *Graph paths:* seed entities, then beam search up to 3 hops, keeping the top 6 diverse paths.
4. **Teacher supervision:** answer, CoT and path targets for each training question.
5. **Student distillation:** one LoRA adapter per format (r=16, α=32, all-linear, 2 epochs, lr 2e-4). Each question is seen in all three retrieval modes, so a single adapter covers every inference setting.
6. **Evaluation:** Cover-EM accuracy, EM, F1, latency, path faithfulness (the share of generated hops that exist in the graph) and paired bootstrap significance tests.

## Main results (Accuracy / F1, %)

| System | Retrieval | HotpotQA Acc | HotpotQA F1 | 2Wiki Acc | 2Wiki F1 | Latency (s) |
|---|---|---|---|---|---|---|
| Base 1.5B | graph | 47.2 | 53.6 | 41.5 | 38.9 | 1.13 |
| Student, answer | graph | **55.2** | **64.3** | 52.8 | **50.8** | **0.34** |
| Student, CoT | graph | 49.8 | 59.2 | 51.7 | 49.8 | 1.29 |
| Student, path | graph | 51.5 | 60.2 | **53.0** | 49.2 | 1.85 |
| Teacher 26B | graph | 63.7 | 69.9 | 51.2 | 45.7 | 6.26 |

The full table is in [`results/table_main.csv`](results/table_main.csv) and the significance tests are in [`results/table_significance.csv`](results/table_significance.csv). On 2Wiki, the answer-format student roughly matches the teacher while running about 18× faster.

## Repository layout

```
src/
  prep.py           build train/test subsets
  build_graph.py    LLM triple extraction -> knowledge graph
  retrieval.py      dense RAG + graph-path retrieval
  prompts.py        teacher / student prompt templates
  gen_teacher.py    teacher targets + teacher evaluation
  train_student.py  LoRA distillation (answer | cot | path)
  eval_student.py   evaluate base and distilled students
  analyze.py        metrics and CSV tables
  stats.py          paired bootstrap tests
  figures.py        paper figures
  fig_method.py     method diagram
  common.py         IO, async LLM client, metrics
checkpoints/        LoRA adapter configs (weights not tracked)
results/            metrics, tables, figures, predictions
run_pipeline.sh     end-to-end pipeline (retrieval -> eval -> figures)
```

## Setup

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
pip install vllm          # optionally in a separate env
```

You need a CUDA GPU. Model paths are hardcoded for the original machine. Before running, edit these:
- `src/retrieval.py` → `EMB_PATH` (BGE-small-en-v1.5)
- `src/train_student.py` → `STUDENT` (Qwen2.5-1.5B-Instruct)
- `run_pipeline.sh` → `STUDENT_MODEL` and the vLLM venv path

## Reproduce

```bash
export PYTHONPATH=src
mkdir -p data logs
python src/prep.py 600 400

# Serve the teacher on port 8010 under the name "teacher"
python -m vllm.entrypoints.openai.api_server --model <gemma-4-26b-a4b-it> \
  --served-model-name teacher --port 8010 --max-model-len 8192 &

python src/build_graph.py
TEACHER_PID=<pid> bash run_pipeline.sh     # START=4 resumes at LoRA training
```

Outputs go to `results/`.

## Citation

```bibtex
@misc{graphrag_distill,
  title  = {GraphRAG-Distill: Distilling Graph-Grounded Multi-Hop Reasoning into Small Language Models},
  author = {TODO},
  year   = {2026}
}
```

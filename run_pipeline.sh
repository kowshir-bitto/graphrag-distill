#!/usr/bin/env bash
# Full experiment after triple extraction: retrieval -> teacher -> LoRA students -> eval -> analysis.
set -euo pipefail
cd "$(dirname "$0")"
export PYTHONPATH=src
PY=.venv/bin/python
START=${START:-1}  # START=4 resumes at LoRA training once teacher outputs exist
[ "$START" -le 3 ] && TEACHER_PID=${TEACHER_PID:?set TEACHER_PID to the port-8010 vLLM process}
STUDENT_MODEL=$(ls -d ~/.cache/huggingface/hub/models--Qwen--Qwen2.5-1.5B-Instruct/snapshots/*/ | head -1)

if [ "$START" -le 3 ]; then
echo "[1/6] retrieval $(date)"
$PY src/retrieval.py

echo "[2/6] teacher targets + teacher eval $(date)"
$PY src/gen_teacher.py

echo "[3/6] stopping teacher (pid $TEACHER_PID) $(date)"
kill "$TEACHER_PID"
while kill -0 "$TEACHER_PID" 2>/dev/null; do sleep 5; done
sleep 10
fi

echo "[4/6] LoRA training $(date)"
for spec in "answer 1.0" "cot 1.0" "path 1.0"; do
  set -- $spec
  name=$1; [ "$2" != "1.0" ] && name="$1_$(printf '%.0f' "$(echo "$2*100" | bc)")"
  if [ -f "checkpoints/$name/adapter_model.safetensors" ]; then echo "skip $name (already trained)"; continue; fi
  $PY src/train_student.py $spec
done

echo "[5/6] student eval $(date)"
export PATH="$HOME/.venvs/ocr-vllm/bin:$PATH"  # vLLM/flashinfer JIT needs ninja from its venv
~/.venvs/ocr-vllm/bin/python -m vllm.entrypoints.openai.api_server --model "$STUDENT_MODEL" \
  --served-model-name base --host 127.0.0.1 --port 8011 --max-model-len 4096 \
  --gpu-memory-utilization 0.15 --kv-cache-memory-bytes 4294967296 --enable-lora --max-lora-rank 16 --max-loras 3 \
  --lora-modules answer=checkpoints/answer cot=checkpoints/cot path=checkpoints/path \
  > logs/student_vllm.log 2>&1 &
SPID=$!
until curl -sf localhost:8011/v1/models >/dev/null; do
  kill -0 $SPID || { echo "student server died"; exit 1; }
  sleep 10
done
$PY src/eval_student.py base answer cot path
kill $SPID

echo "[6/6] analysis $(date)"
$PY src/analyze.py
$PY src/stats.py
$PY src/figures.py
$PY src/fig_method.py
echo "DONE $(date)"

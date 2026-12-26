"""Build the time-ordered request pool used by adaptive/bench.py."""
import glob
import json
import sys

sys.path.append(glob.glob("tools/lib/python*/site-packages")[0])
import pyarrow.parquet as pq
from transformers import AutoTokenizer

tokenizer = AutoTokenizer.from_pretrained("models/Qwen3-8B")
data = pq.ParquetFile(glob.glob("arena.*.parquet")[0]).read(
    columns=["conversation_a", "toxic_chat_tag", "tstamp"]
).to_pylist()
rows = []
for i, row in sorted(enumerate(data), key=lambda pair: pair[1]["tstamp"]):
    msg = row["conversation_a"][0]
    if any(tag["flagged"] for tag in row["toxic_chat_tag"].values()):
        continue
    if msg["role"] != "user" or not msg["content"].strip():
        continue
    ids = tokenizer.apply_chat_template([msg], add_generation_prompt=True, enable_thinking=False)
    if len(ids) <= 4096:
        rows.append([i, ids])
    if len(rows) == 512:
        break
if len(rows) < 512:
    raise ValueError("Insufficient eligible prompts")
with open("trace512.json", "w") as out:
    json.dump(rows, out)

"""Check runner and training-template parity on exactly the records used in the pilot."""
import hashlib
import json

from transformers import AutoTokenizer

from quantstudy.data.records import raw_jsonl
from quantstudy.evaluation.protocol import Prompt
from quantstudy.paths import CHECKPOINT, DATA
from quantstudy.workload import messages_for, stable_order, target_answer


def main():
    ontology = json.loads((DATA / "ontology.json").read_text())
    prompt = Prompt(CHECKPOINT, ontology)
    hf = AutoTokenizer.from_pretrained(CHECKPOINT, local_files_only=True)
    digest = hashlib.sha256()
    total = 0
    for file, seed, count in (("train.jsonl","mac-single-proj-qat/train/17",48),
                              ("validation.jsonl","local-m4/work-dev/v1",192)):
        records = {r["id"]:r for r in raw_jsonl(DATA/file)}
        for ident in stable_order(records, seed)[:count]:
            row = records[ident]
            gold_text = target_answer(row)
            text = hf.apply_chat_template(messages_for(row["text"], ontology), tokenize=False,
                                          enable_thinking=False, add_generation_prompt=True)
            hf_ids = hf.encode(text, add_special_tokens=False)
            template_ids = prompt.encode(row["text"])
            gold_ids = prompt.tokenizer.encode(gold_text, add_special_tokens=False).ids
            if hf_ids != template_ids or gold_ids != hf.encode(gold_text, add_special_tokens=False):
                raise ValueError(f"Tokenizer mismatch on {file} row {ident}")
            if not text.endswith("<think>\n\n</think>\n\n") or hf.eos_token_id != 151645:
                raise ValueError(f"Unexpected non-thinking template or EOS for {ident}")
            digest.update(json.dumps([ident, hf_ids, gold_ids + [hf.eos_token_id]]).encode())
            total += 1
    print(json.dumps({"checked_records":total,"inputs_and_targets_sha256":digest.hexdigest()}))


if __name__ == "__main__":
    main()

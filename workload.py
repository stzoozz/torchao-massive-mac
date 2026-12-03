"""Fixed task instructions and sampling rules shared by Work and Judge."""
from hashlib import sha256
import json


PRECISION_INFERENCE_PATH = "last-position-head-v1"


def messages_for(utterance, ontology):
    instructions = (
        'Parse the user utterance into a single JSON object with the keys '
        '"intent" and "slots". Choose exactly one intent from the list. '
        'Each slot is an object with "name" and "value". Use a listed slot name '
        'and copy its value from the utterance. Preserve repeated slots. '
        'Return [] for slots when there are none. Output JSON only.\n'
        'Intents: ' + ', '.join(sorted(ontology['intents'])) +
        '\nSlot names: ' + ', '.join(sorted(ontology['slot_names']))
    )
    return [
        {'role': 'system', 'content': instructions},
        {'role': 'user', 'content': utterance},
    ]


def target_answer(row):
    return json.dumps({'intent': row['intent'], 'slots': row['slots']},
                      ensure_ascii=False, separators=(',', ':'))


def stable_order(ids, prefix):
    return sorted(ids, key=lambda sample_id: (
        sha256((prefix + '/' + sample_id).encode('utf-8')).digest(), sample_id))


def timing_ids(ids, stage, block):
    ids = list(ids)
    if len(ids) != len(set(ids)) or len(ids) < 128:
        raise ValueError('Latency selection requires at least 128 unique IDs.')
    subset = stable_order(ids, 'openrsi-qat-v1/timing/' + stage)[:128]
    return stable_order(subset, f'openrsi-qat-v1/order/{stage}/{block}')

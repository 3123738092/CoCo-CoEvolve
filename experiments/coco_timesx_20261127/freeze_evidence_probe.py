"""Select and bind the evidence probe using only TimesX X and metadata."""
import argparse
from collections import Counter, defaultdict
from hashlib import sha256
import json
from pathlib import Path
import re

from transformers import AutoTokenizer

from grpo_timesx import prompt_for
from run_coco import checkpoint, read_lines, write_json


PREFIX = 'coco-brain-001|'
MODES = ('raw', 'no_events', 'wrong_events', 'empty')
CURRENCIES = {
    'aud': ('australia', 'australian', 'aussie'), 'brl': ('brazil', 'brazilian'),
    'cad': ('canada', 'canadian', 'loonie'), 'chf': ('switzerland', 'swiss', 'franc'),
    'gbp': ('britain', 'british', 'pound sterling', 'bank of england', 'united kingdom', 'uk'),
    'hkd': ('hong kong',), 'inr': ('india', 'indian', 'rupee'),
    'krw': ('korea', 'korean', 'won'), 'mxn': ('mexico', 'mexican', 'peso'),
    'try': ('turkey', 'turkish', 'lira', 'türkiye'), 'eur': ('euro', 'eurozone', 'ecb'),
    'jpy': ('japan', 'japanese', 'yen'), 'zar': ('south africa', 'rand'),
    'sgd': ('singapore', 'singaporean', 'monetary authority of singapore'),
}


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def stable_key(identity):
    return sha256((PREFIX + identity).encode()).hexdigest()


def scenario_parts(row):
    text = row['evidence']['scenario'] or ''
    tags = list(re.finditer(r'<\d+>', text))
    if not tags:
        return text, ''
    return text[:tags[0].start()], text[tags[0].start():]


def aliases(row):
    currency = re.search(r'usdto([a-z]{3})_', row['series'])
    if currency:
        code = currency.group(1)
        return (code, *CURRENCIES.get(code, ()))
    background = row['evidence']['background'] or ''
    title = re.search(r'This time series records (.+?) data in the ', background)
    if not title:
        return ()
    topic = title.group(1).casefold()
    if row['id'].startswith('CommodityPrice/'):
        topic = re.split(r'\s+[A-Z]{3}\b', title.group(1), maxsplit=1)[0].casefold()
    topic = re.sub(r'[^\w]+', ' ', topic).strip()
    similar = {topic, topic.replace(' and ', ' & ')}
    if topic.endswith('ies'):
        similar.add(topic[:-3] + 'y')
    elif topic.endswith('s') and not topic.endswith('ss'):
        similar.add(topic[:-1])
    return tuple(sorted(t for t in similar if len(t) >= 3))


def mentions(text, terms):
    return any(re.search(r'(?<!\w)' + re.escape(term) + r'(?!\w)', text, re.IGNORECASE)
               for term in terms)


def source(row):
    return row['id'].split('/')[0]


def with_mode(row, donor, mode):
    if mode == 'raw':
        return row
    evidence = row['evidence'].copy()
    header, _ = scenario_parts(row)
    if mode == 'no_events':
        evidence['scenario'] = header.rstrip()
    elif mode == 'wrong_events':
        evidence['scenario'] = header + scenario_parts(donor)[1]
    else:
        evidence = dict.fromkeys(evidence)
    return dict(row, evidence=evidence)


def donor_for(row, candidates, metadata, rejections):
    rec = metadata[row['id']]
    if not rec['events'] or not rec['aliases']:
        rejections['recipient_missing_events_or_identity'] += 1
        return None
    eligible = []
    for donor in candidates:
        if donor['series'] == row['series']:
            rejections['same_series'] += 1
            continue
        if donor['domain'] == row['domain'] and source(row) != 'Currency':
            rejections['same_topic_category'] += 1
            continue
        if donor['first_target_day'] > row['first_target_day']:
            rejections['donor_after_origin'] += 1
            continue
        if donor['history_timestamps'][-1] > row['history_timestamps'][-1]:
            rejections['donor_history_after_recipient'] += 1
            continue
        record = metadata[donor['id']]
        if set(donor['event_fingerprints']).intersection(row['event_fingerprints']):
            rejections['same_event_fingerprint'] += 1
            continue
        if set(record['aliases']).intersection(rec['aliases']) or mentions(record['events'], rec['aliases']):
            rejections['recipient_topic_in_donor'] += 1
            continue
        if not record['own_topic']:
            rejections['donor_own_topic_unconfirmed'] += 1
            continue
        rank = (abs(donor['event_count'] - row['event_count']),
                abs(record['tokens'] - rec['tokens']), donor['id'])
        eligible.append((rank, donor))
    if not eligible:
        rejections['recipient_no_eligible_donor'] += 1
        return None
    return min(eligible, key=lambda item: item[0])[1]


def select(args, tokenizer):
    roles = json.loads(args.roles.read_bytes())['rows']
    role_ids = {r['id'] for r in roles if r['role'] == 'dev'}
    excluded = set(json.loads(args.previous.read_bytes())['ids'])
    inputs = read_lines(args.inputs)
    if {r['id'] for r in inputs if r['split'] == 'validation'} != role_ids:
        raise ValueError('Expected the filtered F1 input file with train and development only')
    if len(role_ids) != 418 or len(excluded) != 24 or not excluded <= role_ids:
        raise ValueError('Development and prior probe identities changed')
    donor_groups = defaultdict(list)
    metadata = {}
    for row in inputs:
        if row['split'] not in ('train', 'validation'):
            raise ValueError('Non-development holdout data in the prompt source')
        _, events = scenario_parts(row)
        if not events:
            continue
        terms = aliases(row)
        tokens = len(tokenizer.encode(events, add_special_tokens=False))
        metadata[row['id']] = dict(events=events, aliases=terms, tokens=tokens,
                                    own_topic=bool(terms) and mentions(events, terms))
        donor_groups[source(row), row['freq']].append(row)
    selections, prompts, coverage = [], [], {}
    for group in ('CommodityPrice', 'Currency', 'SearchTrend'):
        by_series = defaultdict(list)
        for row in inputs:
            if row['id'] in role_ids - excluded and source(row) == group:
                by_series[row['series']].append(row)
        queues = [iter(sorted(by_series[s], key=lambda r: stable_key(r['id'])))
                  for s in sorted(by_series, key=stable_key)]
        rejections = Counter()
        chosen = 0
        while queues and chosen < 16:
            remaining = []
            for queue in queues:
                row = next(queue, None)
                if row is None:
                    continue
                remaining.append(queue)
                if row['id'] not in metadata:
                    rejections['recipient_missing_events'] += 1
                    continue
                donor = donor_for(row, donor_groups[group, row['freq']], metadata, rejections)
                if donor is None:
                    continue
                seed = int(stable_key(row['id'])[:8], 16)
                variants = {mode: prompt_for(with_mode(row, donor, mode), tokenizer).tolist()
                            for mode in MODES}
                if len({tuple(tokens) for tokens in variants.values()}) != len(MODES):
                    raise ValueError(f"Evidence editions did not reach the model for {row['id']}")
                if max(map(len, variants.values())) + 256 > 8192:
                    rejections['recipient_prompt_exceeds_context'] += 1
                    continue
                for mode, tokens in variants.items():
                    prompts.append(dict(id=f"{row['id']}|{mode}", tokens=tokens, seed=seed))
                rec, match = metadata[row['id']], metadata[donor['id']]
                selections.append(dict(id=row['id'], source=group, series=row['series'], seed=seed,
                                       origin=row['first_target_day'], target_end=row['last_target_day'],
                                       freq=row['freq'], donor_id=donor['id'],
                                       donor_origin=donor['first_target_day'],
                                       event_count=row['event_count'], donor_event_count=donor['event_count'],
                                       event_tokens=rec['tokens'], donor_event_tokens=match['tokens'],
                                       recipient_topics=rec['aliases'], donor_topics=match['aliases'],
                                       prompt_lengths={key: len(tokens) for key, tokens in variants.items()}))
                chosen += 1
                if chosen == 16:
                    break
            queues = remaining
        print(group, 'selected', chosen, 'rejections', dict(rejections), flush=True)
        coverage[group] = dict(count=chosen, rejected=rejections)
    return selections, prompts, coverage


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('inputs', 'roles', 'previous', 'baseline-seal', 'review', 'out'):
        parser.add_argument(f'--{name}', type=Path, required=True)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    tokenizer = AutoTokenizer.from_pretrained(checkpoint('llm_base'), local_files_only=True)
    selections, prompts, coverage = select(args, tokenizer)
    write_json(args.out / 'selection_coverage.json', coverage)
    if len(selections) != 48:
        raise ValueError('A source could not provide 16 eligible development parents')
    prompt_path = args.out / 'prompts.json'
    write_json(prompt_path, prompts)
    baseline = json.loads(args.baseline_seal.read_bytes())
    write_json(args.out / 'manifest.json', dict(
        ids=[r['id'] for r in selections], rows=selections, coverage=coverage,
        validation_roles_sha256=digest(args.roles), previous_ids_sha256=digest(args.previous),
        inputs_sha256=digest(args.inputs), prompts_sha256=digest(prompt_path),
        review_sha256=digest(args.review), freeze_code_sha256=digest(Path(__file__)),
        reasoner_adapter_sha256=baseline['reasoner_adapter_sha256'],
        f1_adapter_sha256=baseline['f1_adapter_sha256'],
        published_adapter_sha256=baseline['published_adapter_sha256'],
        modes=MODES, group_size=8, max_tokens=256,
    ))


if __name__ == '__main__':
    main()

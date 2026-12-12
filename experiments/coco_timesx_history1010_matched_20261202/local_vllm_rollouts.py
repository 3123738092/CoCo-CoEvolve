"""Generate the five seeded completions per frozen prompt in the vLLM environment."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
from time import monotonic

from vllm import LLM, SamplingParams
from vllm.lora.request import LoRARequest


def atomic_json(path, record):
    tmp = path.with_suffix('.tmp')
    with tmp.open('w', encoding='utf-8') as stream:
        json.dump(record, stream, ensure_ascii=False)
    tmp.replace(path)


def sample(model, request, prompts, directory, config):
    directory.mkdir(parents=True, exist_ok=True)
    receipt = directory / 'config.json'
    if receipt.exists() and json.loads(receipt.read_text()) != config:
        raise ValueError(f'Rollout cache configuration changed: {directory}')
    atomic_json(receipt, config)
    tokenizer = model.get_tokenizer()
    for start in range(0, len(prompts), 64):
        pending = [(directory / (sha256(row['id'].encode()).hexdigest() + '.json'), row)
                   for row in prompts[start:start + 64]]
        pending = [(path, row) for path, row in pending if not path.is_file()]
        if not pending:
            continue
        inputs, settings = [], []
        for _, item in pending:
            conversation = [{'role': 'user', 'content': item['prompt']}]
            tokens = tokenizer.apply_chat_template(conversation, tokenize=True, add_generation_prompt=True,
                                                   return_dict=False)
            if len(tokens) + config['max_tokens'] > config['max_model_len']:
                raise ValueError(f"Context exceeds model limit: {item['id']}")
            inputs.append({'prompt_token_ids': tokens})
            settings.append(SamplingParams(n=5, max_tokens=config['max_tokens'], temperature=1.,
                                           top_k=-1, top_p=1., seed=item['seed']))
        start_time = monotonic()
        results = model.generate(inputs, settings, lora_request=request, use_tqdm=False)
        for (path, row), answer in zip(pending, results, strict=True):
            if len(answer.outputs) != 5:
                raise ValueError(f"Unexpected rollout count for {row['id']}")
            atomic_json(path, dict(**row, responses=[o.text for o in answer.outputs]))
        print(directory.name, min(start + 64, len(prompts)), '/', len(prompts),
              'seconds', round(monotonic() - start_time, 2), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--inputs', type=Path, nargs='+', required=True)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--base', type=Path, required=True)
    parser.add_argument('--adapter', type=Path, required=True)
    parser.add_argument('--memory-utilization', type=float, default=.5)
    parser.add_argument('--max-model-len', type=int, default=16384)
    parser.add_argument('--max-tokens', type=int, default=256)
    parser.add_argument('--max-num-seqs', type=int, default=96)
    parser.add_argument('--max-num-batched-tokens', type=int, default=8192)
    args = parser.parse_args()
    model = LLM(model=str(args.base.resolve()), dtype='bfloat16', enable_lora=True,
                max_lora_rank=32, max_model_len=args.max_model_len, max_num_seqs=args.max_num_seqs,
                max_num_batched_tokens=args.max_num_batched_tokens, gpu_memory_utilization=args.memory_utilization,
                enforce_eager=True, generation_config='vllm')
    request = LoRARequest('coco', 1, str(args.adapter.resolve()))
    for path in args.inputs:
        payload = path.read_bytes()
        config = dict(engine='vllm', input_sha256=sha256(payload).hexdigest(),
                      base_revision=args.base.name, adapter_revision=args.adapter.name,
                      max_model_len=args.max_model_len, max_tokens=args.max_tokens, n=5,
                      dtype='bfloat16', temperature=1.0, max_num_seqs=args.max_num_seqs,
                      max_num_batched_tokens=args.max_num_batched_tokens)
        prompts = [json.loads(line) for line in payload.splitlines()]
        sample(model, request, prompts, args.out / path.stem, config)


if __name__ == '__main__':
    main()

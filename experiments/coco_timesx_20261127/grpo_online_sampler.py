"""Isolated vLLM worker for online TimesX GRPO, using one snapshot per update."""
import argparse
from hashlib import sha256
import json
import os
from pathlib import Path
import socket
from time import monotonic


def adapter_hash(path):
    digest = sha256()
    for name in ('adapter_config.json', 'adapter_model.safetensors'):
        digest.update(name.encode())
        with (Path(path) / name).open('rb') as f:
            for part in iter(lambda: f.read(1024 * 1024), b''):
                digest.update(part)
    return digest.hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--socket-fd', type=int, required=True)
    parser.add_argument('--base', required=True)
    parser.add_argument('--memory-utilization', type=float, required=True)
    args = parser.parse_args()

    from vllm import LLM, SamplingParams, __version__
    from vllm.lora.request import LoRARequest

    with socket.socket(fileno=args.socket_fd) as connection, connection.makefile('rwb') as stream:
        def reply(payload):
            stream.write(json.dumps(payload, allow_nan=False).encode() + b'\n')
            stream.flush()

        model = LLM(model=args.base, dtype='bfloat16', enable_lora=True, max_lora_rank=32,
                    max_model_len=8192, max_num_seqs=96, max_num_batched_tokens=8192,
                    gpu_memory_utilization=args.memory_utilization, enforce_eager=True,
                    generation_config='vllm')
        reply(dict(ready=True, worker_pid=os.getpid(), physical_gpu=os.environ['CUDA_VISIBLE_DEVICES'],
                   vllm_version=__version__))
        latest = -1
        for line in stream:
            request = json.loads(line)
            if request.get('close'):
                return
            policy = request['policy_step']
            path = request['adapter']
            digest = adapter_hash(path)
            if policy <= latest or digest != request['adapter_sha256']:
                raise ValueError('Sampler received a stale or altered GRPO policy snapshot')
            tokens = [item['tokens'] for item in request['prompts']]
            if any(len(ids) + request['max_tokens'] > 8192 for ids in tokens):
                raise ValueError('A TimesX prompt exceeds the online worker context budget')
            settings = [SamplingParams(n=request['group_size'], max_tokens=request['max_tokens'],
                                       temperature=1., top_k=-1, top_p=1., logprobs=0,
                                       seed=item['seed']) for item in request['prompts']]
            start = monotonic()
            outputs = model.generate([{'prompt_token_ids': ids} for ids in tokens], settings,
                                     lora_request=LoRARequest(f'policy-{policy}', policy + 1, path),
                                     use_tqdm=False)
            groups = []
            for item, expected, output in zip(request['prompts'], tokens, outputs, strict=True):
                if output.prompt_token_ids != expected or len(output.outputs) != request['group_size']:
                    raise ValueError('Sampler prompt or rollout count differs from the request')
                trajectories = []
                for sample in output.outputs:
                    ids = list(sample.token_ids)
                    old = [float(distribution[token].logprob)
                           for token, distribution in zip(ids, sample.logprobs, strict=True)]
                    if not ids:
                        raise ValueError('Sampler returned an empty completion')
                    trajectories.append(dict(tokens=ids, old_logprobs=old, finish_reason=sample.finish_reason))
                groups.append(dict(id=item['id'], trajectories=trajectories))
            latest = policy
            reply(dict(policy_step=policy, adapter_sha256=digest, groups=groups,
                       sampling_seconds=round(monotonic() - start, 4)))


if __name__ == '__main__':
    main()

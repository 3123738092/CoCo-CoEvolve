"""Train a fresh Qwen LoRA on frozen TimesX train windows using CoCo Eq. (7).

Use the CoCo project environment (vendor/src on PYTHONPATH and pinned HF models
in HF_HOME). The resulting checkpoint/adapter is a PEFT LoRA for the original
Qwen base. Pass it to vllm_rollouts.py as --adapter and regenerate all M/C
caches before fitting the downstream Chronos-2 adapter.

A resource probe may use --steps 1 --prompts-per-step 1. Those overrides are
only for verifying execution. The default logical group and prompt batch follow
Appendix E.1. Policy clipping and optional reference KL are explicit options
because the paper does not supply all of its PrimeRL configuration.
"""
import argparse
from contextlib import nullcontext
from dataclasses import dataclass
from hashlib import sha256
import json
import math
import os
import socket
import subprocess
from pathlib import Path
import random
import tempfile
from time import monotonic

import numpy as np
import torch
import torch.nn.functional as F


EPSILON = 1e-8


@dataclass
class Rollout:
    tokens: torch.Tensor
    prompt_length: int
    old_logprobs: torch.Tensor
    reference_logprobs: torch.Tensor | None
    advantage: float


def file_hash(path):
    with path.open('rb') as stream:
        return sha256(stream.read()).hexdigest()


def train_rows(path):
    with path.open(encoding='utf-8') as stream:
        for line in stream:
            row = json.loads(line)
            if row['split'] == 'train':
                yield row


def load_training_data(args):
    freeze = json.loads(args.freeze.read_text())
    for path, field in ((args.inputs, 'input_sha256'), (args.labels, 'labels_sha256')):
        if file_hash(path) != freeze[field]:
            raise ValueError(f'File differs from the frozen TimesX export: {path}')
    rows = list(train_rows(args.inputs))
    label_rows = list(train_rows(args.labels))
    labels = {row['id']: np.asarray(row['values'], dtype=np.float32) for row in label_rows}
    ids = {row['id'] for row in rows}
    if len(ids) != len(rows) or len(labels) != len(label_rows) or ids != labels.keys() or not ids:
        raise ValueError('Expected one matching train label for each unique training window')
    if len(rows) != freeze['counts']['train']:
        raise ValueError('Training window count differs from the frozen export')
    for row in rows:
        target = labels[row['id']]
        if (target.shape != (len(row['forecast_timestamps']),) or not target.size
                or not np.isfinite(target).all()):
            raise ValueError(f"Invalid training target: {row['id']}")
    return rows, labels, freeze


def reward_and_advantage(history_error, errors, valid=None):
    errors = np.asarray(errors, dtype=np.float64)
    if not (np.isfinite(history_error) and history_error >= 0
            and np.isfinite(errors).all() and (errors >= 0).all()):
        raise ValueError('Forecast reward requires finite, nonnegative errors')
    rewards = 1. / (1. + errors / (history_error + EPSILON))
    if valid is not None:
        rewards = np.where(valid, rewards, 0.)
    advantages = (rewards - rewards.mean()) / (rewards.std() + EPSILON)
    return rewards, advantages


def trim_rollouts(sequences, prompt_length, stop_ids):
    trimmed = []
    for sequence in sequences.cpu():
        completion = sequence[prompt_length:]
        if completion.numel() == 0:
            raise ValueError('Generation returned an empty completion')
        for index, token in enumerate(completion.tolist()):
            if token in stop_ids:
                completion = completion[:index + 1]
                break
        trimmed.append(completion.clone())
    return trimmed


@torch.no_grad()
def generate_group(model, tokenizer, prompt_ids, args):
    model.eval()
    input_ids = prompt_ids.to(model.device).unsqueeze(0)
    eos = model.generation_config.eos_token_id
    stops = set(eos if isinstance(eos, list) else ([eos] if eos is not None else []))
    pad = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else tokenizer.eos_token_id
    if pad is not None:
        stops.add(pad)
    result = []
    for offset in range(0, args.group_size, args.rollout_microbatch):
        count = min(args.rollout_microbatch, args.group_size - offset)
        output = model.generate(input_ids=input_ids, attention_mask=torch.ones_like(input_ids),
                                do_sample=True, temperature=1., top_p=1., top_k=0,
                                pad_token_id=pad, num_return_sequences=count,
                                max_new_tokens=args.max_new_tokens, use_cache=True, logits_to_keep=1)
        result.extend(trim_rollouts(output, prompt_ids.numel(), stops))
    return result


def completion_logprobs(model, tokens, prompt_length):
    ids = tokens.to(model.device).unsqueeze(0)
    completion_length = ids.shape[1] - prompt_length
    # The logit immediately before each completion token predicts that token.
    logits = model(input_ids=ids, use_cache=False,
                   logits_to_keep=completion_length + 1).logits[:, :-1].float()
    sampled = ids[:, prompt_length:]
    return F.log_softmax(logits, dim=-1).gather(-1, sampled.unsqueeze(-1)).flatten()


def policy_loss(new, old, reference, advantage, clip, beta):
    ratio = (new - old).clamp(-20, 20).exp()
    unclipped = ratio * advantage
    clipped = ratio.clamp(1 - clip, 1 + clip) * advantage
    objective = torch.minimum(unclipped, clipped)
    if reference is not None and beta:
        delta = reference - new
        objective = objective - beta * (delta.clamp(max=20).expm1() - delta)
    return -objective.mean()


class FrozenJudge:
    def __init__(self, path, device):
        from chronos.chronos2 import Chronos2Pipeline
        from coco_ts.model import covariate_frames, normalize_history

        dtype = torch.bfloat16 if str(device).startswith('cuda') else torch.float32
        self.pipeline = Chronos2Pipeline.from_pretrained(path, local_files_only=True,
                                                         device_map=device, torch_dtype=dtype)
        self.pipeline.model.eval().requires_grad_(False)
        self.covariate_frames = covariate_frames
        self.normalize_history = normalize_history
        self.history_errors = {}

    @torch.inference_mode()
    def score(self, row, target, trajectories):
        x, mean, std, _ = self.normalize_history(row['history'])
        # Constant windows use one native unit, matching the F-side training fallback.
        scale = std if std > 0 else 1.
        y = (target - mean) / (scale + EPSILON)
        horizon = len(y)
        if row['id'] not in self.history_errors:
            forecasts, _ = self.pipeline.predict_quantiles([x], prediction_length=horizon,
                                                            quantile_levels=[.5], predict_batches_jointly=False)
            prediction = forecasts[0].float().cpu().numpy().reshape(horizon)
            self.history_errors[row['id']] = float(np.abs(prediction - y).mean())
        inputs = []
        seed = int(sha256(row['id'].encode()).hexdigest()[:7], 16)
        for trajectory in trajectories:
            forecast = ((np.asarray(trajectory, dtype=np.float64) - mean) / (scale + EPSILON)).astype(np.float32)
            # Reuse the paper's shifted M builder. Equal noise across this group isolates the rollout contribution.
            past, future = self.covariate_frames(x[None], forecast[None], None, [scale],
                                                seed=seed, use_confidence=False)
            inputs.append(dict(target=x, past_covariates={'llm_cov': past['llm_cov'].to_numpy()},
                               future_covariates={'llm_cov': future['llm_cov'].to_numpy()}))
        forecasts, _ = self.pipeline.predict_quantiles(inputs, prediction_length=horizon,
                                                        quantile_levels=[.5], predict_batches_jointly=False)
        errors = [float(np.abs(p.float().cpu().numpy().reshape(horizon) - y).mean()) for p in forecasts]
        return self.history_errors[row['id']], errors


def prompt_for(row, tokenizer):
    from coco_ts.prompt import build_forecast_prompt
    from run_coco import context_texts

    horizon = len(row['forecast_timestamps'])
    prompt = build_forecast_prompt(context_texts(row, 'native'), row['history'], horizon,
                                   timestamps=row['history_timestamps'],
                                   forecast_timestamps=row['forecast_timestamps'], text_window=10)
    messages = [{'role': 'user', 'content': prompt}]
    return tokenizer.apply_chat_template(messages, tokenize=True, add_generation_prompt=True,
                                         return_tensors='pt', return_dict=False)[0]


def collect_group(model, tokenizer, judge, row, target, args, prompt_ids=None, sampled=None):
    from coco_ts.parsing import parse_forecast

    if prompt_ids is None:
        prompt_ids = prompt_for(row, tokenizer)
    completions = (generate_group(model, tokenizer, prompt_ids, args) if sampled is None
                   else [torch.tensor(item['tokens'], dtype=torch.long) for item in sampled])
    forecasts, methods, valid = [], [], []
    horizon = len(target)
    for index, completion in enumerate(completions):
        text = tokenizer.decode(completion, skip_special_tokens=True)
        values, info = parse_forecast(text, horizon, index, row['history'])
        if len(values) != horizon or not np.isfinite(values).all():
            values = [row['history'][-1]] * horizon
            info = {'parse_ok': False, 'method': 'nonfinite_fallback'}
        forecasts.append(values)
        methods.append(info['method'])
        valid.append(info['parse_ok'])
    baseline, errors = judge.score(row, target, forecasts)
    rewards, advantages = reward_and_advantage(baseline * horizon, np.asarray(errors) * horizon, valid)
    result = []
    for index, (completion, advantage) in enumerate(zip(completions, advantages, strict=True)):
        tokens = torch.cat((prompt_ids, completion))
        with torch.no_grad():
            old = (completion_logprobs(model, tokens, prompt_ids.numel()).cpu() if sampled is None
                   else torch.tensor(sampled[index]['old_logprobs'], dtype=torch.float32))
            reference = None
            if args.beta:
                with model.disable_adapter():
                    reference = completion_logprobs(model, tokens, prompt_ids.numel()).cpu()
        result.append(Rollout(tokens, prompt_ids.numel(), old, reference, float(advantage)))
    record = dict(id=row['id'], baseline_mae=baseline, rollout_mae=errors,
                  rewards=rewards.tolist(), advantages=advantages.tolist(), parse_methods=methods)
    return result, record


class OnlineSampler:
    def __init__(self, args, base):
        self.args = args
        self.base = base

    def __enter__(self):
        env = os.environ.copy()
        env.pop('PYTHONPATH', None)
        env.update(CUDA_VISIBLE_DEVICES=self.args.sampler_gpu, HF_HUB_OFFLINE='1',
                   VLLM_USE_FLASHINFER_SAMPLER='0', TOKENIZERS_PARALLELISM='false')
        self.connection, child = socket.socketpair()
        self.connection.settimeout(1800)
        self.stream = self.connection.makefile('rwb')
        try:
            self.process = subprocess.Popen(
                [self.args.sampler_python, str(Path(__file__).with_name('grpo_online_sampler.py')),
                 '--socket-fd', str(child.fileno()), '--base', str(self.base),
                 '--memory-utilization', str(self.args.sampler_memory_utilization)],
                env=env, pass_fds=(child.fileno(),))
        finally:
            child.close()
        try:
            self.info = self.receive()
            if self.info.get('ready') is not True or self.info.get('physical_gpu') != self.args.sampler_gpu:
                raise RuntimeError('Online sampler reported an unexpected GPU assignment')
            print('online_sampler', json.dumps(self.info), flush=True)
        except BaseException:
            self.__exit__(None, None, None)
            raise
        return self

    def send(self, payload):
        self.stream.write(json.dumps(payload).encode() + b'\n')
        self.stream.flush()

    def receive(self):
        line = self.stream.readline()
        if not line:
            raise RuntimeError(f'Online sampler disconnected with return code {self.process.poll()}')
        return json.loads(line)

    def sample(self, model, rows, prompts, step):
        from grpo_online_sampler import adapter_hash

        with tempfile.TemporaryDirectory(prefix='.online-policy-', dir=self.args.out) as temp:
            adapter = Path(temp).resolve() / 'adapter'
            model.save_pretrained(adapter)
            digest = adapter_hash(adapter)
            items = [dict(id=row['id'], tokens=ids.tolist(),
                          seed=int(sha256(f"{self.args.seed}:{step}:{row['id']}".encode()).hexdigest()[:8], 16))
                     for row, ids in zip(rows, prompts, strict=True)]
            self.send(dict(policy_step=step, adapter=str(adapter), adapter_sha256=digest,
                           max_tokens=self.args.max_new_tokens, group_size=self.args.group_size, prompts=items))
            result = self.receive()
        if result['adapter_sha256'] != digest or result['policy_step'] != step:
            raise RuntimeError('Online sampler answered for a different policy snapshot')
        groups = result['groups']
        for row, group in zip(rows, groups, strict=True):
            if group['id'] != row['id'] or len(group['trajectories']) != self.args.group_size:
                raise ValueError('Online sampler returned a mismatched rollout group')
        return groups, {k: result[k] for k in ('policy_step', 'adapter_sha256', 'sampling_seconds')}

    def __exit__(self, *_):
        try:
            if self.process.poll() is None:
                self.send({'close': True})
        except (BrokenPipeError, OSError):
            pass
        finally:
            self.stream.close()
            self.connection.close()
            try:
                self.process.wait(timeout=15)
            except subprocess.TimeoutExpired:
                self.process.terminate()
                self.process.wait(timeout=15)


def optimize(model, optimizer, trainable, rollouts, args):
    model.train()
    mean_loss = 0.
    for _ in range(args.policy_epochs):
        optimizer.zero_grad(set_to_none=True)
        mean_loss = 0.
        for response in rollouts:
            new = completion_logprobs(model, response.tokens, response.prompt_length)
            old = response.old_logprobs.to(new.device)
            reference = response.reference_logprobs.to(new.device) if response.reference_logprobs is not None else None
            loss = policy_loss(new, old, reference, response.advantage, args.clip, args.beta)
            if not torch.isfinite(loss):
                raise FloatingPointError('Nonfinite GRPO loss')
            (loss / len(rollouts)).backward()
            mean_loss += float(loss.detach()) / len(rollouts)
        torch.nn.utils.clip_grad_norm_(trainable, 1., error_if_nonfinite=True)
        optimizer.step()
    return mean_loss


def save_checkpoint(model, optimizer, sampler, step, out):
    destination = out / f'checkpoint-{step:06d}'
    with tempfile.TemporaryDirectory(prefix='.checkpoint-', dir=out) as temporary:
        staging = Path(temporary) / 'state'
        staging.mkdir()
        model.save_pretrained(staging / 'adapter')
        torch.save(dict(step=step, optimizer=optimizer.state_dict(), sampler=sampler.getstate(),
                        torch_rng=torch.get_rng_state(),
                        cuda_rng=torch.cuda.get_rng_state_all() if torch.cuda.is_available() else []),
                   staging / 'state.pt')
        staging.rename(destination)
    return destination


def run(args):
    from peft import LoraConfig, PeftModel, TaskType, get_peft_model
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from run_coco import checkpoint, REVISIONS, write_json

    windows, labels, freeze = load_training_data(args)
    sampler = random.Random(args.seed)
    torch.manual_seed(args.seed)
    config = dict(train_windows=len(windows), input_sha256=freeze['input_sha256'],
                  labels_sha256=freeze['labels_sha256'], qwen_revision=REVISIONS['llm_revision'],
                  chronos_revision=REVISIONS['chronos_revision'],
                  init='fresh_base_qwen_lora', judge='frozen_base_chronos2', invalid_rollout_reward=0.,
                  **{k: getattr(args, k) for k in ('group_size', 'prompts_per_step', 'rollout_microbatch',
                     'max_new_tokens', 'learning_rate', 'seed', 'beta', 'clip', 'policy_epochs')})
    if args.sampler_gpu is not None:
        config['sampler'] = dict(engine='vllm', physical_gpu=args.sampler_gpu, trainer_gpu=os.environ.get('CUDA_VISIBLE_DEVICES'), memory_utilization=args.sampler_memory_utilization)
    receipt = args.out / 'config.json'
    if args.resume is None:
        args.out.mkdir(parents=True, exist_ok=False)
        write_json(receipt, config)
    else:
        if args.resume.resolve().parent != args.out.resolve() or json.loads(receipt.read_text()) != config:
            raise ValueError('Resume must use a checkpoint in the same run and the same configuration')
        if any(p.name > args.resume.name for p in args.out.glob('checkpoint-*')):
            raise ValueError('Resume from the latest checkpoint of this run')
    base_path = checkpoint('llm_base')
    device = torch.device(args.device)
    dtype = torch.bfloat16 if device.type == 'cuda' else torch.float32
    tokenizer = AutoTokenizer.from_pretrained(base_path, local_files_only=True)
    base = AutoModelForCausalLM.from_pretrained(base_path, local_files_only=True,
                                               device_map=str(device), torch_dtype=dtype)
    if args.resume is None:
        lora = LoraConfig(task_type=TaskType.CAUSAL_LM, r=32, lora_alpha=64, lora_dropout=0.,
                          bias='none', target_modules=['q_proj','k_proj','v_proj','o_proj',
                                                       'gate_proj','up_proj','down_proj'])
        model = get_peft_model(base, lora)
    else:
        model = PeftModel.from_pretrained(base, args.resume / 'adapter', is_trainable=True)
    model.peft_config['default'].base_model_name_or_path = 'Qwen/Qwen3-4B-Instruct-2507'
    model.peft_config['default'].revision = REVISIONS['llm_revision']
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={'use_reentrant': False})
    model.enable_input_require_grads()
    trainable = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(trainable, lr=args.learning_rate)
    judge = FrozenJudge(checkpoint('chronos_base'), args.judge_device or args.device)
    first_step = 1
    if args.resume is not None:
        state = torch.load(args.resume / 'state.pt', map_location='cpu', weights_only=True)
        optimizer.load_state_dict(state['optimizer'])
        sampler.setstate(state['sampler'])
        torch.set_rng_state(state['torch_rng'])
        if state['cuda_rng']:
            torch.cuda.set_rng_state_all(state['cuda_rng'])
        first_step = state['step'] + 1
    if first_step > args.steps:
        raise ValueError('Requested step budget has already been reached')
    log_path = ('steps.jsonl' if args.resume is None
                else f'steps-resume-{args.resume.name}.jsonl')
    worker = OnlineSampler(args, base_path) if args.sampler_gpu is not None else nullcontext()
    with worker as online, (args.out / log_path).open('a', encoding='utf-8') as log:
        for step in range(first_step, args.steps + 1):
            started = monotonic()
            rollouts, records = [], []
            selected = sampler.sample(windows, min(args.prompts_per_step, len(windows)))
            prompts = [prompt_for(row, tokenizer) for row in selected] if online is not None else [None] * len(selected)
            groups, sampling = online.sample(model, selected, prompts, step - 1) if online is not None else (None, None)
            for index, (row, prompt) in enumerate(zip(selected, prompts, strict=True)):
                sampled = groups[index]['trajectories'] if groups is not None else None
                group, record = collect_group(model, tokenizer, judge, row, labels[row['id']], args,
                                              prompt_ids=prompt, sampled=sampled)
                rollouts.extend(group)
                records.append(record)
            loss = optimize(model, optimizer, trainable, rollouts, args)
            mean_reward = float(np.mean([r['rewards'] for r in records]))
            if step % args.save_every == 0 or step == args.steps:
                saved = save_checkpoint(model, optimizer, sampler, step, args.out)
                write_json(args.out / 'latest.json', dict(step=step, adapter=str(saved / 'adapter')))
            elapsed = round(monotonic() - started, 3)
            log.write(json.dumps(dict(step=step, loss=loss, mean_reward=mean_reward, groups=records,
                                      sampling=sampling, elapsed_seconds=elapsed), allow_nan=False) + '\n')
            log.flush()
            print(f'step {step} prompts {len(records)} rollouts {len(rollouts)} loss {loss:.6f} '
                  f'reward {mean_reward:.6f} elapsed_seconds {elapsed} sampling {sampling}', flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('inputs', 'labels', 'freeze', 'out'):
        parser.add_argument(f'--{name}', type=Path, required=True)
    parser.add_argument('--resume', type=Path)
    parser.add_argument('--device', default='cuda:0')
    parser.add_argument('--judge-device')
    parser.add_argument('--sampler-gpu', help='Physical GPU index for the separate vLLM worker')
    parser.add_argument('--sampler-python', default='/path/to/research/venvs/kairos-rl/bin/python')
    parser.add_argument('--sampler-memory-utilization', type=float, default=.5)
    parser.add_argument('--steps', type=int, default=500)
    parser.add_argument('--save-every', type=int, default=25)
    parser.add_argument('--prompts-per-step', type=int, default=256)
    parser.add_argument('--group-size', type=int, default=8)
    parser.add_argument('--rollout-microbatch', type=int, default=2)
    parser.add_argument('--max-new-tokens', type=int, default=256)
    parser.add_argument('--learning-rate', type=float, default=1e-6)
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--policy-epochs', type=int, default=1)
    parser.add_argument('--clip', type=float, default=.2)
    parser.add_argument('--beta', type=float, default=0.)
    args = parser.parse_args()
    if min(args.steps, args.save_every, args.prompts_per_step, args.rollout_microbatch,
           args.max_new_tokens, args.policy_epochs) < 1 or args.group_size < 2:
        parser.error('Positive budgets and a group size of at least 2 are required')
    if not (0 < args.clip < 1 and math.isfinite(args.beta) and args.beta >= 0
            and math.isfinite(args.learning_rate) and args.learning_rate > 0):
        parser.error('Invalid clipping, KL or learning rate')
    if args.sampler_gpu is not None:
        visible = os.environ.get('CUDA_VISIBLE_DEVICES', '').split(',')
        if not args.sampler_gpu.isdecimal() or len(visible) != 1 or not visible[0].isdecimal() or args.sampler_gpu in visible:
            parser.error('Online sampling requires distinct physical GPU indices for trainer and sampler')
        if not 0 < args.sampler_memory_utilization < 1:
            parser.error('Sampler memory utilization must be between 0 and 1')
    run(args)


if __name__ == '__main__':
    main()

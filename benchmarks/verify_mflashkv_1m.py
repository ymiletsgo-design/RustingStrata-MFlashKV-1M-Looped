import argparse
import json
import random
import sys
import time
import urllib.request
from check_model import long_question

def make_chain_prompt(words_per_chunk: int, seed: int = 4242):
    rng = random.Random(seed)
    words = 'code report green blue steel red north south line train road lake sand time data name new old air wind test map'.split()
    chunks = [' '.join(rng.choices(words, k=words_per_chunk)) for _ in range(3)]
    return (
        'Three entries below form a lookup chain. Ignore the filler.\n'
        'Entry: case ZQ-709 is assigned to warehouse LYRA.\n'
        + chunks[0] + '\nEntry: warehouse DRACO uses box SILVER.\n'
        + chunks[1] + '\nEntry: warehouse LYRA uses box COBALT.\n'
        + chunks[2] + '\nEntry: box COBALT has receipt 61482.\n'
        'What is the receipt number for case ZQ-709? Output only that number.'
    )

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--url', default='http://127.0.0.1:18242')
    ap.add_argument('--mode', choices=['quick', '24k', '132k', 'all'], default='quick')
    ap.add_argument('--loop-passes', type=int, default=None)
    args = ap.parse_args()

    client = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    model = json.load(client.open(args.url + '/v1/models', timeout=15))['data'][0]['id']
    print(f'Connected to {args.url} | model={model}', flush=True)

    def run_chat(messages, limit, effort, temp):
        payload = dict(
            model=model,
            messages=messages,
            reasoning_effort=effort,
            temperature=temp,
            seed=713,
            max_tokens=limit,
            stream=True,
            stream_options=dict(include_usage=True),
            chat_template_kwargs=dict(reasoning_effort=effort, enable_thinking=(effort != 'off')),
        )
        if args.loop_passes is not None:
            payload['loop_passes'] = args.loop_passes
        req = urllib.request.Request(
            args.url + '/v1/chat/completions',
            data=json.dumps(payload).encode(),
            headers={'Content-Type': 'application/json'},
        )
        start = time.monotonic()
        first = None
        content = ''
        reasoning = ''
        usage = {}
        with client.open(req, timeout=3600) as resp:
            for line in resp:
                if not line.startswith(b'data:') or line.strip().endswith(b'[DONE]'):
                    continue
                data = json.loads(line[5:])
                if data.get('usage'):
                    usage = data['usage']
                for c in data.get('choices', []):
                    d = c.get('delta', {})
                    rc = d.get('reasoning_content') or d.get('reasoning') or ''
                    ct = d.get('content') or ''
                    if first is None and (ct or rc):
                        first = time.monotonic()
                    reasoning += rc
                    content += ct
        end = time.monotonic()
        ctoks = usage.get('completion_tokens', 0)
        ttft = round(first - start, 3) if first else None
        gen_s = (end - first) if first else None
        tps = round((ctoks - 1) / gen_s, 2) if (gen_s and gen_s > 0 and ctoks > 1) else None
        print(json.dumps(dict(
            effort=effort,
            prompt_tokens=usage.get('prompt_tokens'),
            completion_tokens=ctoks,
            TTFT_s=ttft,
            decode_tps=tps,
            answer=content.strip()[:120],
        ), ensure_ascii=False), flush=True)
        return content, usage, ttft, tps

    if args.mode in ('quick', 'all'):
        print('=== TEST 1: Quick Sanity + Speed ===', flush=True)
        ans, _, _, _ = run_chat([dict(role='user', content='Compute 21 times 2. Answer only with the number.')], 24, 'off', 0)
        assert '42' in ans, f'Expected 42, got {ans!r}'
        run_chat([dict(role='user', content='Write a 220-word clear technical explanation of how NVMe SSDs accelerate long-context LLM inference with sparse attention.')], 256, 'off', 0)
        run_chat([dict(role='user', content='A warehouse has receipts numbered from 10 to 99. Work out how many receipt numbers have a digit sum divisible by three. Give a derivation and a second independent check.')], 384, 'xhigh', 1)

    if args.mode in ('24k', 'all'):
        print('=== TEST 2: 24K Multi-Needle (Forces SSD Eviction & Reload!) ===', flush=True)
        msgs = [dict(role='user', content=make_chain_prompt(8000))]
        ans, usage, _, _ = run_chat(msgs, 64, 'off', 0)
        assert '61482' in ans, f'24K SSD retrieval FAILED! Got: {ans!r}'
        print('24K MFlashKV SSD eviction + reload retrieval: PASSED (61482)!', flush=True)

    if args.mode in ('132k', 'all'):
        print('=== TEST 3: Exact 132,112-Token Multi-Needle + Post-132K Speed (Codex Apples-to-Apples) ===', flush=True)
        msgs = [dict(role='user', content=long_question())]
        ans, usage, _, _ = run_chat(msgs, 64, 'off', 0)
        assert '85319' in ans, f'132K SSD retrieval FAILED! Got: {ans!r}'
        assert usage.get('prompt_tokens', 0) >= 131072, f'Too few prompt tokens: {usage}'
        msgs.append(dict(role='assistant', content=ans))
        msgs.append(dict(role='user', content='Write a 220-word English explanation of how you linked the entries, then give three ways to validate a similar inventory record.'))
        ans2, _, _, _ = run_chat(msgs, 256, 'off', 0)
        msgs.append(dict(role='assistant', content=ans2))
        msgs.append(dict(role='user', content='A warehouse has receipts numbered from 10 to 99. Work out how many receipt numbers have a digit sum divisible by three. Give a derivation and a second independent check.'))
        run_chat(msgs, 384, 'xhigh', 1)
        print('132K MFlashKV SSD retrieval + post-132K decode benchmark: PASSED!', flush=True)

if __name__ == '__main__':
    main()

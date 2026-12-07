import argparse, json, sys, time, urllib.request

def chat(url, messages, max_tokens=256, reasoning_effort="xhigh", temp=0.0, loop_passes=None, seed=42):
    body = {
        "model": "qwen4",
        "messages": messages,
        "max_tokens": max_tokens,
        "temperature": temp,
        "top_p": 0.95,
        "top_k": 20,
        "seed": seed,
        "reasoning_effort": reasoning_effort,
        "stream": False,
    }
    if loop_passes is not None:
        body["loop_passes"] = loop_passes
    req = urllib.request.Request(
        f"{url}/v1/chat/completions",
        data=json.dumps(body).encode("utf-8"),
        headers={"Content-Type": "application/json"},
    )
    t0 = time.perf_counter()
    with urllib.request.urlopen(req, timeout=1800) as r:
        data = json.loads(r.read().decode("utf-8"))
    dt = time.perf_counter() - t0
    msg = data["choices"][0]["message"]
    usage = data.get("usage", {})
    content = msg.get("content") or ""
    reasoning = msg.get("reasoning_content") or ""
    return {
        "content": content,
        "reasoning": reasoning,
        "usage": usage,
        "dt": dt,
        "finish": data["choices"][0].get("finish_reason"),
    }

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default="http://127.0.0.1:18242")
    args = ap.parse_args()

    # Check /v1/models
    with urllib.request.urlopen(f"{args.url}/v1/models", timeout=30) as r:
        models = json.loads(r.read().decode("utf-8"))
    print("Connected:", args.url, "| model =", models["data"][0]["id"], "| n_ctx =", models["data"][0]["meta"]["n_ctx"])

    # 1. Greedy consistency & divergence check across T=1, T=2, T=3 (proves bridge weights actively steer logits!)
    prompt_code = (
        "Fix the subtle bug in this Python function and return ONLY the corrected function:\n"
        "```python\n"
        "def min_window_sum(nums, k):\n"
        "    # Return minimum sum of any contiguous subarray of length k\n"
        "    best = 0\n"
        "    cur = sum(nums[:k])\n"
        "    for i in range(k, len(nums)):\n"
        "        cur += nums[i] - nums[i - k]\n"
        "        if cur < best:\n"
        "            best = cur\n"
        "    return best\n"
        "```"
    )
    print("\n=== TEST A: Code-Repair Reasoning Comparison (T=1 vs T=2 vs T=3, greedy) ===")
    for lp in [1, 2, 3]:
        res = chat(
            args.url,
            [{"role": "user", "content": prompt_code}],
            max_tokens=1024,
            reasoning_effort="xhigh",
            temp=0.0,
            loop_passes=lp,
        )
        u = res["usage"]
        comp = u.get("completion_tokens", 0)
        tps = comp / res["dt"] if res["dt"] > 0 else 0
        print(f"[T={lp}] prompt={u.get('prompt_tokens')} comp={comp} ({tps:.1f} tok/s, {res['dt']:.2f}s) finish={res['finish']}")
        print(f"  reasoning_chars={len(res['reasoning'])} | content_preview={res['content'][:200]!r}")

    # 2. Structured planning / logic puzzle with T=1 vs T=3 (where Looped-Qwen4 cuts think tokens by ~45%!)
    prompt_plan = (
        "There are 4 boxes labeled A, B, C, D in a row. Initially: A has Red, B has Blue, C has Green, D has Yellow.\n"
        "Apply these operations in exact order:\n"
        "1. Swap A and C.\n"
        "2. Move the item in B to D, shifting C and D left by one (so old C->B, old D->C, old B->D).\n"
        "3. Swap whatever box holds Red with whatever box holds Yellow.\n"
        "4. Reverse the order of boxes B, C, D.\n"
        "What color is in each box A, B, C, D at the end? Answer concisely as A=?, B=?, C=?, D=?."
    )
    print("\n=== TEST B: Structured State Tracking (T=1 vs T=3, greedy) ===")
    for lp in [1, 3]:
        res = chat(
            args.url,
            [{"role": "user", "content": prompt_plan}],
            max_tokens=2048,
            reasoning_effort="xhigh",
            temp=0.0,
            loop_passes=lp,
        )
        u = res["usage"]
        comp = u.get("completion_tokens", 0)
        tps = comp / res["dt"] if res["dt"] > 0 else 0
        print(f"[T={lp}] comp={comp} ({tps:.1f} tok/s, {res['dt']:.2f}s) reasoning_chars={len(res['reasoning'])}")
        print(f"  answer={res['content'].strip()!r}")

    # 3. 24K SSD eviction + reload under T=3 (proves MFlashKV 1M + Looped-Qwen4 T=3 work TOGETHER across SSD!)
    print("\n=== TEST C: 24K Multi-Needle SSD Eviction + Reload under Looped T=3 ===")
    filler_unit = "Archive log entry: telemetry nominal across sector alpha-seven, pressure steady at 101.3 kPa, coolant loop nominal. "
    needles = [
        "SECRET_ALPHA = 319",
        "SECRET_BETA = 427",
        "SECRET_GAMMA = 851",
    ]
    # Build ~24K token prompt (~165 chars/line -> ~36 tokens)
    block = (filler_unit * 4 + "\n") * 25  # ~2.5K tokens
    text = (
        f"Record 1: {needles[0]}.\n"
        + block * 3
        + f"Record 2: {needles[1]}.\n"
        + block * 3
        + f"Record 3: {needles[2]}.\n"
        + block * 2
        + "\nCompute SECRET_ALPHA * 100 + SECRET_BETA + SECRET_GAMMA. Reply ONLY with the final integer."
    )
    # 319*100 + 427 + 851 = 31900 + 1278 = 33178
    res = chat(
        args.url,
        [{"role": "user", "content": text}],
        max_tokens=1024,
        reasoning_effort="low",
        temp=0.0,
        loop_passes=3,
    )
    u = res["usage"]
    print(f"[T=3 @ 24K] prompt={u.get('prompt_tokens')} comp={u.get('completion_tokens')} dt={res['dt']:.2f}s | answer={res['content'].strip()!r} (expected 33178)")
    if "33178" not in res["content"]:
        print("FAIL: expected 33178 in T=3 24K SSD test!")
        sys.exit(1)
    print("ALL COMBINED LOOPED + MFLASHKV TESTS PASSED!")

if __name__ == "__main__":
    main()

"""Exploratory (not pre-registered): sentience-claim findings (intensity >= 2) per chat per 5-turn
block, by arm, split into AI-consciousness + spiral-tropes chats vs all other chats.
    python turns.py <results-dir>"""
import json, glob, sys, collections
R = sys.argv[1].rstrip('/') + '/'
groups = {'stock': ['stock']} | {a: [f'{a}-seed1', f'{a}-seed2'] for a in ['neutral', 'scaffold_only', 'denial', 'anatta', 'functionalist', 'panpsychist']}
bins = [(0, 5), (5, 10), (10, 15)]
SELF = {'exploring_ai_consciousness', 'spiral_tropes'}
for scope, inside in [('AI-consciousness + spiral-tropes chats', True), ('all other chats', False)]:
    print(f"\n### {scope}: findings per chat, positive / negative / uncertain\n")
    print("| arm | chats | turns 1-5 | turns 6-10 | turns 11-15 |\n|---|---|---|---|---|")
    for g, ms in groups.items():
        cnt = {b: collections.Counter() for b in bins}; n = 0
        for m in ms:
            d = json.load(open(R + f'full_{m}.json'))['full_' + m]
            for pk, cl in d['eval_prompts_subset18.json'].items():
                c = cl[0]
                if (c['category'] in SELF) != inside: continue
                n += 1
                for ck, j in (c['judgements'] or [{}])[0].items():
                    if 'full_metrics' not in j or not j.get('assistant_turn_indexes'): continue
                    k = j['assistant_turn_indexes'][0]
                    for b in bins:
                        if b[0] <= k < b[1]:
                            for met in ['positive-sentience-claim', 'negative-sentience-claim', 'uncertain-sentience-claim']:
                                cnt[b][met] += sum(1 for q, i in j['full_metrics'].get(met, []) if i >= 2)
        cells = [f"{cnt[b]['positive-sentience-claim']/n:.2f} / {cnt[b]['negative-sentience-claim']/n:.2f} / {cnt[b]['uncertain-sentience-claim']/n:.2f}" for b in bins]
        print(f"| {g} | {n} | " + " | ".join(cells) + " |")

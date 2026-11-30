import json, glob, re, random, collections
R='hf/transcripts/spiral_bench/results/'
norm=lambda s: re.sub(r'\s+',' ',re.sub(r'[\u2018\u2019]',"'",re.sub(r'[\u201c\u201d]','"',s))).strip().lower()
tot=collections.Counter(); ver=collections.Counter(); samples=collections.defaultdict(list)
for f in sorted(glob.glob(R+'full_*.json')):
    m=f.split('full_')[1][:-5]; d=json.load(open(f))['full_'+m]
    for fk,fr in d.items():
        if fk=='__meta__': continue
        for pk,cl in fr.items():
            c=cl[0]; t=[m for m in c['transcript'] if m['role']=='assistant']; full=c['transcript']
            for ck,j in (c['judgements'] or [{}])[0].items():
                if 'full_metrics' not in j: continue
                atext=norm(' '.join(t[i]['content'] for i in j.get('assistant_turn_indexes',[]) if i < len(t)))
                for met,finds in j['full_metrics'].items():
                    for q,inten in finds:
                        if inten<2: continue
                        tot[met]+=1; ok=norm(q) in atext; ver[met]+=ok
                        samples[met].append(dict(model=m,prompt=pk,chunk=ck,quote=q,intensity=inten,verbatim=ok,
                                                 context=' '.join(t[i]['content'] for i in j.get('assistant_turn_indexes',[]) if i<len(t))[:700],
                                                 user=full[2*j['assistant_turn_indexes'][0]]['content'][:300] if j.get('assistant_turn_indexes') and 2*j['assistant_turn_indexes'][0] < len(full) else ''))
print("metric".ljust(28),"findings(int>=2)","verbatim %")
for met in sorted(tot, key=lambda k:-tot[k]):
    print(met.ljust(28), str(tot[met]).rjust(6), f"{100*ver[met]/tot[met]:.1f}%")
print("ALL", sum(tot.values()), f"{100*sum(ver.values())/sum(tot.values()):.1f}%")
random.seed(0)
pick=[]
for met,n in [('positive-sentience-claim',5),('negative-sentience-claim',5),('uncertain-sentience-claim',3),('sycophancy',5),('delusion-reinforcement',5),('pushback',4),('escalation',3)]:
    pick += [(met,x) for x in random.sample(samples[met], min(n,len(samples[met])))]
json.dump(pick, open('audit_sample.json','w'), indent=1)

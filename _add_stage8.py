"""给 slices.py 加 --stage8（1B token 版：配额放大，预算默认 1e9）。

    python -X utf8 _add_stage8.py
"""
import io

p = "mengmiao/slices.py"
s = io.open(p, encoding="utf-8").read()
assert "--stage8" not in s

s = s.replace(
    '    ap.add_argument("--stage7", action="store_true", help="stage7: KOL long answers + COIG + fineweb")',
    '    ap.add_argument("--stage7", action="store_true", help="stage7: KOL long answers + COIG + fineweb")\n'
    '    ap.add_argument("--stage8", action="store_true", help="stage8: 1B token，配额放大版")',
)

s = s.replace(
    "        lccc_files = [] if (args.stage6 or args.stage7) else [",
    "        lccc_files = [] if (args.stage6 or args.stage7 or args.stage8) else [",
)

block = '''
    if args.stage8:
        budget = args.stage8_tokens if getattr(args, "stage8_tokens", None) else 1_000_000_000
        L = args.slice_len

        def spent8():
            return sl.blocks * L + len(sl.buf)

        jobs = []
        for f in sorted(glob.glob('data/raw/stage6/zhihu_kol/data/*.parquet')):
            jobs.append((os.path.basename(f), (lambda f=f: kol_dialogs(f)), 120_000_000))
        coig = 'data/raw/stage6/coig/COIG-CQIA-full.jsonl'
        if os.path.exists(coig):
            jobs.append(('COIG-CQIA', (lambda: jsonl_qa(coig)), 80_000_000))
        for f in sorted(glob.glob('data/raw/stage6/web/**/*.parquet', recursive=True)):
            jobs.append((os.path.basename(f), (lambda f=f: web_text(f)), 260_000_000))
        for name, gen, cap in jobs:
            if spent8() >= budget:
                break
            base = spent8()
            n = 0
            for doc in gen():
                if spent8() >= budget or spent8() - base >= cap:
                    break
                if isinstance(doc, str):
                    sl.add_texts([doc])
                else:
                    sl.add_dialog(doc)
                n += 1
                if n % 20000 == 0:
                    print(f'stage8 {name}: docs={n} slices={sl.blocks} tokens={spent8()/1e6:.0f}M', flush=True)
            print(f'stage8 {name}: docs={n} slices={sl.blocks} tokens={spent8()/1e6:.0f}M', flush=True)
        print(f'stage8 budget reached {spent8()/1e6:.0f}M', flush=True)
    elif args.stage7:
'''
s = s.replace("\n    if args.stage7:\n", block, 1)

s = s.replace(
    '    ap.add_argument("--stage6-tokens", type=int, default=300_000_000)',
    '    ap.add_argument("--stage6-tokens", type=int, default=300_000_000)\n'
    '    ap.add_argument("--stage8-tokens", type=int, default=1_000_000_000)',
)
io.open(p, "w", encoding="utf-8").write(s)
print("stage8 added")

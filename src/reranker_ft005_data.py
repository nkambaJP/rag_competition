# =====================================================================
# ft005(2 段目向けのリランカー)の学習データの組み立て(Google Colab で実行すること)
# ---------------------------------------------------------------------
# 目的:
#  いまの検索(run043 / run044)は、記事名を書く役(nav001)が書いた記事のチャンクを、元の質問でリランクして、先頭 + 順位の上位 2 件を資料に入れる。
#  nav-lab6(2026/11/24)で、群 1 の取りこぼしのうち約 25 問は「記事は合っているのに、正解の chunk が資料に入っていない」と分かった。
#  元の質問は 1 段目の内容が大半なので、2 段目に効くチャンクが記事の中で上に来ない、とみている。
#  そこで、bge-reranker-v2-m3 を「元の質問 → 次に調べる記事の中の、答えのあるチャンク」が上に来るように追加学習する(ft005)。
#  学習したリランカーは、書かれた記事の中のチャンク選びにだけ使う(1 回目の検索のリランクは、配布の bge のまま)。
#
# 作り方(すべてプログラムの規則。人は選ばない・書かない。LLM もリランカーも使わない):
#  1. src/gen_sft_data20.py が保存した問いの一覧(rows.json)から、nav001 の学習に使った問い(data_nav001/train.jsonl の id)だけを取る。
#     nav001 の確認用の問い(手元の物差しの群 1 と群 3)と、手元の物差しのほかの問い(群 2、群 4)は使わない。
#  2. 問いごとに「次に調べる記事」(src/nav_data1.py と同じ決め方)のチャンクを、配布チャンクから読む(chunk_id の小さい順に F5_ARTICLE_MAX 件まで。
#     本番の NAV_ARTICLE_MAX と同じ)。つないだ問いは題名の完全一致、JEMHopQA は末尾の括弧を除いた一致。
#  3. 正例: つないだ問い … 問い 2 の答えの文字列が、題名か本文に出てくるチャンク(手元の物差しの「正解の chunk を決められる」と同じ条件)。
#           JEMHopQA    … その記事についての根拠の値が、本文に出てくるチャンク(手元の物差しの「根拠」と同じ条件)。
#     負例: 同じ記事の、正例でないチャンク。質問文と文字の重なりが大きいものを F5_NEG_HARD 件、残りから乱数で F5_NEG_RANDOM 件。記事の先頭のチャンクは必ず入れる。
#  4. 使わない問い: 記事のチャンクがない、正例がない、負例がない、正例が F5_POS_ALLOW 件より多い(答えの文字列がどこにでも出てくる問い。正例として当てにならない)。
#     正例は、乱数で F5_POS_MAX 件まで(学習では、正例 1 件ごとに 1 例になる)。
#  5. 出どころごとに、種を固定した乱数で並べ替えて、10% を学習の確認用(valid)に分ける。
#     手元の物差しの問いを学習の確認にも使わないようにするため、確認用は学習用の問いの中から取る。
#
# 使い方(手元の物差しの notebook、たとえば nav-lab9 に使ったもののコピーから作る):
#  1. [step1.1 config] を次のように変える。
#       RUN_ID = "ft005_data"
#     WORK_DIR = DRIVE_ROOT + "/LLM講座最終コンペ_gen" はそのまま。他も変えない。
#  2. [step1.3 storage] の直後にある「セル A」の中身を、下の「ここから」〜「ここまで」に置き換える。ほかのセルは変えない(実行されない)。
#  3. [step0.1 setup-install] → セッション再起動 → [step1.1 config] を選んで「以降のセルを実行」。
#     このセルの最後でわざとエラーを出して止める(正常)。[step2.1 data] 以降は実行されない。GPU は使わない(ランタイムは T4 のままでよい)。
#  4. [ft005-data] の行(件数だけ)を Claude Code に伝える。終わったらランタイムを削除する。
#     出力ファイルにはチャンクの本文が入るので、Claude Code に見せない・リポジトリにコピーしない。
#
# 入力と出力:
#  入力  FT_DIR/data_gen020_raw_r33/rows.json、FT_DIR/data_nav001/train.jsonl(id だけ使う)、配布チャンク(読むだけ)
#  出力  FT_DIR/data_ft005(train.jsonl、valid.jsonl)。各行: id、source、query(元の質問)、pos(「題名\n本文」のリスト)、neg(同じ形のリスト)
#  学習は src/reranker_ft_train.py で行う(DATA_DIR = FT_DIR + "/data_ft005"、FT_RUN = "ft005")。
#
# 規約との関係:
#  - 使うデータは「使用可能データセット一覧」の JEMHopQA train と auto-wiki-qa(つないだ問い。作成済み)、配布チャンク。
#  - bge-reranker-v2-m3 の追加学習と差し替えは可(公開 Q&A 2026/11/21 10:10 の質問への回答。strategy.md 9.12)。学習したモデルは HF に上げる。
#  - 加工は機械的な処理だけ(文字列の一致と、種を固定した乱数)。人手も LLM も使わない。
#  - 本番の質問は使わない(このセルは質問のファイルを読まず、[step2.1 data] の前で止まる)。すべて Colab 上で行う。表示は件数だけ。
#
# 時間(見込み): 配布チャンク約 100 万件の読み通しが 1 分以内、全体で 2〜3 分(その前の [step0.1]〜[step1.3] に 10 分ほど)。
# =====================================================================

# ---- ここから([step1.3 storage] の直後。セル A の場所) ----

import json, os, random, re, time, unicodedata

assert WORK_DIR.endswith("/LLM講座最終コンペ_gen"), "WORK_DIR が想定と違う。ここで止める"
assert RUN_ID == "ft005_data", "RUN_ID を ft005_data にする"
FT_DIR = DRIVE_ROOT + "/LLM講座最終コンペ_ft"
F5_ROWS_PATH = FT_DIR + "/data_gen020_raw_r33/rows.json"
F5_NAV_DIR = FT_DIR + "/data_nav001"
F5_OUT = FT_DIR + "/data_ft005"
F5_SEED = 42
F5_VALID_FRAC = 0.10      # 学習の確認用に分ける割合(学習用の問いの中から取る)
F5_ARTICLE_MAX = 300      # 記事から読むチャンクの数の上限(chunk_id の小さい順)。本番の NAV_ARTICLE_MAX と同じ
F5_POS_ALLOW = 5          # 正例がこの数より多い問いは使わない
F5_POS_MAX = 2            # 1 問で使う正例の数の上限
F5_NEG_HARD = 20          # 負例のうち、質問文と文字の重なりが大きいものの数
F5_NEG_RANDOM = 20        # 負例のうち、残りから乱数で取る数
F5_TITLE_MIN_CHARS = 2


def f5_norm(s):
    return unicodedata.normalize("NFKC", str(s)).replace(" ", "").replace("　", "").lower()


def f5_key(title):
    # 題名の照合用。末尾の括弧(曖昧さ回避)は除く
    return re.sub(r"\([^()]*\)$", "", f5_norm(title))


def f5_anorm(s):
    # src/gen_sft_data5.py の norm と同じ(手元の物差しの l2_anorm と同じ)
    s = unicodedata.normalize("NFKC", str(s))
    s = re.sub(r"[\s「」『』()（）\[\]【】\"'、。,.]", "", s)
    return s.lower()


def f5_target(row):
    # 次に調べる記事の名前(src/nav_data1.py の n1_target と同じ)。決められなければ None
    nq = f5_norm(row["question"])
    if row["source"] == "concat":
        cands = [row["gold_titles"][1]]
    elif row["source"] == "jemhopqa":
        cands = [subject for subject, _ in row.get("evidence") or []]
    else:
        return None
    for t in cands:
        key = f5_key(t)
        if len(key) >= F5_TITLE_MIN_CHARS and key not in nq:
            return t
    return None


def f5_bigrams(s):
    s = f5_anorm(s)
    return {s[i:i + 2] for i in range(len(s) - 1)}


def f5_doc(c):
    # notebook の Reranker に渡す形(src/retrieve_nav3.py の _rerank_scores と同じ)
    return c["title"] + "\n" + c["text"]


for f5_p in (F5_ROWS_PATH, F5_NAV_DIR + "/train.jsonl"):
    assert os.path.isfile(f5_p), "%s がない。src/gen_sft_data20.py と src/nav_data1.py を先に実行する" % f5_p
assert os.path.isdir(CHUNKS_DIR), "配布チャンクのフォルダがない。[step1.3 storage] を先に実行する"
f5_t0 = time.time()
with open(F5_ROWS_PATH, encoding="utf-8") as f:
    f5_all = json.load(f)
with open(F5_NAV_DIR + "/train.jsonl", encoding="utf-8") as f:
    f5_train_ids = {json.loads(line)["id"] for line in f if line.strip()}
f5_rows = []
for r in f5_all:
    if r["id"] in f5_train_ids and r["source"] in ("concat", "jemhopqa"):
        t = f5_target(r)
        if t is not None:
            f5_rows.append(dict(r, target=t))
assert len({r["id"] for r in f5_rows}) == len(f5_rows), "id が重複している"
print("[ft005-data] nav001 の学習に使った問い %d のうち、次に調べる記事を決められた問い %d(つないだ問い %d、JEMHopQA %d)"
      % (len(f5_train_ids), len(f5_rows), sum(r["source"] == "concat" for r in f5_rows), sum(r["source"] == "jemhopqa" for r in f5_rows)))
assert len(f5_rows) >= 1000, "問いが少なすぎる(%d)。入力のファイルを確かめる。ここで止める" % len(f5_rows)

# 配布チャンクを 1 回読み通し、次に調べる記事のチャンクだけを覚える
f5_want_exact = {f5_norm(r["target"]) for r in f5_rows if r["source"] == "concat"}
f5_want_key = {f5_key(r["target"]) for r in f5_rows if r["source"] == "jemhopqa"}
f5_by_exact, f5_by_key = {}, {}
f5_chunk_files = sorted(f for f in os.listdir(CHUNKS_DIR) if f.startswith("chunks-") and f.endswith(".jsonl"))
assert f5_chunk_files, "配布チャンクのファイルがない"
f5_n_chunks = 0
for f5_name in f5_chunk_files:
    with open(os.path.join(CHUNKS_DIR, f5_name), encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            c = json.loads(line)
            f5_n_chunks += 1
            n = f5_norm(c["title"])
            k = re.sub(r"\([^()]*\)$", "", n)
            if n in f5_want_exact or k in f5_want_key:
                c = {"chunk_id": int(c["chunk_id"]), "title": c["title"], "text": c["text"]}
                if n in f5_want_exact:
                    f5_by_exact.setdefault(n, []).append(c)
                if k in f5_want_key:
                    f5_by_key.setdefault(k, []).append(c)
print("[ft005-data] 配布チャンク %d 件を読んだ(%.0f s)。チャンクが見つかった記事: つないだ問い用 %d / %d、JEMHopQA 用 %d / %d"
      % (f5_n_chunks, time.time() - f5_t0, len(f5_by_exact), len(f5_want_exact), len(f5_by_key), len(f5_want_key)))

f5_splits = {"train": [], "valid": []}
for f5_source in ("jemhopqa", "concat"):
    rows = [r for r in f5_rows if r["source"] == f5_source]
    kept = []
    n_no_pool = n_no_pos = n_many_pos = n_no_neg = 0
    pool_sizes, pos_counts, neg_counts = [], [], []
    for r in rows:
        if f5_source == "concat":
            pool = f5_by_exact.get(f5_norm(r["target"]), [])
        else:
            pool = f5_by_key.get(f5_key(r["target"]), [])
        pool = sorted(pool, key=lambda c: c["chunk_id"])[:F5_ARTICLE_MAX]
        if not pool:
            n_no_pool += 1
            continue
        if f5_source == "concat":
            gold = f5_anorm(r["answer"])
            pos = [c for c in pool if gold and gold in f5_anorm(c["title"] + c["text"])]
        else:
            vals = [f5_norm(v) for subject, vs in r["evidence"] if f5_key(subject) == f5_key(r["target"]) for v in vs]
            vals = [v for v in vals if v]
            pos = [c for c in pool if any(v in f5_norm(c["text"]) for v in vals)]
        if not pos:
            n_no_pos += 1
            continue
        if len(pos) > F5_POS_ALLOW:
            n_many_pos += 1
            continue
        pos_ids = {c["chunk_id"] for c in pos}
        negs = [c for c in pool if c["chunk_id"] not in pos_ids]
        if not negs:
            n_no_neg += 1
            continue
        rng = random.Random("%d:%s" % (F5_SEED, r["id"]))
        qb = f5_bigrams(r["question"])
        ranked = sorted(negs, key=lambda c: (-len(qb & f5_bigrams(c["text"])), c["chunk_id"]))
        hard = ranked[:F5_NEG_HARD]
        rest = ranked[F5_NEG_HARD:]
        rng.shuffle(rest)
        chosen = hard + rest[:F5_NEG_RANDOM]
        lead = pool[0]
        if lead["chunk_id"] not in pos_ids and all(c["chunk_id"] != lead["chunk_id"] for c in chosen):
            chosen.append(lead)
        pos_used = list(pos)
        rng.shuffle(pos_used)
        pos_used = pos_used[:F5_POS_MAX]
        kept.append({"id": r["id"], "source": f5_source, "query": r["question"],
                     "pos": [f5_doc(c) for c in pos_used], "neg": [f5_doc(c) for c in chosen]})
        pool_sizes.append(len(pool))
        pos_counts.append(len(pos))
        neg_counts.append(len(chosen))
    random.Random(F5_SEED).shuffle(kept)
    n_valid = max(1, int(len(kept) * F5_VALID_FRAC))
    f5_splits["valid"] += kept[:n_valid]
    f5_splits["train"] += kept[n_valid:]
    pool_sizes.sort()
    neg_counts.sort()
    print("[ft005-data] %s: 問い %d、使う %d(valid %d)。使わない: 記事のチャンクがない %d、正例がない %d、正例が %d 件より多い %d、負例がない %d"
          % (f5_source, len(rows), len(kept), n_valid, n_no_pool, n_no_pos, F5_POS_ALLOW, n_many_pos, n_no_neg))
    if kept:
        print("[ft005-data]   記事のチャンクの数: 中央値 %d / 90%% 点 %d / 最大 %d。正例が 1 件の問い %d、2 件以上 %d。負例の数: 中央値 %d / 最大 %d"
              % (pool_sizes[len(pool_sizes) // 2], pool_sizes[int(len(pool_sizes) * 0.9)], pool_sizes[-1],
                 sum(1 for n in pos_counts if n == 1), sum(1 for n in pos_counts if n >= 2), neg_counts[len(neg_counts) // 2], neg_counts[-1]))

assert len({r["id"] for r in f5_splits["train"] + f5_splits["valid"]}) == len(f5_splits["train"]) + len(f5_splits["valid"]), "id が重複している"
assert len(f5_splits["train"]) >= 500, "学習に使う問いが少なすぎる(%d)。保存せずに止める" % len(f5_splits["train"])
os.makedirs(F5_OUT, exist_ok=True)
for f5_name, f5_out_rows in f5_splits.items():
    with open(os.path.join(F5_OUT, f5_name + ".jsonl"), "w", encoding="utf-8") as f:
        for r in f5_out_rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
f5_counts = {name: {s: sum(r["source"] == s for r in out_rows) for s in ("jemhopqa", "concat")} for name, out_rows in f5_splits.items()}
print("[ft005-data] 保存した: %s(train %d 問 %s、学習の例 %d / valid %d 問 %s、例 %d)"
      % (F5_OUT, len(f5_splits["train"]), f5_counts["train"], sum(len(r["pos"]) for r in f5_splits["train"]),
         len(f5_splits["valid"]), f5_counts["valid"], sum(len(r["pos"]) for r in f5_splits["valid"])))
from google.colab import drive
drive.flush_and_unmount()
print("[ft005-data] 完了(%.0f s)。Drive への書き込みが終わった" % (time.time() - f5_t0))
raise RuntimeError("[ft005-data] 完了。以降のセルを実行しないように、ここで止めている(正常)")

# ---- ここまで ----

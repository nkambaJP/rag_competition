# =====================================================================
# gen020 の学習データの作成(Google Colab の T4 で実行すること)
# ---------------------------------------------------------------------
# 目的:
#  学習データの資料を、提出で使っている検索(run033 = src/retrieve_run033.py)で付け直す。
#  いまの学習データ(data_gen015_r25)は run025 の検索(題名が出てきた記事 3 つの先頭のチャンク)で作ってあり、
#  推論は run033 の検索(1 つ目の記事は先頭と順位の最上位、2 つ目の記事は先頭)なので、資料の形がずれている。
#  問いの集まりは gen015 と同じ(JEMHopQA train 全件 + JSQuAD train 1,000 件 + つないだ問い 894 + 816)。
#  変えるのは資料を付ける検索だけ。問いは 1 つも新しく作らない。
#  学習は src/gen_sft_train.py で行う(DATA_DIR = FT_DIR + "/data_gen020_r33"、FT_RUN = "gen020"、EPOCHS = 3)。
#
#  あわせて、検索の途中の結果(元の質問でのリランクの上位 5 件)も同じファイルに保存する。
#  「次に調べる記事名を書く役」の学習データを、あとで検索をやり直さずに作るため(別のセルで組み立てる)。
#
# 使い方(gen_data15 に使った notebook のコピーから作る。提出には使わない):
#  1. [step1.1 config] を次のように変える。
#       RUN_ID = "gen_data20"
#     WORK_DIR = DRIVE_ROOT + "/LLM講座最終コンペ_gen" と CONTEXT_TOP_K = 5 はそのまま。他も変えない。
#  2. [step1.3 storage] の直後にある「セル A」の中身を、下の「セル A」に置き換える。
#     セル A がないと、[step2.1 data] が本番の質問を gen のフォルダに取得してしまう。
#  3. [step5.1 pipeline] の retrieve() の部分を、src/retrieve_run033.py の「ここから」〜「ここまで」に置き換える
#     (gen_data15 の notebook は src/retrieve_run025.py になっている。run034 の notebook の [step5.1] と同じにする)。
#  4. [step5.1 pipeline] の直後にある「セル B」の中身を、下の「セル B」に置き換える。
#  5. [step0.1 setup-install] → セッション再起動 → [step1.1 config] を選んで「以降のセルを実行」。
#     セル B の最後でわざとエラーを出して止める(正常)。[step6.1 retrieval] 以降は実行しない。
#  6. [gen-data20] の行(件数だけ)を Claude Code に伝える。
#     出力ファイルにはチャンクの本文と正解が入るので、Claude Code に見せない・リポジトリにコピーしない。
#  7. すぐランタイムを削除する。
#  途中で切れたら同じ手順でやり直す。検索済みの質問はセル B が飛ばす(retrieved.jsonl から続ける)。
#
# 作るデータ(規則は gen015 までと同じ):
#  - 資料: run033 の retrieve() の 5 件(本番で LLM に渡すものと同じ形・同じ並び)
#  - 正解の chunk_id:
#      JEMHopQA / JSQuAD … 5 件のうち、解答の文字列を含む最初のチャンク。JEMHopQA の YES / NO の質問は、
#                           根拠の記事のタイトルを持つ最初のチャンク(src/gen_sft_data5.py の pick_chunk と同じ)
#      つないだ問い       … 記事名が問い 2 の記事で、答えの文字列を含む最初のチャンク(src/gen_sft_data15.py の c9_pick_chunk と同じ)
#  - 5 件のどれも条件を満たさない質問は使わない
#  - 出どころごとに、種を固定した乱数で並べ替えて、5% を確認用に分ける
#
# 入力と出力:
#  入力  FT_DIR/data_gen009_raw_r25/concat_rows.json(gen_data9 のつないだ問い 894 問。読むだけ)
#        FT_DIR/data_gen015_raw_r25/concat_rows.json(gen_data15 のつないだ問い。読むだけ)
#        FT_DIR/data_gen015_r25(train.jsonl、valid.jsonl。問いの集まりが同じかの確認と、件数の比較に使う。読むだけ)
#        JEMHopQA train、JSQuAD train(取得元から取得。gen_data5 と同じ URL、同じ種)
#  出力  FT_DIR/data_gen020_raw_r33/rows.json(問いの一覧、再開用)、retrieved.jsonl(検索結果、再開用)
#        FT_DIR/data_gen020_r33(train.jsonl、valid.jsonl)
#
# 規約との関係: src/gen_sft_data5.py、src/gen_sft_data9.py、src/gen_sft_data15.py と同じ。
#  - 使うデータは「使用可能データセット一覧」の JEMHopQA train、JSQuAD train、auto-wiki-qa(つないだ問いは作成済みのものを読むだけ)。
#  - 本番の質問は使わない。セル A が WORK_DIR を確認し、学習用の問いで質問ファイルを先に作る。
#  - 機械的な処理だけで、人手の選別も LLM も使わない。検索は配布のモデルと run033 のコードだけ。
#  - 配布チャンクは変えない・足さない。すべて Colab 上で行う。表示は件数だけ。
#
# 時間(見込み): 質問 約 3,770 問の検索。100 問あたり約 4.5 分で、約 170 分。
# =====================================================================

# ---- セル A ここから([step1.3 storage] の直後) ----

import json, os, random, re, time, unicodedata, urllib.request

assert WORK_DIR.endswith("/LLM講座最終コンペ_gen"), "WORK_DIR が想定と違う。ここで止める"
assert RUN_ID == "gen_data20", "RUN_ID を gen_data20 にする"
FT_DIR = DRIVE_ROOT + "/LLM講座最終コンペ_ft"
OUT_NAME = "data_gen020_r33"                               # 出力(run033 の検索で資料を付けたデータ)
RAW_DIR = FT_DIR + "/data_gen020_raw_r33"                  # 問いの一覧と検索結果(再開用)
OLD_NAME = "data_gen015_r25"                               # 比べる相手(gen015 の学習データ。読むだけ)
CONCAT_PATHS = [FT_DIR + "/data_gen009_raw_r25/concat_rows.json",    # gen_data9 のつないだ問い(894)
                FT_DIR + "/data_gen015_raw_r25/concat_rows.json"]    # gen_data15 のつないだ問い
N_JSQUAD = 1000           # src/gen_sft_data5.py と同じ
GEN_SEED = 42
JEMHOP_TRAIN_URL = "https://raw.githubusercontent.com/aiishii/JEMHopQA/main/corpus_ver1.2/train_ver1.2.json"
JSQUAD_TRAIN_URL = "https://raw.githubusercontent.com/yahoojapan/JGLUE/main/datasets/jsquad-v1.3/train-v1.3.json"

for g20_p in CONCAT_PATHS + [os.path.join(FT_DIR, OLD_NAME, "train.jsonl"), os.path.join(FT_DIR, OLD_NAME, "valid.jsonl")]:
    assert os.path.isfile(g20_p), "%s がない。ここで止める" % g20_p


def g20_fetch_json(url):
    last = None
    for attempt in range(4):          # GitHub が一時的に応答しないことがある(504)。間をおいて取り直す
        try:
            with urllib.request.urlopen(url, timeout=120) as r:
                return json.loads(r.read().decode("utf-8"))
        except Exception as e:        # noqa: BLE001
            last = e
            time.sleep(20 * (attempt + 1))
    raise RuntimeError("取得できなかった: %s(%r)。時間をおいてセル A からやり直す" % (url, last))


def g20_read_jsonl(path):
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def g20_load_rows():
    # JEMHopQA train 全件 + JSQuAD train 1,000 件(src/gen_sft_data5.py の load_rows と同じ処理・同じ種)
    rows = []
    for rec in g20_fetch_json(JEMHOP_TRAIN_URL):
        evidence = []
        for subject, _, values in rec["derivations"]:
            values = values if isinstance(values, (list, tuple)) else [values]
            evidence.append([str(subject), [str(v) for v in values]])
        rows.append({"id": "j" + str(rec["qid"]), "source": "jemhopqa", "question": rec["question"],
                     "answer": str(rec["answer"]), "answers": [str(rec["answer"])],
                     "gold_titles": sorted({subject for subject, _, _ in rec["derivations"]}),
                     "type": str(rec.get("type")), "evidence": evidence})
    jsq = g20_fetch_json(JSQUAD_TRAIN_URL)
    pool = []
    for art in (jsq["data"] if isinstance(jsq, dict) else jsq):
        for para in art["paragraphs"]:
            for qa in para["qas"]:
                answers = [a["text"] for a in qa["answers"]]
                pool.append({"id": "s" + str(qa["id"]), "source": "jsquad", "question": qa["question"],
                             "answer": answers[0], "answers": sorted(set(answers)), "gold_titles": [art["title"]]})
    rows += random.Random(GEN_SEED).sample(pool, N_JSQUAD)
    # つないだ問い(作成済みのものを読むだけ。新しくは作らない)
    for path in CONCAT_PATHS:
        with open(path, encoding="utf-8") as f:
            part = json.load(f)
        assert part and all(r["source"] == "concat" and len(r["gold_titles"]) == 2 for r in part), "つないだ問いの形が想定と違う: %s" % path
        rows += part
    return rows


os.makedirs(RAW_DIR, exist_ok=True)
G20_ROWS_PATH = os.path.join(RAW_DIR, "rows.json")
if os.path.isfile(G20_ROWS_PATH):
    with open(G20_ROWS_PATH, encoding="utf-8") as f:
        GEN_ROWS = json.load(f)
    print("[gen-data20] 問いの一覧: 保存済みの %d 問を使う" % len(GEN_ROWS))
else:
    GEN_ROWS = g20_load_rows()
g20_n = {s: sum(r["source"] == s for r in GEN_ROWS) for s in ("jemhopqa", "jsquad", "concat")}
assert len({r["id"] for r in GEN_ROWS}) == len(GEN_ROWS), "質問の id が重複している"
assert g20_n["jemhopqa"] >= 1000 and g20_n["jsquad"] == N_JSQUAD and g20_n["concat"] >= 1500, "問いの数が想定と違う: %r" % (g20_n,)
# gen015 の学習データの問いが、すべてこの一覧に入っていることを確かめる(JSQuAD の 1,000 件が同じ抜き出しであることの確認にもなる)
G20_OLD = {name: g20_read_jsonl(os.path.join(FT_DIR, OLD_NAME, name + ".jsonl")) for name in ("train", "valid")}
g20_old_ids = {r["id"] for rows_old in G20_OLD.values() for r in rows_old}
g20_missing = g20_old_ids - {r["id"] for r in GEN_ROWS}
assert not g20_missing, "gen015 の学習データの問いのうち %d 問が、今回の一覧にない。問いの集まりが違う。ここで止める" % len(g20_missing)
if not os.path.isfile(G20_ROWS_PATH):
    with open(G20_ROWS_PATH, "w", encoding="utf-8") as f:
        json.dump(GEN_ROWS, f, ensure_ascii=False)
# 質問ファイルを作る。[step4.1 dense-search] はこのファイルの質問だけを先にまとめて検索する。[step2.1 data] が本番の質問を取得するのも防ぐ
write_json(QUESTIONS_PATH, [{"q_id": r["id"], "question": r["question"]} for r in GEN_ROWS])
print("[gen-data20] 質問を保存した: %d 問(JEMHopQA %d、JSQuAD %d、つないだ問い %d)。gen015 の学習データの問い %d はすべて入っている"
      % (len(GEN_ROWS), g20_n["jemhopqa"], g20_n["jsquad"], g20_n["concat"], len(g20_old_ids)))

# ---- セル A ここまで ----


# ---- セル B ここから([step5.1 pipeline] の直後) ----

import json, os, random, re, time, unicodedata

assert "GEN_ROWS" in globals() and "OUT_NAME" in globals() and RUN_ID == "gen_data20", "セル A(src/gen_sft_data20.py)を先に実行する"
assert RERANKER_NAME == "bge" and sorted(RETRIEVERS) == ["bge", "bm25", "ruri"] and CONTEXT_TOP_K == 5, \
    "設定が想定と違う(RERANKER_NAME は bge、検索器 3 種類、CONTEXT_TOP_K は 5)。ここで止める"
# [step5.1] の retrieve() は src/retrieve_run033.py のものだけを通す。
# 変数は前に実行したセルのものが残ることがあるので、いまの _select_contexts の中身(呼んでいる関数の名前)でも確かめる
assert "_select_contexts" in globals() and "_base_rank" in globals() and "_AGENT_FINAL" not in globals(), "[step5.1] の retrieve() が想定と違う。ここで止める"
g20_cfg = {k: globals().get(k) for k in ("SELECT_PER_TITLE", "SELECT_MENTION_TITLES", "SELECT_MENTION_SKIP", "SELECT_QTITLE_MIN",
                                         "SELECT_QTITLE_TITLES", "MULTIHOP_SEEDS", "MULTIHOP_HOP_K")}
g20_cfg["SELECT_MENTION_LAYOUT"] = list(globals().get("SELECT_MENTION_LAYOUT") or [])
g20_cfg["選び方の関数"] = sorted(n for n in _select_contexts.__code__.co_names if n in ("_sel_title_chunks", "_sel_layout_chunks"))
assert g20_cfg == {"SELECT_PER_TITLE": 2, "SELECT_MENTION_TITLES": 2, "SELECT_MENTION_SKIP": 2, "SELECT_QTITLE_MIN": 2,
                   "SELECT_QTITLE_TITLES": 2, "MULTIHOP_SEEDS": 2, "MULTIHOP_HOP_K": 20,
                   "SELECT_MENTION_LAYOUT": ["LB", "L"], "選び方の関数": ["_sel_layout_chunks"]}, \
    "[step5.1] の retrieve() が src/retrieve_run033.py のものではない。src/retrieve_run033.py を貼り直して [step5.1] を実行してから、このセルを実行する。いまの設定: %r" % (g20_cfg,)
# 提出(run034)と同じ設定かを、あとで見比べられるように表示する(値が取れないものは「不明」)
try:
    g20_rr_len = RERANKER_CONFIGS[RERANKER_NAME].get("max_length")
except Exception:          # noqa: BLE001
    g20_rr_len = "不明"
print("[gen-data20] 設定: RERANK_CANDIDATES = %s、リランカーの max_length = %s(run034 は 100 と 1024)"
      % (globals().get("RERANK_CANDIDATES", "不明"), g20_rr_len))
VALID_FRAC = 0.05         # 確認用に分ける割合(出どころごと)
BASE_TOP_N = 5            # 元の質問でのリランクの上位。記事名を書く役の学習データ用に保存する数
YES_NO = {"yes", "no", "はい", "いいえ"}


def g20_norm(s):
    # src/gen_sft_data5.py の norm と同じ
    s = unicodedata.normalize("NFKC", str(s))
    s = re.sub(r"[\s「」『』()（）\[\]【】\"'、。,.]", "", s)
    return s.lower()


def g20_tnorm(s):
    # src/gen_sft_data5.py の norm_title、src/gen_sft_data9.py の c9_tnorm と同じ
    return unicodedata.normalize("NFKC", str(s)).replace(" ", "").replace("　", "").lower()


def g20_pick_chunk(row, contexts):
    # 正解の chunk_id。条件を満たすものがなければ None(その質問は使わない)
    if row["source"] == "concat":      # src/gen_sft_data15.py の c9_pick_chunk と同じ
        bridge, gold = g20_tnorm(row["gold_titles"][1]), g20_norm(row["answer"])
        return next((c["chunk_id"] for c in contexts
                     if g20_tnorm(c["title"]) == bridge and gold and gold in g20_norm(c["title"] + c["text"])), None)
    if row["source"] == "jemhopqa" and g20_norm(row["answer"]) in YES_NO:      # 以下は src/gen_sft_data5.py の pick_chunk と同じ
        titles = {g20_norm(t) for t in row["gold_titles"]}
        return next((c["chunk_id"] for c in contexts if g20_norm(c["title"]) in titles), None)
    golds = [g20_norm(a) for a in row["answers"] if g20_norm(a)]
    return next((c["chunk_id"] for c in contexts if any(g in g20_norm(c["title"] + c["text"]) for g in golds)), None)


def g20_evidence_all(row, contexts):
    # 根拠のチャンク(記事名が同じで、値を含むチャンク)が資料にすべてあるか。JSQuAD は None
    if row["source"] == "jsquad" or not row.get("evidence"):
        return None
    return all(any(g20_tnorm(c["title"]) == g20_tnorm(t) and any(g20_tnorm(v) and g20_tnorm(v) in g20_tnorm(c["text"]) for v in vals)
                   for c in contexts) for t, vals in row["evidence"])


def g20_slim(c):
    return {"chunk_id": c["chunk_id"], "title": c["title"], "text": c["text"]}


RETRIEVED_PATH = os.path.join(RAW_DIR, "retrieved.jsonl")
retrieved = {}
if os.path.isfile(RETRIEVED_PATH):
    with open(RETRIEVED_PATH, encoding="utf-8") as f:
        for line in f:
            try:
                m = json.loads(line)
            except json.JSONDecodeError:
                continue          # 切断で途中まで書かれた行は捨てて、その質問は検索し直す
            if "contexts" in m and "base_top" in m:
                retrieved[m["id"]] = m
    print("[gen-data20] 検索済み %d 問から続ける" % len(retrieved))

start = time.time()
n_new = 0
with open(RETRIEVED_PATH, "a", encoding="utf-8") as out:
    for row in GEN_ROWS:
        if row["id"] in retrieved:
            continue
        q = row["question"]
        ordered, _ = _base_rank(q)                 # 元の質問でのリランクの順位(retrieve() が中で使うものと同じ。結果は覚えてある)
        m = {"id": row["id"], "contexts": retrieve(q),
             "base_top": [g20_slim(c) for c in ordered[:BASE_TOP_N]], "n_cand": len(ordered),
             "qtitles": _sel_qtitles(q, ordered) if ordered else [],
             "mention_titles": _sel_mention_titles(q, ordered) if ordered else []}
        out.write(json.dumps(m, ensure_ascii=False) + "\n")
        out.flush()
        retrieved[row["id"]] = m
        _BASE.pop(q, None)        # 検索の途中結果はためない(メモリの節約)
        n_new += 1
        if n_new == 20 or n_new % 100 == 0:
            g20_el = time.time() - start
            print("[gen-data20] %d / %d、%.0f 分(この調子なら残り約 %.0f 分)"
                  % (len(retrieved), len(GEN_ROWS), g20_el / 60, g20_el / n_new * (len(GEN_ROWS) - len(retrieved)) / 60))

# 学習データに組み立てる
g20_old_by_id = {r["id"]: r for rows_old in G20_OLD.values() for r in rows_old}
splits = {"train": [], "valid": []}
for source in ("jemhopqa", "jsquad", "concat"):
    rows = [r for r in GEN_ROWS if r["source"] == source]
    kept = []
    for r in rows:
        contexts = retrieved[r["id"]]["contexts"]
        assert len(contexts) <= CONTEXT_TOP_K, "資料の数が CONTEXT_TOP_K を超えている"
        cid = g20_pick_chunk(r, contexts)
        if cid is not None:
            kept.append({"id": r["id"], "source": source, "question": r["question"], "answer": r["answer"],
                         "answers": r["answers"], "contexts": contexts, "chunk_id": cid,
                         "type": r.get("type"), "evidence_all": g20_evidence_all(r, contexts)})
    random.Random(GEN_SEED).shuffle(kept)
    n_valid = max(1, int(len(kept) * VALID_FRAC))
    splits["valid"] += kept[:n_valid]
    splits["train"] += kept[n_valid:]
    pos = [[c["chunk_id"] for c in k["contexts"]].index(k["chunk_id"]) for k in kept]
    n_ctx = sorted(len(k["contexts"]) for k in kept) or [0]
    old_ids = {i for i, r in g20_old_by_id.items() if r["source"] == source}
    new_ids = {k["id"] for k in kept}
    same_ctx = sum(1 for k in kept if k["id"] in g20_old_by_id
                   and [c["chunk_id"] for c in k["contexts"]] == [c["chunk_id"] for c in g20_old_by_id[k["id"]]["contexts"]])
    same_gold = sum(1 for k in kept if k["id"] in g20_old_by_id and k["chunk_id"] == g20_old_by_id[k["id"]]["chunk_id"])
    print("[gen-data20] %s: 質問 %d、使う %d(gen015 のデータでは %d。両方で使う %d / 今回だけ %d / gen015 だけ %d)、valid %d、資料の数 最小 %d / 最大 %d"
          % (source, len(rows), len(kept), len(old_ids), len(new_ids & old_ids), len(new_ids - old_ids), len(old_ids - new_ids),
             n_valid, n_ctx[0], n_ctx[-1]))
    print("[gen-data20]   正解のチャンクの位置 1〜5 番目: %s。根拠がすべてそろう %d。両方で使う問いのうち、資料 5 件が gen015 のデータと同じ %d / 正解の chunk が同じ %d"
          % (" / ".join(str(sum(p == i for p in pos)) for i in range(CONTEXT_TOP_K)),
             sum(1 for k in kept if k["evidence_all"]), same_ctx, same_gold))
    if source == "jemhopqa":
        print("[gen-data20]   YES / NO の問い %d" % sum(g20_norm(k["answer"]) in YES_NO for k in kept))
        for typ in sorted({str(k["type"]) for k in kept}):
            ks = [k for k in kept if str(k["type"]) == typ]
            print("[gen-data20]   %s: 質問 %d、使う %d、そのうち根拠のチャンクが資料にすべてある %d"
                  % (typ, sum(1 for r in rows if str(r.get("type")) == typ), len(ks), sum(1 for k in ks if k["evidence_all"])))
    if source == "concat":
        g20_titles = [{g20_tnorm(c["title"]) for c in retrieved[r["id"]]["contexts"]} for r in rows]
        print("[gen-data20]   資料に問い 1 の記事がある %d / 問い 2 の記事がある %d"
              % (sum(g20_tnorm(r["gold_titles"][0]) in t for r, t in zip(rows, g20_titles)),
                 sum(g20_tnorm(r["gold_titles"][1]) in t for r, t in zip(rows, g20_titles))))

random.Random(GEN_SEED).shuffle(splits["valid"])   # 学習の確認(先頭 100 件)に出どころが混ざるように
assert len({r["id"] for r in splits["train"] + splits["valid"]}) == len(splits["train"]) + len(splits["valid"]), "id が重複している"
out_dir = os.path.join(FT_DIR, OUT_NAME)
os.makedirs(out_dir, exist_ok=True)
for name, rows_out in splits.items():
    with open(os.path.join(out_dir, name + ".jsonl"), "w", encoding="utf-8") as f:
        for r in rows_out:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
counts = {name: {s: sum(r["source"] == s for r in rows_out) for s in ("jemhopqa", "jsquad", "concat")}
          for name, rows_out in splits.items()}
print("[gen-data20] 保存した: %s(train %d %s / valid %d %s)"
      % (out_dir, len(splits["train"]), counts["train"], len(splits["valid"]), counts["valid"]))
print("[gen-data20] gen015 のデータ: train %d / valid %d" % (len(G20_OLD["train"]), len(G20_OLD["valid"])))
print("[gen-data20] 完了(この実行での検索 %d 問、全体 %.0f 分)" % (n_new, (time.time() - start) / 60))
raise RuntimeError("[gen-data20] 完了。以降のセルを実行しないように、ここで止めている(正常)")

# ---- セル B ここまで ----

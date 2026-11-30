# =====================================================================
# gen_data21: gen021 の学習データ作り。gen015 が学習で見ていない問いを、いまの検索(run045)にかけて、学習の例にする(Google Colab で実行すること)
# ---------------------------------------------------------------------
# なぜ作るか(2026/11/26。diag001 の結果):
#  gen015 は、学習で見た問いには 0.97 で答えるが、見ていない問いでは、正解の chunk が資料に入っていても 0.70(答え 0.61、chunk 0.79)。
#  見た問いの資料だけを作り直しても、もう正しく答えている問いなので、学ぶものがほとんどない。
#  そこで、gen015 の学習データ(data_gen015_r25)に入っていない問いを、いまの検索の資料で足し、gen015 から続けて学習する(gen021)。
#  いまの検索では、書かれた記事から取った正解の chunk が資料の 2〜5 番目に来ることが多く、gen015 の学習データ(1〜2 番目に偏る)とは形が違う。
#
# 足す問い: FT_DIR/data_gen020_raw_r33/rows.json のつないだ問いと JEMHopQA train のうち、
#  (1) gen015 の学習データ(train.jsonl、valid.jsonl)に入っていない、(2) 手元の物差しの 555 問(nav-lab〜diag002)に入っていない、
#  (3) 質問文が手元の物差しの問いと重ならない、もの。手元の 555 問は足さない(gen021 の確かめに使うため)。
#  これらの問いの多くは、nav001 と ft005 の学習に使った問いなので、検索は本番より当たりやすい。学習の例には「正解の chunk が資料に入った問い」だけを使うので、
#  資料の形(書かれた記事のチャンクが入る、正解の chunk が後ろに来る)を教える目的には合う。
#
# セルは 3 つ。
#  セル A・セル B: run045 の notebook のコピーに入れて、T4 で動かす(検索だけ。生成モデルは使わない)。
#     記事名の生成は 1 回ごとに RAM が約 4 MB 減るので、問いを G21_PARTS 個に分け、1 セッションで 1 つ分だけ処理する(G21_PART を変えて、セッションを分ける。2 つ並べて動かせる)。
#     結果は FT_DIR/data_gen021_raw_r45/retrieved_part<n>of<N>.jsonl に保存する(資料 5 件、書かれた記事から点の順で取ったチャンクの chunk_id)。
#  セル M: 全部の分がそろってから、新しい notebook の 1 つのセルに貼って動かす(GPU は要らない。Drive のマウントもこのセルが行う)。
#     G21_ORDER(資料の並べ方。diag002 の結果で決める)で並べ、正解の chunk が資料にある問いだけを例にして、gen015 の学習データの一部と合わせて
#     FT_DIR/data_gen021_<G21_ORDER>(train.jsonl、valid.jsonl)に保存する。
#
# 使い方(セル A・B。**run045 の notebook のコピー**から作る。本番の notebook から作るので、1 と 2 を必ず先に行う):
#  1. [step1.1 config] を次のように変える。
#       RUN_ID = "gen_data21"
#       WORK_DIR = DRIVE_ROOT + "/LLM講座最終コンペ_gen"   (本番の LLM講座最終コンペ_work から変える)
#  2. [step1.3 storage] の直後([step2.1 data] の前)に新しいセルを作り、下の「セル A」を貼る。G21_PART を、このセッションで処理する分(1 か 2)にする。
#  3. [step5.1 pipeline] の retrieve() の部分(「ここから」〜「ここまで」)を、src/retrieve_nav5.py のものに置き換える。書き換えるところはない(NAV_ORDER = "bge" のまま)。
#  4. [step5.1 pipeline] の直後に新しいセルを作り、下の「セル B」を貼る。
#  5. GPU(T4)が付いていることを確かめてから、[step0.1 setup-install] → セッション再起動 → [step1.1 config] を選んで「以降のセルを実行」。
#     セル B の最後でわざとエラーを出して止める(正常)。[step6.1 retrieval] 以降は実行しない。
#  6. G21_PART を変えて、もう 1 つの分も同じ手順で動かす(別のセッションで同時に動かしてよい。diag001 / diag002 の notebook とは別の notebook にする)。
#  7. [nav] と [gen-data21] の行(件数、時間、メモリの数だけ)を Claude Code に伝える。
#
# 規約との関係:
#  - 使うデータは許可データ(JEMHopQA train、auto-wiki-qa のつないだ問い。作成済み)と配布チャンク。本番の質問は使わない(セル A が WORK_DIR と RUN_ID を確かめる)。
#  - 使うモデルは配布のモデルと、その派生(nav001、ft005)。データの選別は機械的な規則だけ(正解の文字列が資料にあるか)。人手も、ほかの LLM も使わない。
#  - 表示は件数だけ。すべて Colab 上で行う。
#
# 時間(見込み): 1 つの分(500〜600 問)で、[step5.1] が 45〜50 分。セル M は数分。
# =====================================================================

# ---- セル A ここから([step1.3 storage] の直後) ----

import json, os, random, re, unicodedata

assert WORK_DIR.endswith("/LLM講座最終コンペ_gen"), "WORK_DIR が想定と違う。ここで止める"
assert RUN_ID == "gen_data21", "RUN_ID を gen_data21 にする"
FT_DIR = DRIVE_ROOT + "/LLM講座最終コンペ_ft"
L2_ROWS_PATH = FT_DIR + "/data_gen020_raw_r33/rows.json"
L2_NAV_DIR = FT_DIR + "/data_nav001"
L2_SEED = 42              # nav-lab と同じ(同じ問いを選ぶため、変えない)
L2_N_HIDDEN = 150         # 群 2 の問いの数の上限(nav-lab と同じ)
L2_N_OTHER = 150          # 群 4 の問いの数の上限(nav-lab と同じ)
L2_TITLE_MIN_CHARS = 2


def l2_read_jsonl(path):
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def l2_norm(s):
    return unicodedata.normalize("NFKC", str(s)).replace(" ", "").replace("　", "").lower()


def l2_key(title):
    return re.sub(r"\([^()]*\)$", "", l2_norm(title))


def l2_target(row):
    # 次に調べる記事の名前(src/nav_data1.py の n1_target と同じ)。決められなければ None
    nq = l2_norm(row["question"])
    if row["source"] == "concat":
        cands = [row["gold_titles"][1]]
    elif row["source"] == "jemhopqa":
        cands = [subject for subject, _ in row.get("evidence") or []]
    else:
        return None
    for t in cands:
        key = l2_key(t)
        if len(key) >= L2_TITLE_MIN_CHARS and key not in nq:
            return t
    return None


for l2_p in (L2_ROWS_PATH, L2_NAV_DIR + "/train.jsonl", L2_NAV_DIR + "/valid.jsonl"):
    assert os.path.isfile(l2_p), "%s がない。src/gen_sft_data20.py と src/nav_data1.py を先に実行する" % l2_p
with open(L2_ROWS_PATH, encoding="utf-8") as f:
    l2_all = json.load(f)
l2_train_ids = {r["id"] for r in l2_read_jsonl(L2_NAV_DIR + "/train.jsonl")}
l2_valid_ids = {r["id"] for r in l2_read_jsonl(L2_NAV_DIR + "/valid.jsonl")}
assert not (l2_train_ids & l2_valid_ids), "nav001 の学習用と確認用で id が重なっている"

l2_groups = {1: [], 2: [], 3: [], 4: []}
for r in l2_all:
    if r["id"] in l2_train_ids or r["source"] not in ("concat", "jemhopqa"):
        continue
    target = l2_target(r)
    if r["source"] == "concat":
        l2_groups[1 if r["id"] in l2_valid_ids else 2].append(r)
    elif r["id"] in l2_valid_ids:
        l2_groups[3].append(r)
    elif target is None:
        l2_groups[4].append(r)
for l2_g, l2_cap in ((2, L2_N_HIDDEN), (4, L2_N_OTHER)):
    random.Random(L2_SEED + l2_g).shuffle(l2_groups[l2_g])
    l2_groups[l2_g] = l2_groups[l2_g][:l2_cap]
LAB_ROWS = []
for l2_g in (1, 2, 3, 4):
    for r in l2_groups[l2_g]:
        LAB_ROWS.append(dict(r, group=l2_g, target=l2_target(r)))
assert len(l2_groups[1]) >= 50, "群 1(nav001 の確認用のつないだ問い)が少なすぎる(%d)。ここで止める" % len(l2_groups[1])
assert len({r["id"] for r in LAB_ROWS}) == len(LAB_ROWS) and not ({r["id"] for r in LAB_ROWS} & l2_train_ids), "問いの選び方が想定と違う"
assert len({r["question"] for r in LAB_ROWS}) == len(LAB_ROWS), "同じ文の問いがある"
# gen015 の学習データ(src/gen_sft_data15.py の出力)に入っている問いかどうかの印を付ける。学習で見た問いは、答えを覚えているので分けて数える
L13_GEN_DIR = FT_DIR + "/data_gen015_r25"
for l13_p in (L13_GEN_DIR + "/train.jsonl", L13_GEN_DIR + "/valid.jsonl"):
    assert os.path.isfile(l13_p), "%s がない(gen015 の学習データ)。ここで止める" % l13_p
l13_gen_train = {r["id"] for r in l2_read_jsonl(L13_GEN_DIR + "/train.jsonl")}
l13_gen_valid = {r["id"] for r in l2_read_jsonl(L13_GEN_DIR + "/valid.jsonl")}
assert len(l13_gen_train) > 1000 and not (l13_gen_train & l13_gen_valid), "gen015 の学習データの形が想定と違う。ここで止める"
for r in LAB_ROWS:
    r["seen"] = "train" if r["id"] in l13_gen_train else ("valid" if r["id"] in l13_gen_valid else "none")
# ---- ここから下が gen_data21 の分 ----
G21_PART = 1              # このセッションで処理する分(1 から G21_PARTS まで)。セッションごとに変える
G21_PARTS = 2             # 分ける数。全部のセッションで同じ値にする
G21_MAX = 800             # 1 セッションで処理する問いの上限(記事名の生成 1 回ごとに RAM が約 4 MB 減る。555 問で動くことは確認済み)
G21_RAW_DIR = FT_DIR + "/data_gen021_raw_r45"
assert isinstance(G21_PART, int) and 1 <= G21_PART <= G21_PARTS, "G21_PART は 1 から G21_PARTS までの整数"
assert (len(l2_groups[1]), len(l2_groups[2]), len(l2_groups[3]), len(l2_groups[4])) == (237, 126, 42, 150), "手元の物差しの問いの数が想定と違う。ここで止める"
g21_lab_ids = {r["id"] for r in LAB_ROWS}
g21_lab_texts = {r["question"] for r in LAB_ROWS}
g21_gen_ids = l13_gen_train | l13_gen_valid
G21_ALL, g21_texts = [], set()
for r in l2_all:
    if r["source"] not in ("concat", "jemhopqa") or r["id"] in g21_gen_ids or r["id"] in g21_lab_ids:
        continue
    if r["question"] in g21_lab_texts or r["question"] in g21_texts:
        continue          # 手元の物差しの問いと同じ文、または同じ文がもうある
    g21_texts.add(r["question"])
    G21_ALL.append(r)
assert len(G21_ALL) >= 200, "足す問いが少なすぎる(%d)。ここで止める" % len(G21_ALL)
# 足す問いの一覧(id の並び)を保存し、どのセッションでも同じ分け方になることを確かめる
os.makedirs(G21_RAW_DIR, exist_ok=True)
G21_IDS_PATH = G21_RAW_DIR + "/new_ids_%dparts.json" % G21_PARTS
if os.path.isfile(G21_IDS_PATH):
    with open(G21_IDS_PATH, encoding="utf-8") as f:
        assert json.load(f) == [r["id"] for r in G21_ALL], "足す問いの一覧が、前に保存したものと違う。ここで止める"
else:
    with open(G21_IDS_PATH, "w", encoding="utf-8") as f:
        json.dump([r["id"] for r in G21_ALL], f)
G21_ROWS = [r for i, r in enumerate(G21_ALL) if i % G21_PARTS == G21_PART - 1]
assert len(G21_ROWS) <= G21_MAX, "1 セッションの問いが %d 問で、上限 %d を超える。G21_PARTS を増やす(全部のセッションで同じ値にする)" % (len(G21_ROWS), G21_MAX)
# 質問ファイルを作る。[step4.1 dense-search] はこのファイルの質問だけを先にまとめて検索する。[step2.1 data] が本番の質問を取得するのも防ぐ
write_json(QUESTIONS_PATH, [{"q_id": r["id"], "question": r["question"]} for r in G21_ROWS])
print("[gen-data21] 足す問いの候補 %d 問(つないだ問い %d、JEMHopQA %d。そのうち nav001 の学習に使った問い %d)。gen015 の学習データ %d 問と、手元の物差し %d 問は入れていない"
      % (len(G21_ALL), sum(r["source"] == "concat" for r in G21_ALL), sum(r["source"] == "jemhopqa" for r in G21_ALL),
         sum(r["id"] in l2_train_ids for r in G21_ALL), len(g21_gen_ids), len(g21_lab_ids)))
print("[gen-data21] このセッションの分: %d / %d、質問を保存した: %d 問(つないだ問い %d、JEMHopQA %d)"
      % (G21_PART, G21_PARTS, len(G21_ROWS), sum(r["source"] == "concat" for r in G21_ROWS), sum(r["source"] == "jemhopqa" for r in G21_ROWS)))

# ---- セル A ここまで ----


# ---- セル B ここから([step5.1 pipeline] の直後) ----

import json, os, re, time, unicodedata

assert "G21_ROWS" in globals() and RUN_ID == "gen_data21" and WORK_DIR.endswith("/LLM講座最終コンペ_gen"), "セル A(src/gen_sft_data21.py)を先に実行する"
assert RERANKER_NAME == "bge" and sorted(RETRIEVERS) == ["bge", "bm25", "ruri"] and CONTEXT_TOP_K == 5, \
    "設定が想定と違う(RERANKER_NAME は bge、検索器 3 種類、CONTEXT_TOP_K は 5)。ここで止める"
assert all(RETRIEVER_TOP_K[name] == 100 for name in RETRIEVERS) and (FUSED_TOP_K, RERANK_CANDIDATES) == (100, 100), "候補の数が run045 と違う。ここで止める"
assert all(name in globals() for name in ("_NAV_TITLE", "_NAV_FINAL", "NAV_FT", "NAV_FT_NAME", "_NAV_FT", "NAV_ALT", "NAV_ORDER", "_nav_order", "_NAV_PICKS")), \
    "[step5.1] の retrieve() が src/retrieve_nav5.py のものではない。貼り直して [step1.1 config] から実行し直す"
assert NAV_ORDER == "bge", "[step5.1] の NAV_ORDER は \"bge\" のままにする(並べ方はセル M で決める)。ここで止める"
assert (NAV_ENABLED, NAV_FT, NAV_FT_NAME, NAV_ALT, NAV_FREE_BM25) == (True, True, "bge_ft005", False, True), "[step5.1] の NAV_* の値が run045 と違う。ここで止める"
assert (NAV_LAYOUT, NAV_QTITLE, NAV_QTITLE_PER_TITLE, NAV_QTITLE_LAYOUT, NAV_READ_K) == ("LBB", True, 1, "LB", 3), "NAV_* の値が run045 と違う。ここで止める"
assert (MULTIHOP_SEEDS, MULTIHOP_HOP_K) == (2, 20), "MULTIHOP_* の値が run045 と違う。ここで止める"
assert all(r["question"] in _NAV_FINAL and r["question"] in _NAV_PICKS for r in G21_ROWS), "[step5.1] が全問を処理していない([nav] の行が出ているかを確かめる)。ここで止める"
G21_YES_NO = {"yes", "no", "はい", "いいえ"}


def g21_norm(s):
    # src/gen_sft_data5.py の norm と同じ
    s = unicodedata.normalize("NFKC", str(s))
    s = re.sub(r"[\s「」『』()（）\[\]【】\"'、。,.]", "", s)
    return s.lower()


def g21_tnorm(s):
    return unicodedata.normalize("NFKC", str(s)).replace(" ", "").replace("　", "").lower()


def g21_pick_chunk(row, contexts):
    # 正解の chunk_id(src/gen_sft_data20.py の g20_pick_chunk と同じ)。条件を満たすものがなければ None
    if row["source"] == "concat":
        bridge, gold = g21_tnorm(row["gold_titles"][1]), g21_norm(row["answer"])
        return next((c["chunk_id"] for c in contexts
                     if g21_tnorm(c["title"]) == bridge and gold and gold in g21_norm(c["title"] + c["text"])), None)
    if row["source"] == "jemhopqa" and g21_norm(row["answer"]) in G21_YES_NO:
        titles = {g21_norm(t) for t in row["gold_titles"]}
        return next((c["chunk_id"] for c in contexts if g21_norm(c["title"]) in titles), None)
    golds = [g21_norm(a) for a in row["answers"] if g21_norm(a)]
    return next((c["chunk_id"] for c in contexts if any(g in g21_norm(c["title"] + c["text"]) for g in golds)), None)


g21_out_path = G21_RAW_DIR + "/retrieved_part%dof%d.jsonl" % (G21_PART, G21_PARTS)
g21_n = {}
with open(g21_out_path + ".tmp", "w", encoding="utf-8") as g21_f:
    for r in G21_ROWS:
        q = r["question"]
        ctx, used = _NAV_FINAL[q]                 # 最終の資料(配布の bge の点の順)
        assert len(ctx) <= CONTEXT_TOP_K and len({c["chunk_id"] for c in ctx}) == len(ctx), "資料の数が想定と違う。ここで止める"
        g21_f.write(json.dumps({"id": r["id"], "contexts": [{"chunk_id": c["chunk_id"], "title": c["title"], "text": c["text"]} for c in ctx],
                                "nav_b": list(_NAV_PICKS[q]), "used": bool(used), "nav_title": _NAV_TITLE.get(q)}, ensure_ascii=False) + "\n")
        st = g21_n.setdefault(r["source"], {"n": 0, "kept": 0, "used": 0, "pos": {m: [0] * CONTEXT_TOP_K for m in ("bge", "b1", "bb")}})
        st["n"] += 1
        st["used"] += bool(used)
        if g21_pick_chunk(r, ctx) is not None:
            st["kept"] += 1
            for m in ("bge", "b1", "bb"):
                ordered_ctx = _nav_order(ctx, _NAV_PICKS[q], m)
                st["pos"][m][[c["chunk_id"] for c in ordered_ctx].index(g21_pick_chunk(r, ordered_ctx))] += 1
os.replace(g21_out_path + ".tmp", g21_out_path)
for g21_s in sorted(g21_n):
    st = g21_n[g21_s]
    print("[gen-data21] %s: 質問 %d、書かれた記事を使った %d、正解の chunk が資料にある(学習の例にできる)%d。正解の chunk の位置 1〜%d 番目: %s"
          % (g21_s, st["n"], st["used"], st["kept"], CONTEXT_TOP_K,
             "、".join("%s %s" % (m, " / ".join(str(x) for x in st["pos"][m])) for m in ("bge", "b1", "bb"))))
print("[gen-data21] 保存した: %s(%d 問。分 %d / %d)" % (g21_out_path, len(G21_ROWS), G21_PART, G21_PARTS))
raise RuntimeError("[gen-data21] 完了。以降のセルを実行しないように、ここで止めている(正常)")

# ---- セル B ここまで ----


# ---- セル M ここから(全部の分がそろってから、新しい notebook の 1 つのセルで実行する。GPU は要らない) ----

import json, os, random, re, unicodedata

from google.colab import drive

drive.mount("/content/drive")

G21_ORDER = "bge"         # 資料の並べ方。diag002 の結果で決める("bge" / "b1" / "bb"。本番の NAV_ORDER と同じ値にする)
G21_PARTS = 2             # セル A と同じ値
G21_OLD_N = 700           # gen015 の学習データ(train)から混ぜる例の数(忘れないため。乱数の種は固定)
G21_VALID_FRAC = 0.05     # 新しい例のうち、確認用に分ける割合(出どころごと)
G21_SEED = 42
CONTEXT_TOP_K = 5
DRIVE_ROOT = "/content/drive/MyDrive"
FT_DIR = DRIVE_ROOT + "/LLM講座最終コンペ_ft"
G21_RAW_DIR = FT_DIR + "/data_gen021_raw_r45"
G21_ROWS_PATH = FT_DIR + "/data_gen020_raw_r33/rows.json"
G21_OLD_DIR = FT_DIR + "/data_gen015_r25"
G21_OUT_DIR = FT_DIR + "/data_gen021_" + G21_ORDER
G21_YES_NO = {"yes", "no", "はい", "いいえ"}
assert G21_ORDER in ("bge", "b1", "bb"), "G21_ORDER は bge / b1 / bb のどれか"


def g21_read_jsonl(path):
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def g21_norm(s):
    s = unicodedata.normalize("NFKC", str(s))
    s = re.sub(r"[\s「」『』()（）\[\]【】\"'、。,.]", "", s)
    return s.lower()


def g21_tnorm(s):
    return unicodedata.normalize("NFKC", str(s)).replace(" ", "").replace("　", "").lower()


def g21_pick_chunk(row, contexts):
    # セル B と同じ(src/gen_sft_data20.py の g20_pick_chunk と同じ)
    if row["source"] == "concat":
        bridge, gold = g21_tnorm(row["gold_titles"][1]), g21_norm(row["answer"])
        return next((c["chunk_id"] for c in contexts
                     if g21_tnorm(c["title"]) == bridge and gold and gold in g21_norm(c["title"] + c["text"])), None)
    if row["source"] == "jemhopqa" and g21_norm(row["answer"]) in G21_YES_NO:
        titles = {g21_norm(t) for t in row["gold_titles"]}
        return next((c["chunk_id"] for c in contexts if g21_norm(c["title"]) in titles), None)
    golds = [g21_norm(a) for a in row["answers"] if g21_norm(a)]
    return next((c["chunk_id"] for c in contexts if any(g in g21_norm(c["title"] + c["text"]) for g in golds)), None)


def g21_evidence_all(row, contexts):
    if not row.get("evidence"):
        return None
    return all(any(g21_tnorm(c["title"]) == g21_tnorm(t) and any(g21_tnorm(v) and g21_tnorm(v) in g21_tnorm(c["text"]) for v in vals)
                   for c in contexts) for t, vals in row["evidence"])


def g21_order(contexts, nav_b, mode):
    # src/retrieve_nav5.py の _nav_order と同じ式(変えるときは両方を変える)
    if mode == "bge" or not nav_b:
        return list(contexts)
    front_ids = list(nav_b[:1]) if mode == "b1" else list(nav_b)
    by_id = {c["chunk_id"]: c for c in contexts}
    front = [by_id[i] for i in front_ids if i in by_id]
    moved = {c["chunk_id"] for c in front}
    return front + [c for c in contexts if c["chunk_id"] not in moved]


g21_ids_path = G21_RAW_DIR + "/new_ids_%dparts.json" % G21_PARTS
assert os.path.isfile(g21_ids_path), "%s がない(セル A をまだ実行していないか、G21_PARTS が違う)。ここで止める" % g21_ids_path
with open(g21_ids_path, encoding="utf-8") as f:
    g21_ids = json.load(f)
g21_retrieved = {}
for g21_p in range(1, G21_PARTS + 1):
    g21_path = G21_RAW_DIR + "/retrieved_part%dof%d.jsonl" % (g21_p, G21_PARTS)
    assert os.path.isfile(g21_path), "%s がない(分 %d の検索がまだ済んでいない)。ここで止める" % (g21_path, g21_p)
    for m in g21_read_jsonl(g21_path):
        g21_retrieved[m["id"]] = m
assert set(g21_retrieved) == set(g21_ids), "検索の結果がそろっていない(一覧 %d 問、結果 %d 問)。ここで止める" % (len(g21_ids), len(g21_retrieved))
with open(G21_ROWS_PATH, encoding="utf-8") as f:
    g21_rows = {r["id"]: r for r in json.load(f)}
g21_old = {name: g21_read_jsonl(os.path.join(G21_OLD_DIR, name + ".jsonl")) for name in ("train", "valid")}
g21_old_ids = {r["id"] for rows_old in g21_old.values() for r in rows_old}
assert not (g21_old_ids & set(g21_ids)), "新しい問いが gen015 の学習データと重なっている。ここで止める"

g21_splits = {"train": [], "valid": []}
for g21_s in ("concat", "jemhopqa"):
    g21_kept = []
    g21_n_src = 0
    for g21_id in g21_ids:
        r = g21_rows[g21_id]
        if r["source"] != g21_s:
            continue
        g21_n_src += 1
        m = g21_retrieved[g21_id]
        contexts = g21_order(m["contexts"], m["nav_b"], G21_ORDER)
        assert len(contexts) <= CONTEXT_TOP_K and sorted(c["chunk_id"] for c in contexts) == sorted(c["chunk_id"] for c in m["contexts"])
        cid = g21_pick_chunk(r, contexts)
        if cid is not None:
            g21_kept.append({"id": r["id"], "source": g21_s, "question": r["question"], "answer": r["answer"], "answers": r["answers"],
                             "contexts": contexts, "chunk_id": cid, "type": r.get("type"), "evidence_all": g21_evidence_all(r, contexts)})
    random.Random(G21_SEED).shuffle(g21_kept)
    g21_n_valid = max(1, int(len(g21_kept) * G21_VALID_FRAC)) if g21_kept else 0
    g21_splits["valid"] += g21_kept[:g21_n_valid]
    g21_splits["train"] += g21_kept[g21_n_valid:]
    g21_pos = [[c["chunk_id"] for c in k["contexts"]].index(k["chunk_id"]) for k in g21_kept]
    print("[gen-data21] %s: 新しい問い %d、使う %d(確認用 %d)。正解の chunk の位置 1〜%d 番目: %s。根拠がすべてそろう %d"
          % (g21_s, g21_n_src, len(g21_kept), g21_n_valid, CONTEXT_TOP_K, " / ".join(str(sum(p == i for p in g21_pos)) for i in range(CONTEXT_TOP_K)),
             sum(1 for k in g21_kept if k["evidence_all"])))
g21_n_new = {name: len(rows_new) for name, rows_new in g21_splits.items()}
assert g21_n_new["train"] >= 100, "新しい学習の例が少なすぎる(%d)。ここで止める" % g21_n_new["train"]
# gen015 の学習データから混ぜる(資料は gen015 のときのまま。確認用は全部入れる)
g21_old_train = list(g21_old["train"])
random.Random(G21_SEED).shuffle(g21_old_train)
g21_splits["train"] += g21_old_train[:G21_OLD_N]
g21_splits["valid"] += g21_old["valid"]
random.Random(G21_SEED).shuffle(g21_splits["train"])
random.Random(G21_SEED).shuffle(g21_splits["valid"])
assert len({r["id"] for r in g21_splits["train"] + g21_splits["valid"]}) == len(g21_splits["train"]) + len(g21_splits["valid"]), "id が重複している"
os.makedirs(G21_OUT_DIR, exist_ok=True)
for name, rows_out in g21_splits.items():
    with open(os.path.join(G21_OUT_DIR, name + ".jsonl"), "w", encoding="utf-8") as f:
        for r in rows_out:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
g21_counts = {name: {s: sum(r["source"] == s for r in rows_out) for s in ("jemhopqa", "jsquad", "concat")} for name, rows_out in g21_splits.items()}
print("[gen-data21] 保存した: %s(並べ方 %s。train %d = 新しい例 %d + gen015 の例 %d %s / valid %d = 新しい例 %d + gen015 の確認用 %d %s)"
      % (G21_OUT_DIR, G21_ORDER, len(g21_splits["train"]), g21_n_new["train"], min(G21_OLD_N, len(g21_old_train)), g21_counts["train"],
         len(g21_splits["valid"]), g21_n_new["valid"], len(g21_old["valid"]), g21_counts["valid"]))
drive.flush_and_unmount()
print("[gen-data21] Drive への書き込みが終わった")

# ---- セル M ここまで ----

# =====================================================================
# gen_data22: gen022 の学習データ作り。gen015 が学習で見ていない問いを、いまの検索(run050。資料 7 件)にかけて、学習の例にする(Google Colab で実行すること)
# ---------------------------------------------------------------------
# なぜ作るか(2026/11/28。本人の決定「run052 を出さずに、生成モデルの学習し直しをする」):
#  gen015 は run025 の検索の資料 5 件で学習した。本番(run050)は、資料 7 件(書かれた記事から 4 件 + 2 つ目の候補の記事から 1 件 + 順位から)で、
#  gen015 はこの形を学習で見ていない。資料 9 件(run051)では −8.5 点だった。
#  gen021(2026/11/27)は、同じ問いを run045 の検索(資料 5 件)にかけて足したが、−1.0 点で不採用だった。
#  gen022 は、gen021 と同じ問いを、run050 の検索(資料 7 件)にかけて作り直す。違いは「学習の例の資料が、本番と同じ 7 件の形になる」こと 1 つ。
#
# 足す問い: src/gen_sft_data21.py と同じ(FT_DIR/data_gen020_raw_r33/rows.json のつないだ問いと JEMHopQA train のうち、
#  gen015 の学習データにも、手元の物差しの 555 問にも入っていない問い)。セル A が、gen021 のときの一覧(data_gen021_raw_r45/new_ids_2parts.json)と同じことを確かめる。
#
# セルは 3 つ。
#  セル A・セル B: run050 の notebook のコピーに入れて、T4 で動かす(検索だけ。生成モデルは使わない)。[step5.1 pipeline] は run050 のまま(書き換えない)。
#     記事名の生成とビーム探索は 1 回ごとに RAM が減るので、問いを G22_PARTS 個に分け、1 セッションで 1 つ分だけ処理する(G22_PART を変えて、セッションを分ける)。
#     結果は FT_DIR/data_gen022_raw_r50/retrieved_part<n>of<N>.jsonl に保存する(資料 7 件まで)。
#  セル M: 全部の分がそろってから、新しい notebook の 1 つのセルに貼って動かす(GPU は要らない。Drive のマウントもこのセルが行う)。
#     正解の chunk が資料にある問いだけを例にして、gen015 の学習データの一部(資料 5 件のまま)と合わせて
#     FT_DIR/data_gen022_k7(train.jsonl、valid.jsonl)に保存する。資料の並びは本番と同じ(配布の bge の点の順)。
#
# 使い方(セル A・B。**run050 の notebook のコピー**から作る。本番の notebook から作るので、1 と 2 を必ず先に行う):
#  1. [step1.1 config] を次のように変える。
#       RUN_ID = "gen_data22"
#       WORK_DIR = DRIVE_ROOT + "/LLM講座最終コンペ_gen"   (本番の LLM講座最終コンペ_work から変える)
#  2. [step1.3 storage] の直後([step2.1 data] の前)に新しいセルを作り、下の「セル A」を貼る。G22_PART を、このセッションで処理する分(1〜3)にする。
#  3. [step5.1 pipeline] は run050 のまま(src/retrieve_nav4.py、NAV_ALT = True、NAV_LAYOUT = "LBBB"、NAV_QTITLE_LAYOUT = "LBB")。書き換えない。
#  4. [step5.1 pipeline] の直後に新しいセルを作り、下の「セル B」を貼る。
#  5. GPU(T4)が付いていることを確かめてから、[step0.1 setup-install] → セッション再起動 → [step1.1 config] を選んで「以降のセルを実行」。
#     セル B の最後でわざとエラーを出して止める(正常)。[step6.1 retrieval] 以降は実行しない。
#  6. G22_PART を変えて、残りの分も同じ手順で動かす(2 つのセッションを同じ時刻に始めない。片方の [step2.1 data] が終わってから、もう片方を始める)。
#  7. [nav] と [gen-data22] の行(件数、時間、メモリの数だけ)を Claude Code に伝える。
#
# 規約との関係:
#  - 使うデータは許可データ(JEMHopQA train、auto-wiki-qa のつないだ問い。作成済み)と配布チャンク。本番の質問は使わない(セル A が WORK_DIR と RUN_ID を確かめる)。
#  - 使うモデルは配布のモデルと、その派生(nav001、ft005)。データの選別は機械的な規則だけ(正解の文字列が資料にあるか)。人手も、ほかの LLM も使わない。
#  - 表示は件数だけ。すべて Colab 上で行う。
#
# 時間(見込み): 1 つの分(約 366 問)で、[step5.1] が 40〜45 分。セル M は数分。
# =====================================================================

# ---- セル A ここから([step1.3 storage] の直後) ----

import json, os, random, re, unicodedata

assert WORK_DIR.endswith("/LLM講座最終コンペ_gen"), "WORK_DIR が想定と違う。ここで止める"
assert RUN_ID == "gen_data22", "RUN_ID を gen_data22 にする"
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
# ---- ここから下が gen_data22 の分 ----
G22_PART = 1              # このセッションで処理する分(1 から G22_PARTS まで)。セッションごとに変える
G22_PARTS = 3             # 分ける数。全部のセッションで同じ値にする
G22_MAX = 400             # 1 セッションで処理する問いの上限(記事名の生成とビーム探索で、1 問あたり RAM が最大 8 MB ほど減る見込み。本番は 301 問で動いている)
G22_RAW_DIR = FT_DIR + "/data_gen022_raw_r50"
G22_PREV_IDS_PATH = FT_DIR + "/data_gen021_raw_r45/new_ids_2parts.json"   # gen021 のときの「足す問い」の一覧
assert isinstance(G22_PART, int) and 1 <= G22_PART <= G22_PARTS, "G22_PART は 1 から G22_PARTS までの整数"
assert (len(l2_groups[1]), len(l2_groups[2]), len(l2_groups[3]), len(l2_groups[4])) == (237, 126, 42, 150), "手元の物差しの問いの数が想定と違う。ここで止める"
g22_lab_ids = {r["id"] for r in LAB_ROWS}
g22_lab_texts = {r["question"] for r in LAB_ROWS}
g22_gen_ids = l13_gen_train | l13_gen_valid
G22_ALL, g22_texts = [], set()
for r in l2_all:
    if r["source"] not in ("concat", "jemhopqa") or r["id"] in g22_gen_ids or r["id"] in g22_lab_ids:
        continue
    if r["question"] in g22_lab_texts or r["question"] in g22_texts:
        continue          # 手元の物差しの問いと同じ文、または同じ文がもうある
    g22_texts.add(r["question"])
    G22_ALL.append(r)
assert len(G22_ALL) >= 200, "足す問いが少なすぎる(%d)。ここで止める" % len(G22_ALL)
# gen021 のときと同じ問いであることを確かめる(違いを「資料の形」だけにするため)
assert os.path.isfile(G22_PREV_IDS_PATH), "%s がない(gen021 のときの一覧)。ここで止める" % G22_PREV_IDS_PATH
with open(G22_PREV_IDS_PATH, encoding="utf-8") as f:
    assert json.load(f) == [r["id"] for r in G22_ALL], "足す問いの一覧が、gen021 のときと違う。ここで止める"
# 足す問いの一覧(id の並び)を保存し、どのセッションでも同じ分け方になることを確かめる
os.makedirs(G22_RAW_DIR, exist_ok=True)
G22_IDS_PATH = G22_RAW_DIR + "/new_ids_%dparts.json" % G22_PARTS
if os.path.isfile(G22_IDS_PATH):
    with open(G22_IDS_PATH, encoding="utf-8") as f:
        assert json.load(f) == [r["id"] for r in G22_ALL], "足す問いの一覧が、前に保存したものと違う。ここで止める"
else:
    with open(G22_IDS_PATH, "w", encoding="utf-8") as f:
        json.dump([r["id"] for r in G22_ALL], f)
G22_ROWS = [r for i, r in enumerate(G22_ALL) if i % G22_PARTS == G22_PART - 1]
assert len(G22_ROWS) <= G22_MAX, "1 セッションの問いが %d 問で、上限 %d を超える。G22_PARTS を増やす(全部のセッションで同じ値にする)" % (len(G22_ROWS), G22_MAX)
# 質問ファイルを作る。[step4.1 dense-search] はこのファイルの質問だけを先にまとめて検索する。[step2.1 data] が本番の質問を取得するのも防ぐ
write_json(QUESTIONS_PATH, [{"q_id": r["id"], "question": r["question"]} for r in G22_ROWS])
print("[gen-data22] 足す問いの候補 %d 問(つないだ問い %d、JEMHopQA %d。そのうち nav001 の学習に使った問い %d)。gen015 の学習データ %d 問と、手元の物差し %d 問は入れていない。gen021 のときの一覧と同じ"
      % (len(G22_ALL), sum(r["source"] == "concat" for r in G22_ALL), sum(r["source"] == "jemhopqa" for r in G22_ALL),
         sum(r["id"] in l2_train_ids for r in G22_ALL), len(g22_gen_ids), len(g22_lab_ids)))
print("[gen-data22] このセッションの分: %d / %d、質問を保存した: %d 問(つないだ問い %d、JEMHopQA %d)"
      % (G22_PART, G22_PARTS, len(G22_ROWS), sum(r["source"] == "concat" for r in G22_ROWS), sum(r["source"] == "jemhopqa" for r in G22_ROWS)))

# ---- セル A ここまで ----


# ---- セル B ここから([step5.1 pipeline] の直後) ----

import json, os, re, time, unicodedata

assert "G22_ROWS" in globals() and RUN_ID == "gen_data22" and WORK_DIR.endswith("/LLM講座最終コンペ_gen"), "セル A(src/gen_sft_data22.py)を先に実行する"
assert RERANKER_NAME == "bge" and sorted(RETRIEVERS) == ["bge", "bm25", "ruri"] and CONTEXT_TOP_K == 7, \
    "設定が想定と違う(RERANKER_NAME は bge、検索器 3 種類、CONTEXT_TOP_K は 7)。run050 の notebook のコピーから作る。ここで止める"
assert all(RETRIEVER_TOP_K[name] == 100 for name in RETRIEVERS) and (FUSED_TOP_K, RERANK_CANDIDATES) == (100, 100), "候補の数が run050 と違う。ここで止める"
assert all(name in globals() for name in ("_NAV_TITLE", "_NAV_FINAL", "_NAV_ALT", "NAV_FT", "NAV_FT_NAME", "_NAV_FT", "NAV_ALT", "NAV_ALT_FALLBACK")), \
    "[step5.1] の retrieve() が src/retrieve_nav4.py のものではない。run050 の notebook のコピーから作り直す"
assert "NAV_ALT_MAX" not in globals() and "NAV_ORDER" not in globals(), "[step5.1] が run050 のもの(src/retrieve_nav4.py)ではない。ここで止める"
assert (NAV_ENABLED, NAV_FT, NAV_FT_NAME, NAV_ALT, NAV_FREE_BM25) == (True, True, "bge_ft005", True, True), "[step5.1] の NAV_* の値が run050 と違う。ここで止める"
assert (NAV_LAYOUT, NAV_QTITLE, NAV_QTITLE_PER_TITLE, NAV_QTITLE_LAYOUT, NAV_READ_K) == ("LBBB", True, 1, "LBB", 3), "NAV_* の値が run050 と違う。ここで止める"
assert (NAV_ALT_BEAMS, NAV_ALT_LAYOUT, NAV_ALT_FALLBACK) == (4, "B", True), "NAV_ALT_* の値が run050 と違う。ここで止める"
assert (MULTIHOP_SEEDS, MULTIHOP_HOP_K) == (2, 20), "MULTIHOP_* の値が run050 と違う。ここで止める"
assert all(r["question"] in _NAV_FINAL and r["question"] in _NAV_ALT for r in G22_ROWS), "[step5.1] が全問を処理していない([nav] の行が出ているかを確かめる)。ここで止める"
G22_YES_NO = {"yes", "no", "はい", "いいえ"}


def g22_norm(s):
    # src/gen_sft_data5.py の norm と同じ
    s = unicodedata.normalize("NFKC", str(s))
    s = re.sub(r"[\s「」『』()（）\[\]【】\"'、。,.]", "", s)
    return s.lower()


def g22_tnorm(s):
    return unicodedata.normalize("NFKC", str(s)).replace(" ", "").replace("　", "").lower()


def g22_pick_chunk(row, contexts):
    # 正解の chunk_id(src/gen_sft_data20.py の g20_pick_chunk と同じ)。条件を満たすものがなければ None
    if row["source"] == "concat":
        bridge, gold = g22_tnorm(row["gold_titles"][1]), g22_norm(row["answer"])
        return next((c["chunk_id"] for c in contexts
                     if g22_tnorm(c["title"]) == bridge and gold and gold in g22_norm(c["title"] + c["text"])), None)
    if row["source"] == "jemhopqa" and g22_norm(row["answer"]) in G22_YES_NO:
        titles = {g22_norm(t) for t in row["gold_titles"]}
        return next((c["chunk_id"] for c in contexts if g22_norm(c["title"]) in titles), None)
    golds = [g22_norm(a) for a in row["answers"] if g22_norm(a)]
    return next((c["chunk_id"] for c in contexts if any(g in g22_norm(c["title"] + c["text"]) for g in golds)), None)


g22_out_path = G22_RAW_DIR + "/retrieved_part%dof%d.jsonl" % (G22_PART, G22_PARTS)
g22_n = {}
with open(g22_out_path + ".tmp", "w", encoding="utf-8") as g22_f:
    for r in G22_ROWS:
        q = r["question"]
        ctx, used = _NAV_FINAL[q]                 # 最終の資料(本番と同じ並び。配布の bge の点の順)
        assert len(ctx) <= CONTEXT_TOP_K and len({c["chunk_id"] for c in ctx}) == len(ctx), "資料の数が想定と違う。ここで止める"
        g22_f.write(json.dumps({"id": r["id"], "contexts": [{"chunk_id": c["chunk_id"], "title": c["title"], "text": c["text"]} for c in ctx],
                                "used": bool(used), "nav_title": _NAV_TITLE.get(q), "alt_title": _NAV_ALT.get(q)}, ensure_ascii=False) + "\n")
        st = g22_n.setdefault(r["source"], {"n": 0, "kept": 0, "used": 0, "alt": 0, "full": 0, "pos": [0] * CONTEXT_TOP_K})
        st["n"] += 1
        st["used"] += bool(used)
        st["alt"] += _NAV_ALT.get(q) is not None
        st["full"] += len(ctx) == CONTEXT_TOP_K
        g22_cid = g22_pick_chunk(r, ctx)
        if g22_cid is not None:
            st["kept"] += 1
            st["pos"][[c["chunk_id"] for c in ctx].index(g22_cid)] += 1
os.replace(g22_out_path + ".tmp", g22_out_path)
for g22_s in sorted(g22_n):
    st = g22_n[g22_s]
    print("[gen-data22] %s: 質問 %d、書かれた記事を使った %d、2 つ目の候補がある %d、資料が %d 件そろった %d、正解の chunk が資料にある(学習の例にできる)%d。正解の chunk の位置 1〜%d 番目: %s"
          % (g22_s, st["n"], st["used"], st["alt"], CONTEXT_TOP_K, st["full"], st["kept"], CONTEXT_TOP_K, " / ".join(str(x) for x in st["pos"])))
print("[gen-data22] 保存した: %s(%d 問。分 %d / %d)" % (g22_out_path, len(G22_ROWS), G22_PART, G22_PARTS))
raise RuntimeError("[gen-data22] 完了。以降のセルを実行しないように、ここで止めている(正常)")

# ---- セル B ここまで ----


# ---- セル M ここから(全部の分がそろってから、新しい notebook の 1 つのセルで実行する。GPU は要らない) ----

import json, os, random, re, unicodedata

from google.colab import drive

drive.mount("/content/drive")

G22_PARTS = 3             # セル A と同じ値
G22_OLD_N = 700           # gen015 の学習データ(train)から混ぜる例の数(忘れないため。乱数の種は固定。gen021 と同じ 700 例。資料は 5 件のまま)
G22_VALID_FRAC = 0.05     # 新しい例のうち、確認用に分ける割合(出どころごと)
G22_SEED = 42
CONTEXT_TOP_K = 7
DRIVE_ROOT = "/content/drive/MyDrive"
FT_DIR = DRIVE_ROOT + "/LLM講座最終コンペ_ft"
G22_RAW_DIR = FT_DIR + "/data_gen022_raw_r50"
G22_ROWS_PATH = FT_DIR + "/data_gen020_raw_r33/rows.json"
G22_OLD_DIR = FT_DIR + "/data_gen015_r25"
G22_OUT_DIR = FT_DIR + "/data_gen022_k7"
G22_YES_NO = {"yes", "no", "はい", "いいえ"}


def g22_read_jsonl(path):
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def g22_norm(s):
    s = unicodedata.normalize("NFKC", str(s))
    s = re.sub(r"[\s「」『』()（）\[\]【】\"'、。,.]", "", s)
    return s.lower()


def g22_tnorm(s):
    return unicodedata.normalize("NFKC", str(s)).replace(" ", "").replace("　", "").lower()


def g22_pick_chunk(row, contexts):
    # セル B と同じ(src/gen_sft_data20.py の g20_pick_chunk と同じ)
    if row["source"] == "concat":
        bridge, gold = g22_tnorm(row["gold_titles"][1]), g22_norm(row["answer"])
        return next((c["chunk_id"] for c in contexts
                     if g22_tnorm(c["title"]) == bridge and gold and gold in g22_norm(c["title"] + c["text"])), None)
    if row["source"] == "jemhopqa" and g22_norm(row["answer"]) in G22_YES_NO:
        titles = {g22_norm(t) for t in row["gold_titles"]}
        return next((c["chunk_id"] for c in contexts if g22_norm(c["title"]) in titles), None)
    golds = [g22_norm(a) for a in row["answers"] if g22_norm(a)]
    return next((c["chunk_id"] for c in contexts if any(g in g22_norm(c["title"] + c["text"]) for g in golds)), None)


def g22_evidence_all(row, contexts):
    if not row.get("evidence"):
        return None
    return all(any(g22_tnorm(c["title"]) == g22_tnorm(t) and any(g22_tnorm(v) and g22_tnorm(v) in g22_tnorm(c["text"]) for v in vals)
                   for c in contexts) for t, vals in row["evidence"])


g22_ids_path = G22_RAW_DIR + "/new_ids_%dparts.json" % G22_PARTS
assert os.path.isfile(g22_ids_path), "%s がない(セル A をまだ実行していないか、G22_PARTS が違う)。ここで止める" % g22_ids_path
with open(g22_ids_path, encoding="utf-8") as f:
    g22_ids = json.load(f)
g22_retrieved = {}
for g22_p in range(1, G22_PARTS + 1):
    g22_path = G22_RAW_DIR + "/retrieved_part%dof%d.jsonl" % (g22_p, G22_PARTS)
    assert os.path.isfile(g22_path), "%s がない(分 %d の検索がまだ済んでいない)。ここで止める" % (g22_path, g22_p)
    for m in g22_read_jsonl(g22_path):
        g22_retrieved[m["id"]] = m
assert set(g22_retrieved) == set(g22_ids), "検索の結果がそろっていない(一覧 %d 問、結果 %d 問)。ここで止める" % (len(g22_ids), len(g22_retrieved))
with open(G22_ROWS_PATH, encoding="utf-8") as f:
    g22_rows = {r["id"]: r for r in json.load(f)}
g22_old = {name: g22_read_jsonl(os.path.join(G22_OLD_DIR, name + ".jsonl")) for name in ("train", "valid")}
g22_old_ids = {r["id"] for rows_old in g22_old.values() for r in rows_old}
assert not (g22_old_ids & set(g22_ids)), "新しい問いが gen015 の学習データと重なっている。ここで止める"

g22_splits = {"train": [], "valid": []}
for g22_s in ("concat", "jemhopqa"):
    g22_kept = []
    g22_n_src = 0
    for g22_id in g22_ids:
        r = g22_rows[g22_id]
        if r["source"] != g22_s:
            continue
        g22_n_src += 1
        m = g22_retrieved[g22_id]
        contexts = list(m["contexts"])           # 本番と同じ並び(配布の bge の点の順)
        assert 1 <= len(contexts) <= CONTEXT_TOP_K and len({c["chunk_id"] for c in contexts}) == len(contexts)
        cid = g22_pick_chunk(r, contexts)
        if cid is not None:
            g22_kept.append({"id": r["id"], "source": g22_s, "question": r["question"], "answer": r["answer"], "answers": r["answers"],
                             "contexts": contexts, "chunk_id": cid, "type": r.get("type"), "evidence_all": g22_evidence_all(r, contexts)})
    random.Random(G22_SEED).shuffle(g22_kept)
    g22_n_valid = max(1, int(len(g22_kept) * G22_VALID_FRAC)) if g22_kept else 0
    g22_splits["valid"] += g22_kept[:g22_n_valid]
    g22_splits["train"] += g22_kept[g22_n_valid:]
    g22_pos = [[c["chunk_id"] for c in k["contexts"]].index(k["chunk_id"]) for k in g22_kept]
    print("[gen-data22] %s: 新しい問い %d、使う %d(確認用 %d。資料が %d 件そろった例 %d)。正解の chunk の位置 1〜%d 番目: %s。根拠がすべてそろう %d"
          % (g22_s, g22_n_src, len(g22_kept), g22_n_valid, CONTEXT_TOP_K, sum(len(k["contexts"]) == CONTEXT_TOP_K for k in g22_kept),
             CONTEXT_TOP_K, " / ".join(str(sum(p == i for p in g22_pos)) for i in range(CONTEXT_TOP_K)),
             sum(1 for k in g22_kept if k["evidence_all"])))
g22_n_new = {name: len(rows_new) for name, rows_new in g22_splits.items()}
assert g22_n_new["train"] >= 100, "新しい学習の例が少なすぎる(%d)。ここで止める" % g22_n_new["train"]
# gen015 の学習データから混ぜる(資料は gen015 のときのまま = 5 件。確認用は全部入れる)
g22_old_train = list(g22_old["train"])
random.Random(G22_SEED).shuffle(g22_old_train)
g22_splits["train"] += g22_old_train[:G22_OLD_N]
g22_splits["valid"] += g22_old["valid"]
random.Random(G22_SEED).shuffle(g22_splits["train"])
random.Random(G22_SEED).shuffle(g22_splits["valid"])
assert len({r["id"] for r in g22_splits["train"] + g22_splits["valid"]}) == len(g22_splits["train"]) + len(g22_splits["valid"]), "id が重複している"
os.makedirs(G22_OUT_DIR, exist_ok=True)
for name, rows_out in g22_splits.items():
    with open(os.path.join(G22_OUT_DIR, name + ".jsonl"), "w", encoding="utf-8") as f:
        for r in rows_out:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
g22_counts = {name: {s: sum(r["source"] == s for r in rows_out) for s in ("jemhopqa", "jsquad", "concat")} for name, rows_out in g22_splits.items()}
print("[gen-data22] 保存した: %s(新しい例は資料 %d 件まで。train %d = 新しい例 %d + gen015 の例 %d %s / valid %d = 新しい例 %d + gen015 の確認用 %d %s)"
      % (G22_OUT_DIR, CONTEXT_TOP_K, len(g22_splits["train"]), g22_n_new["train"], min(G22_OLD_N, len(g22_old_train)), g22_counts["train"],
         len(g22_splits["valid"]), g22_n_new["valid"], len(g22_old["valid"]), g22_counts["valid"]))
drive.flush_and_unmount()
print("[gen-data22] Drive への書き込みが終わった")

# ---- セル M ここまで ----

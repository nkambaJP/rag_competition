# =====================================================================
# gen_data23: gen023 の学習データ作り。gen015 の学習データの問いを、いまの検索(run050。資料 7 件)にかけ直して、全部の例を本番と同じ形にする(Google Colab で実行すること)
# ---------------------------------------------------------------------
# なぜ作るか(2026/11/28。本人の決定「用意して」):
#  gen015 は run025 の検索の資料 5 件で学習した。本番(run050)は資料 7 件(書かれた記事から 4 件 + 2 つ目の候補の記事から 1 件 + 順位から)。
#  gen022 は「gen015 の続きから、足した問いだけを 7 件の形で学習」した(gen015 の例 700 は 5 件のまま)。
#  gen023 は、gen015 の学習データの問い(1,901 問)も run050 の検索にかけ直し、全部の例を 7 件の形にして、元の Qwen/Qwen3.5-0.8B から学習し直す。
#  gen022 のために作った例(gen015 が見ていない問い。train 586 / valid 29。もう 7 件の形)も足す。
#
# セルは 3 つ。
#  セル A・セル B: run050 の notebook のコピーに入れて、T4 で動かす(検索だけ。生成モデルは使わない)。[step5.1 pipeline] は run050 のまま(書き換えない)。
#     記事名の生成とビーム探索は 1 回ごとに RAM が減るので、問いを G23_PARTS 個に分け、1 セッションで 1 つ分だけ処理する(G23_PART を変えて、セッションを分ける)。
#     結果は FT_DIR/data_gen023_raw_r50/retrieved_part<n>of<N>.jsonl に保存する(資料 7 件まで)。
#  セル M: 全部の分がそろってから、新しい notebook の 1 つのセルに貼って動かす(GPU は要らない。Drive のマウントもこのセルが行う)。
#     正解の chunk が資料にある問いだけを例にして(規則は gen015 のときと同じ)、gen022 のために作った例と合わせて
#     FT_DIR/data_gen023_k7(train.jsonl、valid.jsonl)に保存する。資料の並びは本番と同じ(配布の bge の点の順)。
#     学習用と確認用の分け方は、gen015 のとき、gen022 のときのまま。
#
# 使い方(セル A・B。**run050 の notebook のコピー**から作る。gen_data22 の notebook のコピーから作ってもよい。そのときはセル A とセル B の中身を下のものに置き換える):
#  1. [step1.1 config] を次のように変える。
#       RUN_ID = "gen_data23"
#       WORK_DIR = DRIVE_ROOT + "/LLM講座最終コンペ_gen"   (本番の LLM講座最終コンペ_work から変える)
#  2. [step1.3 storage] の直後([step2.1 data] の前)に新しいセルを作り、下の「セル A」を貼る。G23_PART を、このセッションで処理する分(1〜5)にする。
#  3. [step5.1 pipeline] は run050 のまま(src/retrieve_nav4.py、NAV_ALT = True、NAV_LAYOUT = "LBBB"、NAV_QTITLE_LAYOUT = "LBB")。書き換えない。
#  4. [step5.1 pipeline] の直後に新しいセルを作り、下の「セル B」を貼る。
#  5. GPU(T4)が付いていることを確かめてから、[step0.1 setup-install] → セッション再起動 → [step1.1 config] を選んで「以降のセルを実行」。
#     セル B の最後でわざとエラーを出して止める(正常)。[step6.1 retrieval] 以降は実行しない。
#  6. G23_PART を変えて、残りの分も同じ手順で動かす(2 つのセッションを同じ時刻に始めない。片方の [step2.1 data] が終わってから、もう片方を始める)。
#  7. [nav] と [gen-data23] の行(件数、時間、メモリの数だけ)を Claude Code に伝える。
#
# 規約との関係:
#  - 使うデータは許可データ(JEMHopQA train、JSQuAD train、auto-wiki-qa のつないだ問い。作成済み)と配布チャンク。本番の質問は使わない(セル A が WORK_DIR と RUN_ID を確かめる)。
#  - 使うモデルは配布のモデルと、その派生(nav001、ft005)。データの選別は機械的な規則だけ(正解の文字列が資料にあるか)。人手も、ほかの LLM も使わない。
#  - 表示は件数だけ。すべて Colab 上で行う。
#
# 時間(見込み): 1 つの分(約 380 問)で、[step5.1] が 40〜45 分(gen_data22 は 365 問で 39 分)。セル M は数分。
# =====================================================================

# ---- セル A ここから([step1.3 storage] の直後) ----

import json, os

assert WORK_DIR.endswith("/LLM講座最終コンペ_gen"), "WORK_DIR が想定と違う。ここで止める"
assert RUN_ID == "gen_data23", "RUN_ID を gen_data23 にする"
FT_DIR = DRIVE_ROOT + "/LLM講座最終コンペ_ft"
G23_PART = 1              # このセッションで処理する分(1 から G23_PARTS まで)。セッションごとに変える
G23_PARTS = 5             # 分ける数。全部のセッションで同じ値にする
G23_MAX = 400             # 1 セッションで処理する問いの上限(gen_data22 は 365 問で最後まで動いた。本番は 301 問)
G23_OLD_DIR = FT_DIR + "/data_gen015_r25"                    # gen015 の学習データ(読むだけ)
G23_ROWS_PATH = FT_DIR + "/data_gen020_raw_r33/rows.json"    # 問いの一覧(正解の記事名が入っている。読むだけ)
G23_RAW_DIR = FT_DIR + "/data_gen023_raw_r50"
assert isinstance(G23_PART, int) and 1 <= G23_PART <= G23_PARTS, "G23_PART は 1 から G23_PARTS までの整数"


def g23_read_jsonl(path):
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


for g23_p in (G23_ROWS_PATH, G23_OLD_DIR + "/train.jsonl", G23_OLD_DIR + "/valid.jsonl"):
    assert os.path.isfile(g23_p), "%s がない。ここで止める" % g23_p
with open(G23_ROWS_PATH, encoding="utf-8") as f:
    g23_rows_by_id = {r["id"]: r for r in json.load(f)}
# gen015 の学習データの問い(学習用 → 確認用の順。ファイルの並びのまま)。問いの文は gen015 の例のものを使い、正解の記事名などは一覧から取る
G23_ALL, g23_n_diff = [], 0
for g23_name in ("train", "valid"):
    for g23_ex in g23_read_jsonl(os.path.join(G23_OLD_DIR, g23_name + ".jsonl")):
        assert g23_ex["id"] in g23_rows_by_id, "gen015 の学習データの問いが、問いの一覧(rows.json)にない。ここで止める"
        g23_row = g23_rows_by_id[g23_ex["id"]]
        assert g23_row["source"] == g23_ex["source"], "出どころが、問いの一覧と違う。ここで止める"
        g23_n_diff += g23_row["question"] != g23_ex["question"]
        G23_ALL.append(dict(g23_row, question=g23_ex["question"], split=g23_name))
assert len(G23_ALL) == 1901 and len({r["id"] for r in G23_ALL}) == len(G23_ALL), "gen015 の学習データの問いの数が想定(1,901)と違う: %d。ここで止める" % len(G23_ALL)
# 問いの一覧(id の並び)を保存し、どのセッションでも同じ分け方になることを確かめる
os.makedirs(G23_RAW_DIR, exist_ok=True)
G23_IDS_PATH = G23_RAW_DIR + "/old_ids_%dparts.json" % G23_PARTS
if os.path.isfile(G23_IDS_PATH):
    with open(G23_IDS_PATH, encoding="utf-8") as f:
        assert json.load(f) == [r["id"] for r in G23_ALL], "問いの一覧が、前に保存したものと違う。ここで止める"
else:
    with open(G23_IDS_PATH, "w", encoding="utf-8") as f:
        json.dump([r["id"] for r in G23_ALL], f)
G23_ROWS = [r for i, r in enumerate(G23_ALL) if i % G23_PARTS == G23_PART - 1]
assert len(G23_ROWS) <= G23_MAX, "1 セッションの問いが %d 問で、上限 %d を超える。G23_PARTS を増やす(全部のセッションで同じ値にする)" % (len(G23_ROWS), G23_MAX)
# 質問ファイルを作る(同じ文の問いは 1 つにまとめる)。[step4.1 dense-search] はこのファイルの質問だけを先にまとめて検索する。[step2.1 data] が本番の質問を取得するのも防ぐ
g23_q_seen, g23_q_list = set(), []
for r in G23_ROWS:
    if r["question"] not in g23_q_seen:
        g23_q_seen.add(r["question"])
        g23_q_list.append({"q_id": r["id"], "question": r["question"]})
write_json(QUESTIONS_PATH, g23_q_list)
print("[gen-data23] 作り直す問い %d 問(gen015 の学習用 %d、確認用 %d。JEMHopQA %d、JSQuAD %d、つないだ問い %d)。問いの文が一覧(rows.json)と違うもの %d"
      % (len(G23_ALL), sum(r["split"] == "train" for r in G23_ALL), sum(r["split"] == "valid" for r in G23_ALL),
         sum(r["source"] == "jemhopqa" for r in G23_ALL), sum(r["source"] == "jsquad" for r in G23_ALL), sum(r["source"] == "concat" for r in G23_ALL), g23_n_diff))
print("[gen-data23] このセッションの分: %d / %d、質問を保存した: %d 問(同じ文をまとめて %d 文。JEMHopQA %d、JSQuAD %d、つないだ問い %d)"
      % (G23_PART, G23_PARTS, len(G23_ROWS), len(g23_q_list), sum(r["source"] == "jemhopqa" for r in G23_ROWS),
         sum(r["source"] == "jsquad" for r in G23_ROWS), sum(r["source"] == "concat" for r in G23_ROWS)))

# ---- セル A ここまで ----


# ---- セル B ここから([step5.1 pipeline] の直後) ----

import json, os, re, time, unicodedata

assert "G23_ROWS" in globals() and RUN_ID == "gen_data23" and WORK_DIR.endswith("/LLM講座最終コンペ_gen"), "セル A(src/gen_sft_data23.py)を先に実行する"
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
assert all(r["question"] in _NAV_FINAL and r["question"] in _NAV_ALT for r in G23_ROWS), "[step5.1] が全問を処理していない([nav] の行が出ているかを確かめる)。ここで止める"
G23_YES_NO = {"yes", "no", "はい", "いいえ"}


def g23_norm(s):
    # src/gen_sft_data5.py の norm と同じ
    s = unicodedata.normalize("NFKC", str(s))
    s = re.sub(r"[\s「」『』()（）\[\]【】\"'、。,.]", "", s)
    return s.lower()


def g23_tnorm(s):
    return unicodedata.normalize("NFKC", str(s)).replace(" ", "").replace("　", "").lower()


def g23_pick_chunk(row, contexts):
    # 正解の chunk_id(src/gen_sft_data20.py の g20_pick_chunk と同じ)。条件を満たすものがなければ None
    if row["source"] == "concat":
        bridge, gold = g23_tnorm(row["gold_titles"][1]), g23_norm(row["answer"])
        return next((c["chunk_id"] for c in contexts
                     if g23_tnorm(c["title"]) == bridge and gold and gold in g23_norm(c["title"] + c["text"])), None)
    if row["source"] == "jemhopqa" and g23_norm(row["answer"]) in G23_YES_NO:
        titles = {g23_norm(t) for t in row["gold_titles"]}
        return next((c["chunk_id"] for c in contexts if g23_norm(c["title"]) in titles), None)
    golds = [g23_norm(a) for a in row["answers"] if g23_norm(a)]
    return next((c["chunk_id"] for c in contexts if any(g in g23_norm(c["title"] + c["text"]) for g in golds)), None)


g23_out_path = G23_RAW_DIR + "/retrieved_part%dof%d.jsonl" % (G23_PART, G23_PARTS)
g23_n = {}
with open(g23_out_path + ".tmp", "w", encoding="utf-8") as g23_f:
    for r in G23_ROWS:
        q = r["question"]
        ctx, used = _NAV_FINAL[q]                 # 最終の資料(本番と同じ並び。配布の bge の点の順)
        assert len(ctx) <= CONTEXT_TOP_K and len({c["chunk_id"] for c in ctx}) == len(ctx), "資料の数が想定と違う。ここで止める"
        g23_f.write(json.dumps({"id": r["id"], "contexts": [{"chunk_id": c["chunk_id"], "title": c["title"], "text": c["text"]} for c in ctx],
                                "used": bool(used), "nav_title": _NAV_TITLE.get(q), "alt_title": _NAV_ALT.get(q)}, ensure_ascii=False) + "\n")
        st = g23_n.setdefault(r["source"], {"n": 0, "kept": 0, "used": 0, "alt": 0, "full": 0, "pos": [0] * CONTEXT_TOP_K})
        st["n"] += 1
        st["used"] += bool(used)
        st["alt"] += _NAV_ALT.get(q) is not None
        st["full"] += len(ctx) == CONTEXT_TOP_K
        g23_cid = g23_pick_chunk(r, ctx)
        if g23_cid is not None:
            st["kept"] += 1
            st["pos"][[c["chunk_id"] for c in ctx].index(g23_cid)] += 1
os.replace(g23_out_path + ".tmp", g23_out_path)
for g23_s in sorted(g23_n):
    st = g23_n[g23_s]
    print("[gen-data23] %s: 質問 %d、書かれた記事を使った %d、2 つ目の候補がある %d、資料が %d 件そろった %d、正解の chunk が資料にある(学習の例にできる)%d。正解の chunk の位置 1〜%d 番目: %s"
          % (g23_s, st["n"], st["used"], st["alt"], CONTEXT_TOP_K, st["full"], st["kept"], CONTEXT_TOP_K, " / ".join(str(x) for x in st["pos"])))
print("[gen-data23] 保存した: %s(%d 問。分 %d / %d)" % (g23_out_path, len(G23_ROWS), G23_PART, G23_PARTS))
raise RuntimeError("[gen-data23] 完了。以降のセルを実行しないように、ここで止めている(正常)")

# ---- セル B ここまで ----


# ---- セル M ここから(全部の分がそろってから、新しい notebook の 1 つのセルで実行する。GPU は要らない) ----

import json, os, random, re, unicodedata

from google.colab import drive

drive.mount("/content/drive")

G23_PARTS = 5             # セル A と同じ値
G23_ADD_NEW = True        # gen022 のために作った例(gen015 が見ていない問い。もう資料 7 件の形)も足す
G23_SEED = 42
CONTEXT_TOP_K = 7
DRIVE_ROOT = "/content/drive/MyDrive"
FT_DIR = DRIVE_ROOT + "/LLM講座最終コンペ_ft"
G23_RAW_DIR = FT_DIR + "/data_gen023_raw_r50"
G23_ROWS_PATH = FT_DIR + "/data_gen020_raw_r33/rows.json"
G23_OLD_DIR = FT_DIR + "/data_gen015_r25"
G23_NEW_DIR = FT_DIR + "/data_gen022_k7"      # gen022 の学習データ(足した問いの例だけを取り出す)
G23_OUT_DIR = FT_DIR + "/data_gen023_k7"
G23_YES_NO = {"yes", "no", "はい", "いいえ"}


def g23_read_jsonl(path):
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def g23_norm(s):
    s = unicodedata.normalize("NFKC", str(s))
    s = re.sub(r"[\s「」『』()（）\[\]【】\"'、。,.]", "", s)
    return s.lower()


def g23_tnorm(s):
    return unicodedata.normalize("NFKC", str(s)).replace(" ", "").replace("　", "").lower()


def g23_pick_chunk(row, contexts):
    # セル B と同じ(src/gen_sft_data20.py の g20_pick_chunk と同じ)
    if row["source"] == "concat":
        bridge, gold = g23_tnorm(row["gold_titles"][1]), g23_norm(row["answer"])
        return next((c["chunk_id"] for c in contexts
                     if g23_tnorm(c["title"]) == bridge and gold and gold in g23_norm(c["title"] + c["text"])), None)
    if row["source"] == "jemhopqa" and g23_norm(row["answer"]) in G23_YES_NO:
        titles = {g23_norm(t) for t in row["gold_titles"]}
        return next((c["chunk_id"] for c in contexts if g23_norm(c["title"]) in titles), None)
    golds = [g23_norm(a) for a in row["answers"] if g23_norm(a)]
    return next((c["chunk_id"] for c in contexts if any(g in g23_norm(c["title"] + c["text"]) for g in golds)), None)


def g23_evidence_all(row, contexts):
    if not row.get("evidence"):
        return None
    return all(any(g23_tnorm(c["title"]) == g23_tnorm(t) and any(g23_tnorm(v) and g23_tnorm(v) in g23_tnorm(c["text"]) for v in vals)
                   for c in contexts) for t, vals in row["evidence"])


g23_ids_path = G23_RAW_DIR + "/old_ids_%dparts.json" % G23_PARTS
assert os.path.isfile(g23_ids_path), "%s がない(セル A をまだ実行していないか、G23_PARTS が違う)。ここで止める" % g23_ids_path
with open(g23_ids_path, encoding="utf-8") as f:
    g23_ids = json.load(f)
g23_retrieved = {}
for g23_p in range(1, G23_PARTS + 1):
    g23_path = G23_RAW_DIR + "/retrieved_part%dof%d.jsonl" % (g23_p, G23_PARTS)
    assert os.path.isfile(g23_path), "%s がない(分 %d の検索がまだ済んでいない)。ここで止める" % (g23_path, g23_p)
    for m in g23_read_jsonl(g23_path):
        g23_retrieved[m["id"]] = m
assert set(g23_retrieved) == set(g23_ids), "検索の結果がそろっていない(一覧 %d 問、結果 %d 問)。ここで止める" % (len(g23_ids), len(g23_retrieved))
with open(G23_ROWS_PATH, encoding="utf-8") as f:
    g23_rows = {r["id"]: r for r in json.load(f)}
g23_old = {name: g23_read_jsonl(os.path.join(G23_OLD_DIR, name + ".jsonl")) for name in ("train", "valid")}
assert [r["id"] for r in g23_old["train"] + g23_old["valid"]] == g23_ids, "gen015 の学習データが、セル A のときと違う。ここで止める"

# gen015 の問い: いまの検索の資料に付け替える。学習用と確認用の分け方は gen015 のまま。正解の chunk が資料にない問いは使わない
g23_splits = {"train": [], "valid": []}
g23_stat = {}
for g23_name in ("train", "valid"):
    for g23_ex in g23_old[g23_name]:
        g23_row = dict(g23_rows[g23_ex["id"]], question=g23_ex["question"])
        contexts = list(g23_retrieved[g23_ex["id"]]["contexts"])       # 本番と同じ並び(配布の bge の点の順)
        assert len(contexts) <= CONTEXT_TOP_K and len({c["chunk_id"] for c in contexts}) == len(contexts), "資料の数が想定と違う。ここで止める"
        st = g23_stat.setdefault(g23_ex["source"], {"n": 0, "train": 0, "valid": 0, "full": 0, "same": 0, "pos": [0] * CONTEXT_TOP_K})
        st["n"] += 1
        cid = g23_pick_chunk(g23_row, contexts)
        if cid is None:
            continue
        st[g23_name] += 1
        st["full"] += len(contexts) == CONTEXT_TOP_K
        st["same"] += cid == g23_ex["chunk_id"]
        st["pos"][[c["chunk_id"] for c in contexts].index(cid)] += 1
        g23_splits[g23_name].append({"id": g23_ex["id"], "source": g23_ex["source"], "question": g23_ex["question"],
                                     "answer": g23_ex["answer"], "answers": g23_ex["answers"], "contexts": contexts, "chunk_id": cid,
                                     "type": g23_ex.get("type"), "evidence_all": g23_evidence_all(g23_row, contexts)})
for g23_s in ("jemhopqa", "jsquad", "concat"):
    st = g23_stat.get(g23_s)
    if st:
        print("[gen-data23] %s: gen015 の問い %d、使う %d(学習用 %d、確認用 %d。資料が %d 件そろった例 %d)。正解の chunk の位置 1〜%d 番目: %s。正解の chunk が gen015 のときと同じ %d"
              % (g23_s, st["n"], st["train"] + st["valid"], st["train"], st["valid"], CONTEXT_TOP_K, st["full"],
                 CONTEXT_TOP_K, " / ".join(str(x) for x in st["pos"]), st["same"]))
g23_n_old = {name: len(rows_out) for name, rows_out in g23_splits.items()}
assert g23_n_old["train"] >= 1000 and g23_n_old["valid"] >= 30, "使える例が少なすぎる(train %d / valid %d)。ここで止める" % (g23_n_old["train"], g23_n_old["valid"])
# gen022 のために作った例(gen015 が見ていない問い)を足す。分け方は gen022 のときのまま
g23_n_new = {"train": 0, "valid": 0}
g23_old_id_set = set(g23_ids)
if G23_ADD_NEW:
    for g23_name in ("train", "valid"):
        g23_new = [r for r in g23_read_jsonl(os.path.join(G23_NEW_DIR, g23_name + ".jsonl")) if r["id"] not in g23_old_id_set]
        assert all(len(r["contexts"]) <= CONTEXT_TOP_K for r in g23_new), "足す例の資料の数が想定と違う。ここで止める"
        g23_n_new[g23_name] = len(g23_new)
        g23_splits[g23_name] += g23_new
    assert (g23_n_new["train"], g23_n_new["valid"]) == (586, 29), "足す例の数が gen022 のとき(586 / 29)と違う: %r。ここで止める" % (g23_n_new,)
random.Random(G23_SEED).shuffle(g23_splits["train"])
random.Random(G23_SEED).shuffle(g23_splits["valid"])
assert len({r["id"] for r in g23_splits["train"] + g23_splits["valid"]}) == len(g23_splits["train"]) + len(g23_splits["valid"]), "id が重複している"
os.makedirs(G23_OUT_DIR, exist_ok=True)
for name, rows_out in g23_splits.items():
    with open(os.path.join(G23_OUT_DIR, name + ".jsonl"), "w", encoding="utf-8") as f:
        for r in rows_out:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
g23_counts = {name: {s: sum(r["source"] == s for r in rows_out) for s in ("jemhopqa", "jsquad", "concat")} for name, rows_out in g23_splits.items()}
print("[gen-data23] 保存した: %s(すべて資料 %d 件まで。train %d = gen015 の問い %d + 足した問い %d %s / valid %d = gen015 の問い %d + 足した問い %d %s)"
      % (G23_OUT_DIR, CONTEXT_TOP_K, len(g23_splits["train"]), g23_n_old["train"], g23_n_new["train"], g23_counts["train"],
         len(g23_splits["valid"]), g23_n_old["valid"], g23_n_new["valid"], g23_counts["valid"]))
drive.flush_and_unmount()
print("[gen-data23] Drive への書き込みが終わった")

# ---- セル M ここまで ----

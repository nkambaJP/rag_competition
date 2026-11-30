# =====================================================================
# gen015 の学習データの作成(Google Colab の T4 で実行すること)
# ---------------------------------------------------------------------
# 目的:
#  規則でつないだ 2 段の問いを増やす。gen014(data_gen009_r25。つないだ問いは学習に 391 例)は、
#  つないだ問いを入れていない gen013 を LB で +0.048(+14.5 点)上回った(run032 = 0.50498、2026/11/21)。
#  結果を見る前に決めた基準(+3 点以上なら、つないだ問いをさらに増やす)に従う。
#  data_gen009_r25 はそのまま使い、新しくつないだ問いだけを検索して足す(data_gen015_r25)。
#  学習は src/gen_sft_train.py で行う(DATA_DIR = FT_DIR + "/data_gen015_r25"、FT_RUN = "gen015"、EPOCHS = 3)。
#
# つなぎ方: src/gen_sft_data9.py と同じ規則(問い 1 の答えが問い 2 の記事の名前。問い 2 の文の記事名を、
#  問い 1 の文の「〜は誰 / 何 / どこ」の「〜」に置き換える。足す文字はない。人は問題文を書かない。モデルも使わない)。
#  終わりの形の規則、長さの条件、auto-wiki-qa の版も同じ。
#
# gen_sft_data9.py から変えたこと(数を増やすための、組み合わせ方だけ):
#  - gen_data9 は「問い 1 の記事、問い 2 の記事は、それぞれ 1 回しか使わない」。そのため問い 1 の候補 1,421 のうち 894 問になった。
#    ここでは、1 つの問い 1 を PER_FIRST(2)回まで、1 つの問い 2 の記事を PER_BRIDGE(5。gen_data9 の分を含む)回まで使う。
#    問い 2 は、まだ使っていないものを先に選ぶ。
#  - gen_data9 の 894 問と同じ組(id)、同じ問いの文になるものは作らない。
#  - 問い 1 の候補から外れた理由の内訳(件数だけ)を表示する(次に規則を広げるかどうかの判断に使う)。
#
# 使い方(gen014 のデータ作成(H-2)に使った gen_data9 の notebook のコピーから作る。提出には使わない):
#  1. [step1.1 config] を次のように変える。
#       RUN_ID = "gen_data15"
#     WORK_DIR = DRIVE_ROOT + "/LLM講座最終コンペ_gen" と CONTEXT_TOP_K = 5 はそのまま。他も変えない。
#  2. [step1.3 storage] の直後にある「セル A」の中身を、下の「セル A」に置き換える。
#     セル A がないと、[step2.1 data] が本番の質問を gen のフォルダに取得してしまう。
#  3. [step5.1 pipeline] の retrieve() は src/retrieve_run025.py のまま(H-2 と同じ。src/retrieve_run033.py にしない)。
#  4. [step5.1 pipeline] の直後にある「セル B」の中身を、下の「セル B」に置き換える。
#  5. [step0.1 setup-install] → セッション再起動 → [step1.1 config] を選んで「以降のセルを実行」。
#     セル B の最後でわざとエラーを出して止める(正常)。[step6.1 retrieval] 以降は実行しない。
#  6. [gen-data15] の行(件数だけ)を Claude Code に伝える。
#     出力ファイルにはチャンクの本文と正解が入るので、Claude Code に見せない・リポジトリにコピーしない。
#  7. すぐランタイムを削除する。
#  途中で切れたら同じ手順でやり直す。つないだ問いと検索結果は Drive に保存してあり、続きから再開する。
#
# 入力と出力:
#  入力  FT_DIR/data_gen009_r25(train.jsonl、valid.jsonl。読むだけ)、FT_DIR/data_gen009_raw_r25/concat_rows.json(読むだけ)
#  出力  FT_DIR/data_gen015_raw_r25/concat_rows.json(新しくつないだ問い、再開用)、retrieved.jsonl(検索結果、再開用)
#        FT_DIR/data_gen015_r25(train.jsonl、valid.jsonl)= data_gen009_r25 + 新しくつないだ問い
#
# 規約との関係: src/gen_sft_data9.py と同じ。
#  - auto-wiki-qa は「使用可能データセット一覧」に載っている。取得元から直接取得する(gen004 と同じ revision)。
#  - 2 つの問いを規則でつなぐことは、公開 Q&A(2026/11/15 0:15 の質問への回答)で「規則的にデータを連結すること → 認められます」。
#    問題文は、元の問いの文字列をプログラムが切ってつなぐだけ。選別も文字列の一致と長さと回数だけで、人手も LLM も使わない。
#  - 本番の質問は使わない。セル A が WORK_DIR を確認し、つないだ問いで質問ファイルを先に作る。
#  - すべて Colab 上で行う。表示は件数だけ。
#  - HF の README には auto-wiki-qa(CC BY-SA 4.0)の帰属表示を入れる(src/gen_hf_upload.py の gen015 の行)。
#
# 時間(見込み): 配布チャンクのタイトルの読み取りと auto-wiki-qa の取得・組み合わせ 約 10 分、
#  検索は 100 問あたり約 4.5 分(1,500 問なら約 70 分、上限の 2,400 問なら約 110 分)。
# =====================================================================

# ---- セル A ここから([step1.3 storage] の直後) ----

import json, os, random, re, time, unicodedata
import pyarrow.parquet as pq
from huggingface_hub import HfApi, hf_hub_download

assert WORK_DIR.endswith("/LLM講座最終コンペ_gen"), "WORK_DIR が想定と違う。ここで止める"
assert RUN_ID == "gen_data15", "RUN_ID を gen_data15 にする"
FT_DIR = DRIVE_ROOT + "/LLM講座最終コンペ_ft"
DATA_TAG = "_r25"         # run025 の検索(src/retrieve_run025.py)で資料を付けたデータ
BASE_NAME = "data_gen009" + DATA_TAG    # 元にするデータ(gen014 の学習データ。読むだけ)
OUT_NAME = "data_gen015" + DATA_TAG     # 出力
OLD_ROWS_PATH = FT_DIR + "/data_gen009_raw" + DATA_TAG + "/concat_rows.json"   # gen_data9 のつないだ問い 894 問(読むだけ)
RAW_DIR = FT_DIR + "/data_gen015_raw" + DATA_TAG   # 新しくつないだ問いと検索結果(再開用)
N_NEW = 2400              # 新しくつなぐ問いの数の上限(検索する数。使える例はこの一部)
PER_FIRST = 2             # 1 つの問い 1 から新しく作る問いの数の上限
PER_BRIDGE = 5            # 1 つの問い 2 の記事を使う回数の上限(gen_data9 の分を含む)
AW_MIN_ANSWER_LEN = 2     # 以下は src/gen_sft_data9.py と同じ値
AW_MAX_ANSWER_LEN = 20
BRIDGE_MIN_LEN = 2
DESC_MIN_LEN = 6
DESC_MAX_LEN = 60
QUESTION_MAX_LEN = 150
GEN_SEED = 42
AUTOWIKI_REPO = "cl-nagoya/auto-wiki-qa"
AUTOWIKI_REVISION = "672dd0d496352282b4064e944a16e00315b796a8"   # gen004 のデータ作成で使った版

assert DATA_TAG == "_r25", "このセルは run025 の検索のデータ用"
assert os.path.isfile(os.path.join(FT_DIR, BASE_NAME, "train.jsonl")) and os.path.isfile(os.path.join(FT_DIR, BASE_NAME, "valid.jsonl")), \
    "%s がない。ここで止める" % BASE_NAME
assert os.path.isfile(OLD_ROWS_PATH), "gen_data9 のつないだ問い(%s)がない。ここで止める" % OLD_ROWS_PATH

# 問い 1 の終わりの形(src/gen_sft_data9.py と同じ)。「D は 誰 / 何 / どこ … ですか」の D を取り出す
_C9_TAIL = re.compile(r"^(.+?)(?:とは|は)(?:誰|だれ|何|なに|どこ|どれ|どちら)"
                      r"(?:という名前|と呼ばれていますか|と呼ばれますか|といいますか|と言いますか)?"
                      r"(?:なのでしょうか|なのですか|でしょうか|ですか|か)?[?？。\s]*$")
# D にこれらが入っていたら使わない(D の中に別の問いかけや文の切れ目がある)
_C9_ASK = ("何", "誰", "だれ", "どこ", "どの", "どれ", "どちら", "どんな", "いつ", "なぜ", "?", "？", "。")
# D がこれらで終わっていたら使わない(「〜では どこ」のように、D が名詞のかたまりになっていない)
_C9_BAD_END = ("で", "に", "と", "へ", "を", "が", "も", "の", "や", "から", "まで", "より")


def c9_tnorm(s):
    return unicodedata.normalize("NFKC", str(s)).replace(" ", "").replace("　", "").lower()


def c15_descriptor(query):
    # 戻り値: (D, 外れた理由)。条件は src/gen_sft_data9.py の c9_descriptor と同じ。使えるときの理由は None
    m = _C9_TAIL.match(query.strip())
    if not m:
        return None, "終わりの形が合わない"
    d = m.group(1).strip()
    if len(d) < DESC_MIN_LEN:
        return None, "D が短い(4〜5 文字)" if len(d) >= 4 else "D が短い(3 文字以下)"
    if len(d) > DESC_MAX_LEN:
        return None, "D が長い"
    if any(w in d for w in _C9_ASK):
        return None, "D の中に問いかけがある"
    if d.endswith(_C9_BAD_END):
        return None, "D が「の」で終わる" if d.endswith("の") else "D がほかの助詞で終わる"
    return d, None


os.makedirs(RAW_DIR, exist_ok=True)
start = time.time()
with open(OLD_ROWS_PATH, encoding="utf-8") as f:
    OLD_ROWS = json.load(f)
assert len(OLD_ROWS) >= 800 and all(r["source"] == "concat" for r in OLD_ROWS), "gen_data9 のつないだ問いの数が想定(894)と違う"
C9_ROWS_PATH = os.path.join(RAW_DIR, "concat_rows.json")
MIN_NEW = 200             # 新しい問いがこれより少なければ止める(保存もしない)
GEN_ROWS = []
if os.path.isfile(C9_ROWS_PATH):
    with open(C9_ROWS_PATH, encoding="utf-8") as f:
        GEN_ROWS = json.load(f)
    if len(GEN_ROWS) >= MIN_NEW:
        print("[gen-data15] 新しくつないだ問い: 保存済みの %d 問を使う" % len(GEN_ROWS))
    else:
        GEN_ROWS = []
if not GEN_ROWS:
    # 配布チャンクにある記事のタイトル(空白と大文字小文字の違いをならした形 → 元のタイトル。ならした形が重なるものは使わない)
    corpus_titles, by_norm, dup = set(), {}, set()
    for name in sorted(f for f in os.listdir(CHUNKS_DIR) if f.startswith("chunks-") and f.endswith(".jsonl")):
        with open(os.path.join(CHUNKS_DIR, name), encoding="utf-8") as f:
            for line in f:
                corpus_titles.add(json.loads(line)["title"])
    for t in corpus_titles:
        k = c9_tnorm(t)
        if k in by_norm:
            dup.add(k)
        by_norm[k] = t
    for k in dup:
        del by_norm[k]
    print("[gen-data15] 配布チャンクの記事 %d 件(%.0f 分)" % (len(corpus_titles), (time.time() - start) / 60))

    api = HfApi(token=HF_READ_TOKEN)
    files = sorted(f for f in api.list_repo_files(AUTOWIKI_REPO, repo_type="dataset", revision=AUTOWIKI_REVISION)
                   if f.endswith(".parquet"))
    assert files, "auto-wiki-qa の parquet が見つからない"
    rows, n_total = [], 0          # 配布チャンクにある記事から作られた問いだけ
    for fname in files:
        path = hf_hub_download(AUTOWIKI_REPO, fname, repo_type="dataset", revision=AUTOWIKI_REVISION, token=HF_READ_TOKEN)
        for batch in pq.ParquetFile(path).iter_batches(batch_size=100000, columns=["query", "answer", "title"]):
            d = batch.to_pydict()
            for query, answer, title in zip(d["query"], d["answer"], d["title"]):
                idx = n_total
                n_total += 1
                if title in corpus_titles and query and answer:
                    rows.append((idx, query.strip(), answer.strip(), title))
    assert n_total > 2_000_000, "auto-wiki-qa の件数が想定(2,377,503)と違う"

    # 問い 2 の候補: 記事名が文にちょうど 1 回出てくる、答えが短い、答えが文や記事名に入っていない(gen_data9 と同じ)
    second = {}
    for idx, query, answer, title in rows:
        if len(title) < BRIDGE_MIN_LEN or c9_tnorm(title) not in by_norm or query.count(title) != 1:
            continue
        if not (AW_MIN_ANSWER_LEN <= len(answer) <= AW_MAX_ANSWER_LEN):
            continue
        na = c9_tnorm(answer)
        if not na or na in c9_tnorm(query) or na == c9_tnorm(title):
            continue
        second.setdefault(title, []).append((idx, query, answer))
    # 問い 1 の候補: 答えが別の記事の名前で、その記事に問い 2 の候補があり、文から D を取り出せる(gen_data9 と同じ)
    first, n_bridge, why = [], 0, {}
    for idx, query, answer, title in rows:
        bridge = by_norm.get(c9_tnorm(answer))
        if bridge is None or bridge == title or bridge not in second:
            continue
        n_bridge += 1
        desc, reason = c15_descriptor(query)
        if desc is not None and c9_tnorm(bridge) in c9_tnorm(query):
            desc, reason = None, "問い 1 の文に問い 2 の記事名がある"
        if desc is None:
            why[reason] = why.get(reason, 0) + 1
            continue
        first.append((idx, desc, title, bridge))

    # 組み合わせ: gen_data9 の 894 問と同じ組・同じ文は作らない。1 つの問い 1 は PER_FIRST 回まで、1 つの問い 2 の記事は PER_BRIDGE 回まで
    old_ids = {r["id"] for r in OLD_ROWS}
    old_first = {int(r["id"][1:].split("_")[0]) for r in OLD_ROWS}
    seen_q = {c9_tnorm(r["question"]) for r in OLD_ROWS}
    bridge_n, second_n, first_n = {}, {}, {}
    for r in OLD_ROWS:
        bridge_n[r["gold_titles"][1]] = bridge_n.get(r["gold_titles"][1], 0) + 1
        idx2_old = int(r["id"][1:].split("_")[1])
        second_n[idx2_old] = second_n.get(idx2_old, 0) + 1
    rng = random.Random(GEN_SEED + 15)
    rng.shuffle(first)
    GEN_ROWS = []
    for round_no in range(PER_FIRST):          # 1 周目で問い 1 ごとに 1 問、2 周目で 2 問目(問い 1 がかたよらないように)
        for idx1, desc, title1, bridge in first:
            if len(GEN_ROWS) >= N_NEW:
                break
            if first_n.get(idx1, 0) != round_no or bridge_n.get(bridge, 0) >= PER_BRIDGE:
                continue
            options = list(second[bridge])
            rng.shuffle(options)
            options.sort(key=lambda o: second_n.get(o[0], 0))   # まだ使っていない問い 2 を先に(同じ回数の中の順は、上の並べ替えのまま)
            for idx2, query2, answer2 in options:
                rid = "c%d_%d" % (idx1, idx2)
                question = query2.replace(bridge, desc)
                nq = c9_tnorm(question)
                if rid in old_ids or nq in seen_q or len(question) > QUESTION_MAX_LEN or c9_tnorm(bridge) in nq or c9_tnorm(answer2) in nq:
                    continue
                GEN_ROWS.append({"id": rid, "source": "concat", "type": "concat",
                                 "question": question, "answer": answer2, "answers": [answer2],
                                 "gold_titles": [title1, bridge], "evidence": [[title1, [bridge]], [bridge, [answer2]]]})
                old_ids.add(rid)
                seen_q.add(nq)
                first_n[idx1] = first_n.get(idx1, 0) + 1
                bridge_n[bridge] = bridge_n.get(bridge, 0) + 1
                second_n[idx2] = second_n.get(idx2, 0) + 1
                break
    if len(GEN_ROWS) >= MIN_NEW:
        with open(C9_ROWS_PATH, "w", encoding="utf-8") as f:
            json.dump(GEN_ROWS, f, ensure_ascii=False)
    q_lens = sorted(len(r["question"]) for r in GEN_ROWS) or [0]
    new_first = {int(r["id"][1:].split("_")[0]) for r in GEN_ROWS}
    new_bridge = {r["gold_titles"][1] for r in GEN_ROWS}
    print("[gen-data15] auto-wiki-qa: 全 %d 問 → 配布チャンクの記事の問い %d → 問い 2 の候補がある記事 %d(候補の問い %d)"
          % (n_total, len(rows), len(second), sum(len(v) for v in second.values())))
    print("[gen-data15] 問い 1: 答えが別の記事の名前 %d → 使える %d(gen_data9 では 5,233 → 1,421)" % (n_bridge, len(first)))
    for reason, n_reason in sorted(why.items(), key=lambda kv: -kv[1]):
        print("[gen-data15]   外れた理由 %5d 件: %s" % (n_reason, reason))
    print("[gen-data15] 新しくつないだ問い %d(上限 %d): 問い 1 の種類 %d(うち gen_data9 でも使ったもの %d)、問い 2 の記事 %d 種類、"
          "問いの長さ 中央値 %d / 最大 %d 文字、%.0f 分"
          % (len(GEN_ROWS), N_NEW, len(new_first), len(new_first & old_first), len(new_bridge),
             q_lens[len(q_lens) // 2], q_lens[-1], (time.time() - start) / 60))

assert len(GEN_ROWS) >= MIN_NEW, "新しくつないだ問いが少なすぎる(%d 問)。ここで止めて、[gen-data15] の行を Claude Code に伝える" % len(GEN_ROWS)
assert len({r["id"] for r in GEN_ROWS}) == len(GEN_ROWS), "質問の id が重複している"
assert not ({r["id"] for r in GEN_ROWS} & {r["id"] for r in OLD_ROWS}), "gen_data9 の問いと id が重なっている"
# 質問ファイルを作る。[step4.1 dense-search] はこのファイルの質問だけを先にまとめて検索する。[step2.1 data] が本番の質問を取得するのも防ぐ
write_json(QUESTIONS_PATH, [{"q_id": r["id"], "question": r["question"]} for r in GEN_ROWS])
print("[gen-data15] 質問を保存した: %d 問(すべて、新しくつないだ問い)" % len(GEN_ROWS))

# ---- セル A ここまで ----


# ---- セル B ここから([step5.1 pipeline] の直後) ----

import json, os, random, re, time, unicodedata

assert RERANKER_NAME == "bge" and sorted(RETRIEVERS) == ["bge", "bm25", "ruri"] and CONTEXT_TOP_K == 5, \
    "設定が想定と違う(RERANKER_NAME は bge、検索器 3 種類、CONTEXT_TOP_K は 5)。ここで止める"
# [step5.1] の retrieve() は src/retrieve_run025.py のものだけを通す(run021 のものは SELECT_MENTION_TITLES がない。run033 のものは 2 で、SELECT_MENTION_LAYOUT がある)
# 変数は前に実行したセルのものが残ることがあるので、いまの _select_contexts の中身(呼んでいる関数の名前)でも確かめる
assert "_select_contexts" in globals() and "_AGENT_FINAL" not in globals(), "[step5.1] の retrieve() が想定と違う。ここで止める"
c15_cfg = {k: globals().get(k) for k in ("SELECT_PER_TITLE", "SELECT_MENTION_TITLES", "SELECT_MENTION_MODE")}
c15_cfg["選び方の関数"] = sorted(n for n in _select_contexts.__code__.co_names if n in ("_sel_title_chunks", "_sel_layout_chunks"))
assert c15_cfg == {"SELECT_PER_TITLE": 2, "SELECT_MENTION_TITLES": 3, "SELECT_MENTION_MODE": "lead", "選び方の関数": ["_sel_title_chunks"]}, \
    "[step5.1] の retrieve() が src/retrieve_run025.py のものではない。src/retrieve_run025.py を貼り直して [step5.1] を実行してから、このセルを実行する。いまの設定: %r" % (c15_cfg,)
assert "GEN_ROWS" in globals() and "OUT_NAME" in globals() and RUN_ID == "gen_data15", "セル A(src/gen_sft_data15.py)を先に実行する"
VALID_FRAC = 0.05         # 新しくつないだ問いのうち、確認用に分ける割合(gen_data9 と同じ)


def c9_norm(s):
    # src/gen_sft_data5.py の norm と同じ
    s = unicodedata.normalize("NFKC", str(s))
    s = re.sub(r"[\s「」『』()（）\[\]【】\"'、。,.]", "", s)
    return s.lower()


def c9_pick_chunk(row, contexts):
    # 正解の chunk_id: 記事名が問い 2 の記事で、答えの文字列を含む最初のチャンク。なければ None(その問いは使わない)
    bridge, gold = c9_tnorm(row["gold_titles"][1]), c9_norm(row["answer"])
    return next((c["chunk_id"] for c in contexts
                 if c9_tnorm(c["title"]) == bridge and gold and gold in c9_norm(c["title"] + c["text"])), None)


def c9_evidence_all(row, contexts):
    # 根拠の 2 つのチャンクが資料にそろっているか(src/gen_sft_data5.py の evidence_all と同じ判定)
    return all(any(c9_tnorm(c["title"]) == c9_tnorm(t) and any(c9_tnorm(v) and c9_tnorm(v) in c9_tnorm(c["text"]) for v in vals)
                   for c in contexts) for t, vals in row["evidence"])


RETRIEVED_PATH = os.path.join(RAW_DIR, "retrieved.jsonl")
retrieved = {}
if os.path.isfile(RETRIEVED_PATH):
    with open(RETRIEVED_PATH, encoding="utf-8") as f:
        for line in f:
            try:
                m = json.loads(line)
            except json.JSONDecodeError:
                continue          # 切断で途中まで書かれた行は捨てて、その質問は検索し直す
            retrieved[m["id"]] = m
    print("[gen-data15] 検索済み %d 問から続ける" % len(retrieved))

start = time.time()
n_new = 0
with open(RETRIEVED_PATH, "a", encoding="utf-8") as out:
    for row in GEN_ROWS:
        if row["id"] in retrieved:
            continue
        m = {"id": row["id"], "contexts": retrieve(row["question"])}
        out.write(json.dumps(m, ensure_ascii=False) + "\n")
        out.flush()
        retrieved[row["id"]] = m
        _BASE.pop(row["question"], None)   # 検索の途中結果はためない(メモリの節約)
        n_new += 1
        if n_new % 100 == 0:
            print("[gen-data15] %d / %d、%.0f 分" % (len(retrieved), len(GEN_ROWS), (time.time() - start) / 60))

kept, n_first_title, n_second_title = [], 0, 0
for r in GEN_ROWS:
    contexts = retrieved[r["id"]]["contexts"]
    assert len(contexts) <= CONTEXT_TOP_K, "資料の数が CONTEXT_TOP_K を超えている"
    titles = {c9_tnorm(c["title"]) for c in contexts}
    n_first_title += c9_tnorm(r["gold_titles"][0]) in titles
    n_second_title += c9_tnorm(r["gold_titles"][1]) in titles
    cid = c9_pick_chunk(r, contexts)
    if cid is not None:
        kept.append({"id": r["id"], "source": "concat", "question": r["question"], "answer": r["answer"],
                     "answers": r["answers"], "contexts": contexts, "chunk_id": cid,
                     "type": "concat", "evidence_all": c9_evidence_all(r, contexts)})
random.Random(GEN_SEED).shuffle(kept)
n_valid = max(1, int(len(kept) * VALID_FRAC))
concat_valid, concat_train = kept[:n_valid], kept[n_valid:]
first = sum(k["chunk_id"] == k["contexts"][0]["chunk_id"] for k in kept)
a_lens = sorted(len(k["answer"]) for k in kept) or [0]
print("[gen-data15] 新しくつないだ問い %d: 資料に問い 1 の記事がある %d / 問い 2 の記事がある %d"
      % (len(GEN_ROWS), n_first_title, n_second_title))
print("[gen-data15] 使う %d(根拠のチャンクが 2 つともそろう %d、正解の chunk が 1 位 %d、答えの長さの中央値 %d 文字)、使わない %d"
      % (len(kept), sum(1 for k in kept if k["evidence_all"]), first, a_lens[len(a_lens) // 2], len(GEN_ROWS) - len(kept)))
print("[gen-data15] 学習に足す %d、確認用に足す %d" % (len(concat_train), len(concat_valid)))


def c9_read_jsonl(path):
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


base_dir, out_dir = os.path.join(FT_DIR, BASE_NAME), os.path.join(FT_DIR, OUT_NAME)
splits = {"train": c9_read_jsonl(os.path.join(base_dir, "train.jsonl")) + concat_train,
          "valid": c9_read_jsonl(os.path.join(base_dir, "valid.jsonl")) + concat_valid}
random.Random(GEN_SEED).shuffle(splits["valid"])   # 学習の確認(先頭 100 件)に出どころが混ざるように
assert len({r["id"] for r in splits["train"] + splits["valid"]}) == len(splits["train"]) + len(splits["valid"]), "id が重複している"
os.makedirs(out_dir, exist_ok=True)
for name, rows_out in splits.items():
    with open(os.path.join(out_dir, name + ".jsonl"), "w", encoding="utf-8") as f:
        for r in rows_out:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
counts = {name: {s: sum(r["source"] == s for r in rows_out) for s in ("jemhopqa", "jsquad", "concat")}
          for name, rows_out in splits.items()}
print("[gen-data15] 保存した: %s(train %d %s / valid %d %s)"
      % (out_dir, len(splits["train"]), counts["train"], len(splits["valid"]), counts["valid"]))
print("[gen-data15] 完了(この実行での検索 %d 問、全体 %.0f 分)" % (n_new, (time.time() - start) / 60))
raise RuntimeError("[gen-data15] 完了。以降のセルを実行しないように、ここで止めている(正常)")

# ---- セル B ここまで ----

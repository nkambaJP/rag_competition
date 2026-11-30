# =====================================================================
# gen009 の学習データの作成(Google Colab の T4 で実行すること)
# ---------------------------------------------------------------------
# 目的:
#  2 段の質問の学習例を増やす。いまの学習データ(data_gen005)で、2 段の例は JEMHopQA の 626 件だけ、
#  そのうち根拠のチャンクが資料にそろうのは 142 件しかない。
#  使用可能データセットの cl-nagoya/auto-wiki-qa の 2 つの問いを、プログラムの規則だけでつないで 2 段の問いを作り、
#  run021 の検索で資料を付けて、data_gen005 / data_gen005h に足す。
#  学習は src/gen_sft_train.py で行う(DATA_DIR = FT_DIR + "/data_gen009h"、FT_RUN = "gen009h")。
#
# つなぎ方(規則だけ。問題文を人が書かない。モデルも使わない):
#  問い 1(記事 T1 から作られた問い。答え A1)と、問い 2(記事 T2 から作られた問い。答え A2)を、次の条件で組にする。
#   - A1 が T2 と同じ文字列(問い 1 の答えが、問い 2 の記事の名前)。T1 と T2 はどちらも配布チャンクにある記事
#   - 問い 1 の文が「〜は誰ですか」「〜は何ですか」「〜はどこですか」の形で終わる。その「〜」の部分(D)を取り出す
#     (D が助詞で終わるもの、D の中に別の問いかけがあるものは使わない)
#   - 問い 2 の文に T2 がちょうど 1 回出てくる
#  つないだ問い = 問い 2 の文の T2 を D に置き換えたもの。答えは A2。
#   例の形(公開 Q&A 2026/11/15 0:15 の質問文と同じ形):「Aの作者は誰?」と「Bの出身地は?」→「Aの作者の出身地は?」
#  足す文字はない(元の 2 つの問いの文字列を切ってつなぐだけ)。
#  根拠は 2 つ: T1 の記事のチャンクで T2 の名前を含むもの、T2 の記事のチャンクで A2 を含むもの。
#
# 使い方(gen_data5 に使った notebook のコピーから作る。提出には使わない):
#  1. [step1.1 config] を次のように変える。
#       RUN_ID = "gen_data9"
#       CONTEXT_TOP_K = 5
#     WORK_DIR = DRIVE_ROOT + "/LLM講座最終コンペ_gen" はそのまま。他は run021 の設定のまま。
#  2. [step1.3 storage] の直後にある「セル A」の中身を、下の「セル A」に置き換える。
#     セル A がないと、[step2.1 data] が本番の質問を gen のフォルダに取得してしまう。
#  3. [step5.1 pipeline] の retrieve() は src/retrieve_run021.py のまま(gen_data5 と同じ)。
#  4. [step5.1 pipeline] の直後にある「セル B」の中身を、下の「セル B」に置き換える。
#  5. [step0.1 setup-install] → セッション再起動 → [step1.1 config] を選んで「以降のセルを実行」。
#     セル B の最後でわざとエラーを出して止める(正常)。[step6.1 retrieval] 以降は実行しない。
#  6. [gen-data9] の行(件数だけ)を Claude Code に伝える。
#     出力ファイルにはチャンクの本文と正解が入るので、Claude Code に見せない・リポジトリにコピーしない。
#  7. すぐランタイムを削除する。
#  途中で切れたら同じ手順でやり直す。つないだ問いと検索結果は Drive に保存してあり、続きから再開する。
#
# 作るデータ:
#  - つないだ問い N_CONCAT 件(seed 固定。問い 1 の記事、問い 2 の記事は、それぞれ 1 回しか使わない)
#  - 資料: run021 の retrieve() の 5 件(本番で LLM に渡すものと同じ形・同じ並び)
#  - 正解の chunk_id: 5 件のうち、記事名が T2 で、A2 の文字列を含む最初のチャンク。なければその問いは使わない
#  - 各例に "evidence_all"(根拠の 2 つのチャンクが 5 件にそろっているか)を付ける(学習では使わない)
#  - 出力は 2 つ: data_gen009h = data_gen005h + つないだ問い(検証 v2 で比べる用)、
#                 data_gen009  = data_gen005  + つないだ問い(本番用のモデルを学習し直す用)。元のデータがあるほうだけ作る
#
# 入力と出力:
#  入力  FT_DIR/data_gen005h、FT_DIR/data_gen005(それぞれ train.jsonl、valid.jsonl)
#  出力  FT_DIR/data_gen009_raw/concat_rows.json(つないだ問い、再開用)、retrieved.jsonl(検索結果、再開用)
#        FT_DIR/data_gen009h、FT_DIR/data_gen009(train.jsonl、valid.jsonl)
#
# 規約との関係:
#  - auto-wiki-qa は「使用可能データセット一覧」に載っている。取得元 https://huggingface.co/datasets/cl-nagoya/auto-wiki-qa から直接取得する
#    (gen004 と同じ revision に固定)。
#  - 2 つの問いを規則でつなぐことは、公開 Q&A(2026/11/15 0:15 の質問への回答)で「規則的にデータを連結すること → 認められます」。
#    同じ回答で「連結したデータに関する問題を人手で作成すること → 認められません」。問題文は、元の問いの文字列を
#    プログラムが切ってつなぐだけで、人は書かない。選別も文字列の一致と長さだけで、人手も LLM も使わない。
#  - 本番の質問は使わない。セル A が WORK_DIR を確認し、つないだ問いで質問ファイルを先に作る。
#  - すべて Colab 上で行う。表示は件数だけ。
#  - HF の README には auto-wiki-qa(CC BY-SA 4.0)の帰属表示を入れる(gen004 と同じ)。
#
# 時間(見込み): 配布チャンクのタイトルの読み取り 数分、auto-wiki-qa の取得(約 0.9 GB)と組み合わせ 約 10 分、
#  検索 1,500 問で約 70 分(gen_data5 は 2,059 問で 90 分)。合計 約 1 時間半。
# =====================================================================

# ---- セル A ここから([step1.3 storage] の直後) ----

import json, os, random, re, time, unicodedata
import pyarrow.parquet as pq
from huggingface_hub import HfApi, hf_hub_download

assert WORK_DIR.endswith("/LLM講座最終コンペ_gen"), "WORK_DIR が想定と違う。ここで止める"
assert RUN_ID == "gen_data9", "RUN_ID を gen_data9 にする"
FT_DIR = DRIVE_ROOT + "/LLM講座最終コンペ_ft"
DATA_TAG = ""             # フォルダ名の末尾(2026/11/20 追加)。別の retrieve() で作り直すときに変える(run025 の検索なら "_r25")。"" なら元と同じ
RAW_DIR = FT_DIR + "/data_gen009_raw" + DATA_TAG  # つないだ問いと検索結果(再開用)
N_CONCAT = 1500           # つないだ問いの数(検索する数。使える例はこの一部)
AW_MIN_ANSWER_LEN = 2     # 問い 2 の答えの長さ(文字数)の下限と上限。gen004 と同じ
AW_MAX_ANSWER_LEN = 20
BRIDGE_MIN_LEN = 2        # 問い 2 の記事名(= 問い 1 の答え)の長さの下限
DESC_MIN_LEN = 6          # 問い 1 から取り出す部分 D の長さの下限と上限
DESC_MAX_LEN = 60
QUESTION_MAX_LEN = 150    # つないだ問いの長さの上限
GEN_SEED = 42
AUTOWIKI_REPO = "cl-nagoya/auto-wiki-qa"
AUTOWIKI_REVISION = "672dd0d496352282b4064e944a16e00315b796a8"   # gen004 のデータ作成で使った版

assert any(os.path.isfile(os.path.join(FT_DIR, d + DATA_TAG, "train.jsonl")) for d in ("data_gen005h", "data_gen005")), \
    "data_gen005h%s も data_gen005%s もない。先にそちらを作る" % (DATA_TAG, DATA_TAG)

# 問い 1 の終わりの形。「D は 誰 / 何 / どこ … ですか」の D を取り出す
_C9_TAIL = re.compile(r"^(.+?)(?:とは|は)(?:誰|だれ|何|なに|どこ|どれ|どちら)"
                      r"(?:という名前|と呼ばれていますか|と呼ばれますか|といいますか|と言いますか)?"
                      r"(?:なのでしょうか|なのですか|でしょうか|ですか|か)?[?？。\s]*$")
# D にこれらが入っていたら使わない(D の中に別の問いかけや文の切れ目がある)
_C9_ASK = ("何", "誰", "だれ", "どこ", "どの", "どれ", "どちら", "どんな", "いつ", "なぜ", "?", "？", "。")
# D がこれらで終わっていたら使わない(「〜では どこ」のように、D が名詞のかたまりになっていない)
_C9_BAD_END = ("で", "に", "と", "へ", "を", "が", "も", "の", "や", "から", "まで", "より")


def c9_tnorm(s):
    return unicodedata.normalize("NFKC", str(s)).replace(" ", "").replace("　", "").lower()


def c9_descriptor(query):
    m = _C9_TAIL.match(query.strip())
    if not m:
        return None
    d = m.group(1).strip()
    if not (DESC_MIN_LEN <= len(d) <= DESC_MAX_LEN) or any(w in d for w in _C9_ASK) or d.endswith(_C9_BAD_END):
        return None
    return d


os.makedirs(RAW_DIR, exist_ok=True)
start = time.time()
C9_ROWS_PATH = os.path.join(RAW_DIR, "concat_rows.json")
MIN_CONCAT = 200          # つないだ問いがこれより少なければ止める(保存もしない)
# DATA_TAG を付けて作り直すとき: 元の data_gen009_raw のつないだ問いをそのまま使う(同じ問いで、検索だけを替える)
C9_ROWS_SRC = os.path.join(FT_DIR, "data_gen009_raw", "concat_rows.json")
if DATA_TAG and not os.path.isfile(C9_ROWS_PATH) and os.path.isfile(C9_ROWS_SRC):
    with open(C9_ROWS_SRC, "rb") as f_src, open(C9_ROWS_PATH, "wb") as f_dst:
        f_dst.write(f_src.read())
    print("[gen-data9] つないだ問い: 元の data_gen009_raw のものを %s に写した" % RAW_DIR)
GEN_ROWS = []
if os.path.isfile(C9_ROWS_PATH):
    with open(C9_ROWS_PATH, encoding="utf-8") as f:
        GEN_ROWS = json.load(f)
    if len(GEN_ROWS) >= MIN_CONCAT:
        print("[gen-data9] つないだ問い: 保存済みの %d 問を使う" % len(GEN_ROWS))
    else:
        print("[gen-data9] 保存済みのつないだ問いが %d 問しかないので、作り直す" % len(GEN_ROWS))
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
    print("[gen-data9] 配布チャンクの記事 %d 件(%.0f 分)" % (len(corpus_titles), (time.time() - start) / 60))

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

    # 問い 2 の候補: 記事名が文にちょうど 1 回出てくる、答えが短い、答えが文や記事名に入っていない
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
    # 問い 1 の候補: 答えが別の記事の名前で、その記事に問い 2 の候補があり、文から D を取り出せる
    first, n_bridge, n_tail, endings = [], 0, 0, {}
    for idx, query, answer, title in rows:
        bridge = by_norm.get(c9_tnorm(answer))
        if bridge is None or bridge == title or bridge not in second:
            continue
        n_bridge += 1
        # 終わりの形(最後の「は」から後ろ。12 文字以内のものだけ数える。問いの中身は出さない)
        q_end = unicodedata.normalize("NFKC", query.strip())
        cut = q_end.rfind("は")
        end_key = q_end[cut:] if cut >= 0 and len(q_end) - cut <= 12 else "(その他)"
        endings[end_key] = endings.get(end_key, 0) + 1
        desc = c9_descriptor(query)
        if desc is None or c9_tnorm(bridge) in c9_tnorm(query):
            continue
        n_tail += 1
        first.append((idx, desc, title, bridge))
    rng = random.Random(GEN_SEED)
    rng.shuffle(first)
    GEN_ROWS, used_first, used_bridge = [], set(), set()
    for idx1, desc, title1, bridge in first:
        if len(GEN_ROWS) >= N_CONCAT:
            break
        if title1 in used_first or bridge in used_bridge or title1 in used_bridge or bridge in used_first:
            continue
        options = list(second[bridge])
        rng.shuffle(options)
        for idx2, query2, answer2 in options:
            question = query2.replace(bridge, desc)
            nq = c9_tnorm(question)
            if len(question) > QUESTION_MAX_LEN or c9_tnorm(bridge) in nq or c9_tnorm(answer2) in nq:
                continue
            GEN_ROWS.append({"id": "c%d_%d" % (idx1, idx2), "source": "concat", "type": "concat",
                             "question": question, "answer": answer2, "answers": [answer2],
                             "gold_titles": [title1, bridge], "evidence": [[title1, [bridge]], [bridge, [answer2]]]})
            used_first.add(title1)
            used_bridge.add(bridge)
            break
    if len(GEN_ROWS) >= MIN_CONCAT:
        with open(C9_ROWS_PATH, "w", encoding="utf-8") as f:
            json.dump(GEN_ROWS, f, ensure_ascii=False)
    q_lens = sorted(len(r["question"]) for r in GEN_ROWS) or [0]
    print("[gen-data9] auto-wiki-qa: 全 %d 問 → 配布チャンクの記事の問い %d → 問い 2 の候補がある記事 %d"
          % (n_total, len(rows), len(second)))
    print("[gen-data9] 問い 1: 答えが別の記事の名前 %d → 文の終わりの形が合う %d → つないだ問い %d(問いの長さ 中央値 %d / 最大 %d 文字、%.0f 分)"
          % (n_bridge, n_tail, len(GEN_ROWS), q_lens[len(q_lens) // 2], q_lens[-1], (time.time() - start) / 60))
    for end_key, n_end in sorted(endings.items(), key=lambda kv: -kv[1])[:25]:
        print("[gen-data9]   問い 1 の終わりの形 %5d 件: %s" % (n_end, end_key))

assert len(GEN_ROWS) >= MIN_CONCAT, "つないだ問いが少なすぎる(%d 問)。ここで止めて、[gen-data9] の行を Claude Code に伝える" % len(GEN_ROWS)
assert len({r["id"] for r in GEN_ROWS}) == len(GEN_ROWS), "質問の id が重複している"
# 質問ファイルを作る。[step4.1 dense-search] はこのファイルの質問だけを先にまとめて検索する。[step2.1 data] が本番の質問を取得するのも防ぐ
write_json(QUESTIONS_PATH, [{"q_id": r["id"], "question": r["question"]} for r in GEN_ROWS])
print("[gen-data9] 質問を保存した: %d 問(すべて、つないだ問い)" % len(GEN_ROWS))

# ---- セル A ここまで ----


# ---- セル B ここから([step5.1 pipeline] の直後) ----

import json, os, random, re, time, unicodedata

assert RERANKER_NAME == "bge" and sorted(RETRIEVERS) == ["bge", "bm25", "ruri"] and CONTEXT_TOP_K == 5, \
    "設定が想定と違う(RERANKER_NAME は bge、検索器 3 種類、CONTEXT_TOP_K は 5)。ここで止める"
assert globals().get("SELECT_PER_TITLE") == 2 and "_select_contexts" in globals() and "_AGENT_FINAL" not in globals(), \
    "[step5.1] の retrieve() が src/retrieve_run021.py / src/retrieve_run025.py のものになっていない。ここで止める"
# DATA_TAG と retrieve() の組み合わせを確かめる(2026/11/21。"" = run021 の検索、"_r25" = run025 の検索)
if DATA_TAG == "_r25":
    assert globals().get("SELECT_MENTION_TITLES") == 3 and globals().get("SELECT_MENTION_MODE") == "lead", \
        "DATA_TAG が _r25 なのに、[step5.1] の retrieve() が src/retrieve_run025.py のものになっていない。ここで止める"
else:
    assert "SELECT_MENTION_TITLES" not in globals(), \
        "DATA_TAG が空なのに、[step5.1] の retrieve() が src/retrieve_run021.py のものになっていない。ここで止める"
VALID_FRAC = 0.05         # つないだ問いのうち、確認用に分ける割合
MAX_CONCAT_TRAIN = None   # 学習に足すつないだ問いの数の上限(None = 使える例をすべて足す)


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
    print("[gen-data9] 検索済み %d 問から続ける" % len(retrieved))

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
            print("[gen-data9] %d / %d、%.0f 分" % (len(retrieved), len(GEN_ROWS), (time.time() - start) / 60))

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
if MAX_CONCAT_TRAIN is not None:
    concat_train = concat_train[:MAX_CONCAT_TRAIN]
first = sum(k["chunk_id"] == k["contexts"][0]["chunk_id"] for k in kept)
a_lens = sorted(len(k["answer"]) for k in kept) or [0]
print("[gen-data9] つないだ問い %d: 資料に問い 1 の記事がある %d / 問い 2 の記事がある %d"
      % (len(GEN_ROWS), n_first_title, n_second_title))
print("[gen-data9] 使う %d(根拠のチャンクが 2 つともそろう %d、正解の chunk が 1 位 %d、答えの長さの中央値 %d 文字)、使わない %d"
      % (len(kept), sum(1 for k in kept if k["evidence_all"]), first, a_lens[len(a_lens) // 2], len(GEN_ROWS) - len(kept)))
print("[gen-data9] 学習に足す %d、確認用に足す %d(MAX_CONCAT_TRAIN = %s)" % (len(concat_train), len(concat_valid), MAX_CONCAT_TRAIN))


def c9_read_jsonl(path):
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


n_out = 0
for base_name, out_name in (("data_gen005h" + DATA_TAG, "data_gen009h" + DATA_TAG), ("data_gen005" + DATA_TAG, "data_gen009" + DATA_TAG)):
    base_dir, out_dir = os.path.join(FT_DIR, base_name), os.path.join(FT_DIR, out_name)
    if not os.path.isfile(os.path.join(base_dir, "train.jsonl")):
        print("[gen-data9] %s がないので、%s は作らない" % (base_name, out_name))
        continue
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
    print("[gen-data9] 保存した: %s(train %d %s / valid %d %s)"
          % (out_dir, len(splits["train"]), counts["train"], len(splits["valid"]), counts["valid"]))
    n_out += 1
assert n_out > 0, "出力を 1 つも作れなかった"
print("[gen-data9] 完了(この実行での検索 %d 問、全体 %.0f 分)" % (n_new, (time.time() - start) / 60))
raise RuntimeError("[gen-data9] 完了。以降のセルを実行しないように、ここで止めている(正常)")

# ---- セル B ここまで ----

# =====================================================================
# 記事名を書く役(nav001)を使う retrieve()、4 つ目の版(run045 から。rag_baseline.ipynb の [step5.1 pipeline] に貼り付ける。実行は Google Colab)
# ---------------------------------------------------------------------
# 使い方:
#  1. [step1.1 config] の RERANKER_CONFIGS に、ft005 の設定を足す(名前は "bge_ft005"。docs/next_run.md の手順のとおり。
#     kind / max_length / batch_size は "bge" と同じ値にする。違うと、このセルが始めに止まる)。RERANKER_NAME は "bge" のまま。
#  2. run043 の notebook の [step5.1 pipeline] で、src/retrieve_nav2.py を貼った部分(その「ここから」の行から「ここまで」の行まで)を、
#     下の「ここから」〜「ここまで」に置き換える。書き換えるところはない(run045 の値にしてある: NAV_FT = True、NAV_ALT = False)。
#  同じセルの SEARCHERS / rrf / FUSIONS / fuse はそのまま残す。[step1.1 config] のほかの値は run043 のまま(CONTEXT_TOP_K = 5)。
#
# src/retrieve_nav3.py からの変更点(nav-lab10 で、手元の問い 555 問で数えて選んだ「RS」。2026/11/25):
#  a. 記事の中のチャンクの並べ方(NAV_FT = True): 書かれた記事(と 2 つ目の候補の記事)から入れるチャンクを選ぶとき、
#     記事のチャンクを「配布の bge の点 + ft005 の点」の高い順に並べる(これまでは配布の bge の点だけ)。
#     ft005 は、bge-reranker-v2-m3 を「元の質問 → 次に調べる記事の中の、答えのあるチャンク」が上に来るように追加学習したもの
#     (src/reranker_ft005_data.py、src/reranker_ft_train.py)。
#     変わるのは、記事の中でどのチャンクを取るか(NAV_LAYOUT などの B の枠)だけ。1 回目の検索のリランク、記事の選び方、
#     取る件数、最終の資料の並べ方(配布の bge の点の高い順)は変えていない。
#  b. ft005 は、全問の処理の始め(LLM より前)に読み込み、全問の最終の資料を作り終えたら解放する([step7.2] の vLLM より前)。
#     記事名の生成のあとは RAM の空きが小さいので、先に読み込む(nav-lab10 と同じ順番)。
#  c. NAV_ALT の既定値を False にした(run045 は 2 つ目の候補を使わない。検索の段階の生成は 1 問につき 1 回)。
#     NAV_ALT = True にすると、nav-lab10 の「RS+MB」になる(公開 Q&A の 11/23 17:20 の質問への回答が出るまで、提出に使わない)。
#  NAV_FT = False、NAV_ALT = True のとき、src/retrieve_nav3.py とまったく同じ結果を返す。
#  NAV_FT = False、NAV_ALT = False のとき、run043(src/retrieve_nav2.py、NAV_QTITLE = True)と同じ結果を返す。
#
# 規約との関係(a〜c について。ほかは下の説明のとおり):
#  - ft005 は、使用可能モデルの bge-reranker-v2-m3 を本人が Colab で追加学習し、HF にアップロードしたもの。
#    RERANKER_CONFIGS への追加は [step1.1 config] の許可事項で、model・revision を自分のリポジトリにしてよい(公開 Q&A 11/25 15:34。strategy.md 9.12)。
#  - 検索の中でリランカーを 2 つ使う(1 回目の検索は配布の bge、記事の中の並べ方は bge + ft005)。[step5.1] の retrieve() の中身の変更で、
#    戻り値の形式は変えていない。[step4.2 reranker] のセルは編集しない(そのセルの Reranker クラスを使うだけ)。
#  - 本番の実行では、質問に由来する数を表示しない。
#
# 時間(見込み): run043 は全体で 52 分。ft005 の読み込み 1〜2 分、記事の中のチャンクに ft005 の点を付けるのに 3〜5 分。全体で 60 分ほど。
#
# 以下は src/retrieve_nav3.py の説明(そのまま。使い方の部分を除く)。
# src/retrieve_nav2.py(run043。NAV_QTITLE = True)からの変更点(nav-lab8 で、手元の問い 555 問で数えて選んだ「M:B」。2026/11/25):
#  a. 2 つ目の候補(NAV_ALT = True): 書く役に、これまでの貪欲法の名前(1 つ目)に加えて、ビーム探索(幅 NAV_ALT_BEAMS)で候補を書かせる。
#     候補(点の高い順)のうち、題名に当たり、1 つ目の題名と違い、書かれた記事を使う条件(順位の上位 SELECT_MENTION_SKIP 件の資料の記事でない、
#     名前が質問文に出てこない)を満たす最初のものを「2 つ目の候補」にする。
#     ビーム探索は、2 つ目の候補で結果が変わりうる問い(1 つ目の名前が題名に当たらない問いと、1 つ目の記事を使う問い)だけで行う。
#  b. 1 つ目の名前が題名に当たらないとき(NAV_ALT_FALLBACK = True): 2 つ目の候補を「書かれた記事」として使う(選び方は run043 と同じ)。
#  c. 1 つ目の記事を使うとき: 2 つ目の候補の記事から、NAV_ALT_LAYOUT(B = 元の質問でのリランクの順位の最上位)の 1 件を入れる。資料は 5 件のまま。
#     B の道: 書かれた記事 NAV_LAYOUT(LBB の 3 件)+ 2 つ目の候補の記事 1 件 + 順位の上から 1 件。
#             run043 で「1 位の資料に題名が出てくる記事」から取っていた 1 件(その記事がなければ、順位から入る 2 件のうち 1 件)と入れ替わる。
#     A の道: 質問文に出てくる記事 2 つから 1 件ずつ + 書かれた記事 LB + 2 つ目の候補の記事 1 件。run043 で順位から入っていた 1 件と入れ替わる
#             (2 つ目の候補が質問文に出てくる記事と同じなら、入れない)。
#  d. メモリ(NAV_FREE_BM25 = True): 全問の 1 回目の検索が済んだら、BM25 の索引の配列を解放する。このあと BM25 は使わない
#     (retrieve() は覚えておいた結果を返すだけ。[step7.2] も vLLM の前に bm25 = None にしている)。検索の結果は変わらない。
#     理由: nav-lab8 で、記事名の生成 1 回ごとに RAM が約 3.7 MB 増え、LLM を解放しても戻らないと分かった(原因は分かっていない)。
#     生成の回数が増えるので、空きを作っておく(nav-lab8 では、解放で RAM が 3.3 GB 空いた)。
#     解放したあとにこのセルを実行し直すと止まる。そのときは [step3.1 bm25] から実行し直す。
#  NAV_ALT = False、NAV_FREE_BM25 = False のとき、src/retrieve_nav2.py(NAV_QTITLE = True)とまったく同じ結果を返す。
#  ほか(候補を集めてリランクするところ、記事名を書かせるプロンプト、題名への当て方、1 つ目の名前の生成)は変えていない。
#
# 規約との関係(a〜d について。ほかは下の説明のとおり):
#  - 候補を複数書かせるのは検索の段階(記事を選ぶだけ。書かれた名前を generation_inputs の question と contexts の本文には入れない)。
#    [step5.1] で認められているマルチクエリの範囲とみる(Claude Code の読み)。回答の生成は [step8.1] の 1 回だけで、変えていない。
#  - BM25 の索引の解放は、検索のコードの中でのメモリの片づけで、検索の結果も戻り値の形式も変えない。[step3.1 bm25] のセルは編集しない。
#  - 本番の実行では、質問に由来する数(2 つ目の候補がある問いの数など)を表示しない。
#
# 時間(見込み): run043 は全体で 52 分。ビーム探索は 1 問 1.6 秒(nav-lab8)で、全体の 6 割ほどの問いで行うので +5 分ほど。
#  2 つ目の候補の記事のリランクで +1〜2 分。全体で 60 分ほどの見込み。
#
# 以下は src/retrieve_nav2.py の説明(そのまま。使い方の部分を除く)。
#  NAV_MODEL / NAV_REVISION は本番の値(HF のリポジトリ名と commit の番号)にしてある。手元の物差しでは Drive のパスと None に書き換える。
#  MULTIHOP_*、SELECT_*、NAV_* の値は retrieval_config.json に保存されないので、experiments/log.md に手で書く。
#
# src/retrieve_nav.py(run041)から src/retrieve_nav2.py への変更点(nav-lab2 で、手元の問い 555 問で数えて選んだ。2026/11/23):
#  a. NAV_LAYOUT: B の道で、書かれた記事から取るチャンク。run041 は "LB"(先頭 + 順位の最上位の 2 件)。
#     "LBB" にすると 3 件(先頭 + 順位の上位 2 件)。2 つ目の記事(run033 の規則で選ぶ)からは、これまでどおり先頭の 1 件。
#     残りの枠(順位の上から)は 2 件 → 1 件になる。
#  b. NAV_QTITLE: True にすると、A の道(質問文に題名が 2 つ以上出てくる問い)でも書かれた記事を使う。
#     質問文に出てくる記事 2 つから NAV_QTITLE_PER_TITLE 件ずつ + 書かれた記事から NAV_QTITLE_LAYOUT + 残りを順位の上から。
#     書かれた記事を使う条件は B の道と同じ(題名に当たる、順位の上位 SELECT_MENTION_SKIP 件の記事ではない、名前が質問文に出てこない)。
#     False なら、A の道は run033 と同じ(2 つの記事から 2 件ずつ + 1 件)。
#  NAV_LAYOUT = "LB"、NAV_QTITLE = False のとき、src/retrieve_nav.py(run041)とまったく同じ結果を返す。
#  ほか(候補を集めてリランクするところ、記事名を書かせるプロンプト、題名への当て方)は変えていない。
#
# 以下は src/retrieve_nav.py の説明(そのまま)。
# run033(src/retrieve_run033.py)からの変更点(B の道だけ。候補を集めてリランクするところと、A の道は同じ):
#  1. 検索の段階で、追加学習した Qwen3.5-0.8B(nav001)に、質問と元の質問でのリランクの上位 NAV_READ_K 件を読ませ、
#     「次に調べる記事の名前」を 1 つ書かせる。
#  2. 書かれた名前が配布チャンクの記事の題名に当たれば(空白・大文字小文字・末尾の括弧の違いはならす)、
#     B の道で選ぶ記事の 1 つ目をその記事にする。2 つ目は、run033 の規則(1 位の資料の本文に題名が出てくる別の記事)で選んだもの。
#     選ぶ記事の数(2 つまで)と入れるチャンクの数(LB-L の最大 3 件)は run033 と同じ。
#  3. 書かれた記事から入れるチャンク(先頭と、順位の最上位)は、その記事のチャンクを配布チャンクからすべて読み
#     (NAV_ARTICLE_MAX 件まで)、元の質問でリランクして決める。run033 は候補に入っていたチャンクからしか選べなかった。
#  次のときは run033 とまったく同じ結果を返す: A の道の問い(NAV_QTITLE = False のとき)、名前が題名に当たらない、その記事が順位の上位
#  SELECT_MENTION_SKIP 件の資料の記事である、名前が質問文に出てくる、NAV_ENABLED = False。
#
# 処理の順番(LLM を先に使い終えるため、このセルの中で全問を先に処理する。src/retrieve_agent.py と同じ):
#  (0) 配布チャンクの題名の索引を作る → (1) LLM を読み込み、短い文で生成を 1 回試す → (2) 全問の 1 回目の検索・リランク
#  → (3) 全問の記事名を生成し、LLM を解放 → (4) 全問の最終の資料を作って覚えておく。retrieve() は覚えておいた結果を返す。
#
# 規約との関係(公開 Q&A、strategy.md 9.1、9.9):
#  - 検索部分で Qwen3.5-0.8B を起動して解放するのは可(11/02、11/03、11/05)。検索で得たチャンクと質問を LLM に入力し、
#    次に検索する語を生成させて再検索するのも可(11/09)。追加学習した派生モデルに次に調べる語を作らせてよく、
#    検索用と回答用で別の派生モデルを使ってよい(同時に立ち上げず、順に読み込む。11/15)。使ったモデルはすべて提出対象(nav001 も HF に上げる)。
#  - LLM の出力は記事を選ぶことにだけ使い、generation_inputs の question と contexts の本文には入れない。
#    資料として返すのは配布チャンクそのもの(本文は変えない)。戻り値の形式 [{"chunk_id", "title", "text"}, ...] は配布版と同じ。
#  - 記事名を書かせるプロンプトに、質問と望ましい出力の例は入れていない。回答の生成は [step8.1] の 1 回だけ。
#  - 本番の実行では、質問に由来する数(題名に当たった問いの数など)を表示しない。表示は RUN_ID が "proxy" か "nav" で始まるときだけ。
#
# 時間(実測): run041 は全体で 50 分(run034 系は 38〜45 分)。nav-lab2(555 問、T4)では、LLM の読み込み 46 秒、
#  記事名の生成 1 問 約 0.7 秒、最終の資料 1 問 約 0.26 秒。NAV_LAYOUT と NAV_QTITLE を変えても、時間はほとんど変わらない。
# =====================================================================

# ---- ここから ----

import json, os, re, time, unicodedata

# 複数段検索の設定(run009a のまま)
MULTIHOP_SEEDS = 2        # 1 回目のリランク上位から、2 回目の検索の手がかりにする記事の数
MULTIHOP_HOP_K = 20       # 手がかり 1 件あたり、2 回目の BM25 から足す候補の数

# 上位 CONTEXT_TOP_K 件の選び方(run033 と同じ値)
SELECT_QTITLE = True      # A: 題名が質問文に出てくる記事から先に入れる
SELECT_QTITLE_MIN = 2     # A を使うのは、そういう記事がこの数以上あるとき
SELECT_QTITLE_TITLES = 2  # A で使う記事の数の上限
SELECT_MENTION = True     # B: 1 位の資料の本文に題名が出てくる別の記事から入れる
SELECT_MENTION_SKIP = 2   # B: 順位の上位この件数の資料の記事は「別の記事」に数えない
SELECT_PER_TITLE = 2      # A で、1 つの記事から入れるチャンクの数
SELECT_MENTION_TITLES = 2    # B: 選ぶ記事の数の上限
SELECT_MENTION_LAYOUT = ["LB", "L"]   # B: 選んだ記事ごとに取るチャンク。"L" = 記事の先頭のチャンク、"B" = 順位の最上位のチャンク
assert len(SELECT_MENTION_LAYOUT) >= SELECT_MENTION_TITLES and all(set(code) <= {"L", "B"} and code for code in SELECT_MENTION_LAYOUT), \
    "SELECT_MENTION_LAYOUT は、L と B だけの文字列を SELECT_MENTION_TITLES 個以上"
SELECT_TITLE_MIN_CHARS = 2   # 照合に使う題名の最小の文字数

# 記事名を書く役の設定(nav001 の値)
NAV_ENABLED = True        # False にすると、LLM を読み込まず、run033 とまったく同じ結果を返す
NAV_MODEL = "Ch1c4g0/qwen3.5-0.8b-llmcourse2026-nav001"   # 本番の値(HF のリポジトリ名)。手元の物差しでは "/content/drive/MyDrive/LLM講座最終コンペ_ft/nav001"
NAV_REVISION = "42ef74232245fccbfc92e58072f38e7bd75656b0"   # 本番の値(HF の commit の番号)。Drive のパスのときは None
NAV_READ_K = 3            # LLM に読ませる資料の数(元の質問でのリランクの上位)。学習の TITLE_READ_K と同じにする
NAV_MAX_NEW_TOKENS = 32   # 記事名の最大トークン数。学習の MAX_NEW_TOKENS と同じ
NAV_ARTICLE_MAX = 300     # 書かれた記事から読むチャンクの数の上限(chunk_id の小さい順)
NAV_LAYOUT = "LBB"        # B の道で、書かれた記事から取るチャンク(L = 先頭、B = 順位の最上位)。run041 は "LB"。run042 から "LBB"
NAV_QTITLE = True         # True: A の道(質問文に題名が 2 つ以上)でも書かれた記事を使う(run043 から)。False: A の道は run033 と同じ(run041、run042)
NAV_QTITLE_PER_TITLE = 1  # NAV_QTITLE = True のとき、質問文に出てくる記事 1 つから入れるチャンクの数
NAV_QTITLE_LAYOUT = "LB"  # NAV_QTITLE = True のとき、書かれた記事から取るチャンク
assert all(code and set(code) <= {"L", "B"} for code in (NAV_LAYOUT, NAV_QTITLE_LAYOUT)), "NAV_LAYOUT / NAV_QTITLE_LAYOUT は、L と B だけの文字列"

# 2 つ目の候補の設定(run044。nav-lab8 の選び方「M:B」)
NAV_ALT = False           # run045 は False(2 つ目の候補を使わない)。True: ビーム探索で候補を書かせ、2 つ目の候補の記事も使う(src/retrieve_nav3.py と同じ)
NAV_ALT_BEAMS = 4         # ビーム探索の幅(候補の数)
NAV_ALT_LAYOUT = "B"      # 1 つ目の記事を使うとき、2 つ目の候補の記事から取るチャンク(1 件。L = 先頭、B = 順位の最上位)
NAV_ALT_FALLBACK = True   # True: 1 つ目の名前が題名に当たらないとき、2 つ目の候補を「書かれた記事」として使う
NAV_FREE_BM25 = True      # True: 全問の 1 回目の検索が済んだら、BM25 の索引の配列を解放する(このあとは使わない。結果は変わらない)
assert NAV_ALT_LAYOUT in ("L", "B") and NAV_ALT_BEAMS >= 2, "NAV_ALT_LAYOUT は L か B の 1 文字、NAV_ALT_BEAMS は 2 以上"

# 記事の中のチャンクの並べ方(run045。nav-lab10 の選び方「RS」)
NAV_FT = True             # True: 書かれた記事(と 2 つ目の候補の記事)の中のチャンクを「配布の bge の点 + ft005 の点」の高い順に並べる。False: 配布の bge の点だけ
NAV_FT_NAME = "bge_ft005" # [step1.1 config] の RERANKER_CONFIGS に足した ft005 の設定の名前
if NAV_FT and NAV_ENABLED and RERANKER is not None:
    assert NAV_FT_NAME in RERANKER_CONFIGS, "[step1.1 config] の RERANKER_CONFIGS に %r がない。ft005 の設定を足して [step1.1 config] から実行し直す" % NAV_FT_NAME
    assert all(RERANKER_CONFIGS[NAV_FT_NAME][k] == RERANKER[k] for k in ("kind", "max_length", "batch_size")), \
        "RERANKER_CONFIGS[%r] の kind / max_length / batch_size が、いまのリランカー(%s)と違う。同じ値にする" % (NAV_FT_NAME, RERANKER_NAME)
    assert RERANKER_CONFIGS[NAV_FT_NAME]["model"] != RERANKER["model"], "RERANKER_CONFIGS[%r] の model が配布のリランカーのままになっている" % NAV_FT_NAME

_BASE = {}                # 質問文 → (run009a の順位で並べた候補, リランクスコア)
_LEAD_ID = {}             # 題名 → その記事の先頭のチャンクの chunk_id(最小のもの)
_TITLE_IDS = {}           # 題名 → その記事のチャンクの chunk_id(すべて)
_KEY_TITLES = {}          # 照合用の形(末尾の括弧を除く)→ 題名のリスト
_NAV_RAW = {}             # 質問文 → LLM が書いた記事名(整えたあと。書けなければ "")
_NAV_TITLE = {}           # 質問文 → 題名に当たった記事(当たらなければ None)
_NAV_ALT = {}             # 質問文 → 2 つ目の候補の題名(なければ None)
_NAV_FINAL = {}           # 質問文 → (最終の資料, 書かれた記事を使ったか)
_NAV_FT = None            # ft005 のリランカー(nav_prepare が全問を処理している間だけ読み込んでいる)
_NAV_VERBOSE = RUN_ID.startswith("proxy") or RUN_ID.startswith("nav")


def _sel_norm(s):
    return unicodedata.normalize("NFKC", str(s)).replace(" ", "").replace("　", "").lower()


def _sel_title_key(title):
    # 題名の照合用。末尾の括弧(曖昧さ回避)は除く
    return re.sub(r"\([^()]*\)$", "", _sel_norm(title))


def _build_title_index():
    # 配布チャンクを 1 回読み通し、記事ごとに chunk_id を覚える(質問は使わない)
    t0 = time.time()
    for name in CHUNK_FILES:
        with open(os.path.join(CHUNKS_DIR, name), encoding="utf-8") as f:
            for line in f:
                if not line.strip():
                    continue
                c = json.loads(line)
                _TITLE_IDS.setdefault(c["title"], []).append(int(c["chunk_id"]))
    for title, ids in _TITLE_IDS.items():
        ids.sort()
        _LEAD_ID[title] = ids[0]
        _KEY_TITLES.setdefault(_sel_title_key(title), []).append(title)
    for titles in _KEY_TITLES.values():
        titles.sort()
    # chunk_id で読み直したチャンクが同じ記事のものかを、先頭の 200 記事で確かめる
    for title in sorted(_LEAD_ID)[:200]:
        got = get_chunks([_LEAD_ID[title]])[0]
        assert got["title"] == title and int(got["chunk_id"]) == _LEAD_ID[title], "chunk_id と get_chunks() の対応が想定と違う"
    print("[retrieve] 配布チャンクの記事 %d 件の、チャンクの番号を集めた(%.0f s)" % (len(_LEAD_ID), time.time() - t0))


if not _TITLE_IDS:
    _build_title_index()


def _rerank_scores(query, contexts):
    if not contexts:
        return []
    return list(reranker.score(query, [c["title"] + "\n" + c["text"] for c in contexts]))


def _sel_fill(selected, ordered, k):
    # selected を先頭に、足りない分を順位の上から埋める
    out, ids = [], set()
    for c in list(selected) + list(ordered):
        if len(out) >= k:
            break
        if c["chunk_id"] in ids:
            continue
        out.append(c)
        ids.add(c["chunk_id"])
    return out


def _sel_qtitles(query, ordered):
    # 候補の記事のうち、題名が質問文に出てくるもの(順位の高い順)。他の題名に含まれる短い題名は除く
    nq = _sel_norm(query)
    found, seen = [], set()
    for c in ordered:
        if c["title"] in seen:
            continue
        seen.add(c["title"])
        key = _sel_title_key(c["title"])
        if len(key) >= SELECT_TITLE_MIN_CHARS and key in nq:
            found.append((c["title"], key))
    return [t for t, key in found if not any(key != other and key in other for _, other in found)]


def _sel_mention_titles(query, ordered):
    # 1 位の資料の本文に題名が出てくる、別の記事(順位の高い順に SELECT_MENTION_TITLES 記事まで)。
    # 質問文に出てくる題名と、上位 SELECT_MENTION_SKIP 件の記事は除く
    nq = _sel_norm(query)
    src = _sel_norm(ordered[0]["text"])
    seen = {c["title"] for c in ordered[:SELECT_MENTION_SKIP]}
    out = []
    for c in ordered:
        if len(out) >= SELECT_MENTION_TITLES:
            break
        if c["title"] in seen:
            continue
        seen.add(c["title"])
        key = _sel_title_key(c["title"])
        if len(key) >= SELECT_TITLE_MIN_CHARS and key in src and key not in nq:
            out.append(c["title"])
    return out


def _sel_lead(title, pool):
    # 記事の先頭のチャンク(候補の中に同じチャンクがあれば、候補のほうを返す)
    lead_id = _LEAD_ID.get(title)
    if lead_id is None:
        return []
    for c in pool:
        if int(c["chunk_id"]) == lead_id:
            return [c]
    return get_chunks([lead_id])


def _sel_layout_chunks(ordered, title, code):
    # 記事 title から、code の文字の順に 1 件ずつ取る(L = 先頭のチャンク、B = 順位の最上位。取ったものは重ねて取らない)。run033 と同じ
    pool = [c for c in ordered if c["title"] == title]   # 順位の高い順
    out, ids = [], set()
    for ch in code:
        cand = (_sel_lead(title, pool) if ch == "L" else []) + pool
        for c in cand:
            if c["chunk_id"] not in ids:
                out.append(c)
                ids.add(c["chunk_id"])
                break
    return out


def _nav_article_pool(query, score, title):
    # 記事 title のチャンクを配布チャンクから読み、元の質問でのリランクの点の高い順に並べて返す。
    # 候補にあったチャンクの点は score のものを使い、なかったチャンクだけリランクする。戻り値: (並べたチャンク, 新しく付けた配布の bge の点)
    # NAV_FT = True のときは「配布の bge の点 + ft005 の点」の高い順に並べる(戻り値の点は配布の bge のものだけ。最終の資料の並べ方には ft005 を使わない)
    ids = _TITLE_IDS.get(title, [])[:NAV_ARTICLE_MAX]
    chunks = get_chunks(ids) if ids else []
    chunks = [c for c in chunks if c["title"] == title]
    unknown = [c for c in chunks if c["chunk_id"] not in score]
    added = {c["chunk_id"]: s for c, s in zip(unknown, _rerank_scores(query, unknown))}
    point = lambda c: score[c["chunk_id"]] if c["chunk_id"] in score else added[c["chunk_id"]]
    chunks = sorted(chunks, key=lambda c: (-point(c), c["chunk_id"]))
    if NAV_FT and chunks:
        # 配布の bge の点の高い順に並べたものに ft005 の点を付け、2 つの点の和の高い順に並べ直す(nav-lab10 の l10_ordered_pool の "sum" と同じ順番・同じ式)
        assert _NAV_FT is not None, "ft005 を読み込んでいない(nav_prepare が処理していない質問で呼ばれた)。ここで止める"
        ft = dict(zip([c["chunk_id"] for c in chunks], _NAV_FT.score(query, [c["title"] + "\n" + c["text"] for c in chunks])))
        chunks = sorted(chunks, key=lambda c: (-(ft[c["chunk_id"]] + point(c)), c["chunk_id"]))
    return chunks, added


def _nav_layout_chunks(pool, title, code):
    # _sel_layout_chunks と同じ取り方。pool は記事のチャンクすべて(点の高い順)
    out, ids = [], set()
    for ch in code:
        cand = (_sel_lead(title, pool) if ch == "L" else []) + pool
        for c in cand:
            if c["chunk_id"] not in ids:
                out.append(c)
                ids.add(c["chunk_id"])
                break
    return out


def _nav_usable(query, ordered, title):
    # 書かれた記事を使う条件(題名に当たる、順位の上位 SELECT_MENTION_SKIP 件の資料の記事でない、名前が質問文に出てこない)。
    # src/retrieve_nav2.py の use_nav と同じ式
    return (title is not None and title in _TITLE_IDS
            and title not in {c["title"] for c in ordered[:SELECT_MENTION_SKIP]}
            and _sel_title_key(title) not in _sel_norm(query))


def _select_contexts(query, ordered, k, score=None, nav_title=None, alt=None):
    # 順位で並んだ候補 ordered から k 件を選ぶ(並べ替えは呼び出し側で行う)。
    # 戻り値: (選んだ資料, 新しく付けた点, 書かれた記事を使ったか)。nav_title が None で alt も None なら run033 と同じ選び方。
    # alt は 2 つ目の候補(nav_prepare が、使える条件を満たすものだけを入れる)。alt が None なら src/retrieve_nav2.py と同じ
    if not ordered or k <= 1:
        return ordered[:k], {}, False
    if not NAV_ALT or score is None:
        alt = None
    elif nav_title is None and alt is not None:
        # 1 つ目の名前が題名に当たらない: 2 つ目の候補を「書かれた記事」として使う(nav-lab8 の F)
        nav_title, alt = (alt if NAV_ALT_FALLBACK else None), None
    qtitles = _sel_qtitles(query, ordered) if SELECT_QTITLE else []
    use_nav = score is not None and _nav_usable(query, ordered, nav_title)
    if not use_nav or alt == nav_title or not _nav_usable(query, ordered, alt):
        alt = None
    if len(qtitles) >= SELECT_QTITLE_MIN:
        use = qtitles[:SELECT_QTITLE_TITLES]
        if NAV_QTITLE and use_nav and nav_title not in use:
            # A の道でも書かれた記事を使う(nav-lab2 の選び方「A」と同じ)
            first = []
            for title in use:
                first += [c for c in ordered if c["title"] == title][:NAV_QTITLE_PER_TITLE]
            pool, added = _nav_article_pool(query, score, nav_title)
            first += _nav_layout_chunks(pool, nav_title, NAV_QTITLE_LAYOUT)
            if alt is not None and alt not in use:
                # 2 つ目の候補の記事から 1 件(順位から入る 1 枠と入れ替わる)
                pool, more = _nav_article_pool(query, score, alt)
                first += _nav_layout_chunks(pool, alt, NAV_ALT_LAYOUT)
                added.update(more)
            return _sel_fill(first[:k], ordered, k), added, True
        first = []
        for title in use:
            first += [c for c in ordered if c["title"] == title][:SELECT_PER_TITLE]
        return _sel_fill(first[:k - 1] if len(first) >= k else first, ordered, k), {}, False
    titles = _sel_mention_titles(query, ordered) if SELECT_MENTION else []
    if use_nav and alt is not None:
        titles = [nav_title, alt]   # 2 つ目の候補の記事が、「1 位の資料に題名が出てくる記事」の枠に入る
    elif use_nav:
        titles = ([nav_title] + [t for t in titles if t != nav_title])[:SELECT_MENTION_TITLES]
    if not titles:
        return ordered[:k], {}, False
    codes = list(SELECT_MENTION_LAYOUT[:len(titles)])
    if len(titles) == 1 and len(codes[0]) == 1:
        codes[0] = codes[0] + "B"
    if use_nav:
        codes[0] = NAV_LAYOUT   # 書かれた記事(titles の 1 つ目)から取るチャンク
    if use_nav and alt is not None:
        codes = [NAV_LAYOUT, NAV_ALT_LAYOUT]
    picks, added = [], {}
    for title, code in zip(titles, codes):
        if use_nav and title in (nav_title, alt):
            pool, more = _nav_article_pool(query, score, title)
            added.update(more)
            picks += _nav_layout_chunks(pool, title, code)
        else:
            picks += _sel_layout_chunks(ordered, title, code)
    picks = picks[:k - 1]
    keep = [c for c in ordered if c["title"] not in titles][:k - len(picks)]
    return _sel_fill(keep + picks, ordered, k), added, use_nav


def _base_rank(query):
    # run009a(src/retrieve_multihop.py、MULTIHOP_RESERVED = 0)と同じ処理。候補を元の質問のリランクスコアで並べる
    if query in _BASE:
        return _BASE[query]
    fused = fuse({name: SEARCHERS[name](query) for name in RETRIEVERS})
    first = get_chunks(fused[:RERANK_CANDIDATES])
    if not first:
        _BASE[query] = ([], {})
        return _BASE[query]
    score = {c["chunk_id"]: s for c, s in zip(first, _rerank_scores(query, first))}
    pool = {c["chunk_id"]: c for c in first}
    ranked = sorted(first, key=lambda c: (-score[c["chunk_id"]], c["chunk_id"]))
    seeds, seed_titles = [], set()
    for c in ranked:
        if len(seeds) >= MULTIHOP_SEEDS:
            break
        if c["title"] not in seed_titles:
            seeds.append(c)
            seed_titles.add(c["title"])
    hop = []
    for seed in seeds:
        hits = [cid for cid, _ in bm25.search(query + "\n" + seed["title"] + "\n" + seed["text"]) if cid not in pool]
        added = 0
        for c in get_chunks(hits):
            if added >= MULTIHOP_HOP_K:
                break
            if c["title"] in seed_titles or c["chunk_id"] in pool:
                continue
            pool[c["chunk_id"]] = c
            hop.append(c)
            added += 1
    score.update({c["chunk_id"]: s for c, s in zip(hop, _rerank_scores(query, hop))})
    ordered = sorted(pool.values(), key=lambda c: (-score[c["chunk_id"]], c["chunk_id"]))
    _BASE[query] = (ordered, score)
    return _BASE[query]


def nav_prompt(question, contexts):
    # 記事名を書かせるプロンプト。src/gen_sft_train.py の title_prompt と同じ(変えるときは両方を変える)。質問と資料だけを入れる(例は入れない)
    # contexts は元の質問でのリランクの順(1 位が先頭)。逆順にして 1 位を最後、つまり質問の直前に置く
    ordered = list(reversed(contexts))
    context_text = "\n\n".join("%s\n%s" % (c["title"], c["text"]) for c in ordered)
    return (
        "質問: " + question + "\n\n"
        "次の資料は、この質問で検索して見つかったものです。資料は、後ろにあるものほど質問との関連が高いです。\n\n"
        "資料:\n" + context_text + "\n\n"
        "この質問に答えるために、次に調べる Wikipedia の記事の名前を1つだけ書いてください。"
        "記事の名前だけを書き、説明は書かないでください。\n\n"
        "質問: " + question
    )


def _nav_clean(text):
    # LLM の出力の最初の空でない行を、記事の名前として使う
    for line in str(text).splitlines():
        line = line.strip().strip("\"'「」『』`*")
        if line:
            return line[:100]
    return ""


def _nav_resolve(written, ordered):
    # 書かれた名前を、配布チャンクの記事の題名に当てる。当たらなければ None
    if not written:
        return None
    n, key = _sel_norm(written), _sel_title_key(written)
    if len(key) < SELECT_TITLE_MIN_CHARS:
        return None
    cands = _KEY_TITLES.get(key, [])
    if not cands:
        return None
    exact = [t for t in cands if _sel_norm(t) == n]
    if exact:
        return exact[0]
    if len(cands) == 1:
        return cands[0]
    # 括弧の違う題名が複数あるとき: 候補の中で順位の高い記事 → 括弧のない題名 → 題名の順
    in_cands = [c["title"] for c in ordered if c["title"] in cands]
    if in_cands:
        return in_cands[0]
    plain = [t for t in cands if _sel_norm(t) == key]
    return plain[0] if plain else cands[0]


class _NavLLM:
    # 記事名を書く LLM。transformers で読み込み、使い終わったら解放する([step7.2] の vLLM より前)
    def __init__(self):
        from transformers import AutoModelForCausalLM, AutoTokenizer
        self.device = pick_device()
        dtype = torch.float32 if self.device == "cpu" else torch.float16
        self.tokenizer = AutoTokenizer.from_pretrained(NAV_MODEL, revision=NAV_REVISION)
        self.model = AutoModelForCausalLM.from_pretrained(NAV_MODEL, revision=NAV_REVISION, dtype=dtype).to(self.device).eval()
        end_ids = {self.tokenizer.convert_tokens_to_ids("<|im_end|>"), self.tokenizer.eos_token_id}
        self.end_ids = sorted(i for i in end_ids if isinstance(i, int) and i >= 0)
        self.pad_id = self.tokenizer.pad_token_id if self.tokenizer.pad_token_id is not None else self.end_ids[0]

    @torch.inference_mode()
    def generate(self, prompt):
        # 学習のときと同じく、chat template(enable_thinking=False)で包む。貪欲法なので毎回同じ出力になる
        text = self.tokenizer.apply_chat_template([{"role": "user", "content": prompt}], tokenize=False,
                                                  add_generation_prompt=True, enable_thinking=False)
        ids = self.tokenizer(text, add_special_tokens=False, return_tensors="pt")["input_ids"].to(self.device)
        with torch.amp.autocast("cuda", dtype=torch.float16, enabled=str(self.device).startswith("cuda")):
            out = self.model.generate(input_ids=ids, attention_mask=torch.ones_like(ids),
                                      max_new_tokens=NAV_MAX_NEW_TOKENS, do_sample=False, use_cache=True,
                                      eos_token_id=self.end_ids, pad_token_id=self.pad_id)
        return self.tokenizer.decode(out[0, ids.shape[1]:], skip_special_tokens=True)

    @torch.inference_mode()
    def beam(self, prompt, n):
        # generate と同じ入力で、ビーム探索の候補を n 個返す(点の高い順)。nav-lab8 の l8_beam と同じ
        text = self.tokenizer.apply_chat_template([{"role": "user", "content": prompt}], tokenize=False,
                                                  add_generation_prompt=True, enable_thinking=False)
        ids = self.tokenizer(text, add_special_tokens=False, return_tensors="pt")["input_ids"].to(self.device)
        with torch.amp.autocast("cuda", dtype=torch.float16, enabled=str(self.device).startswith("cuda")):
            out = self.model.generate(input_ids=ids, attention_mask=torch.ones_like(ids),
                                      max_new_tokens=NAV_MAX_NEW_TOKENS, do_sample=False, use_cache=True,
                                      num_beams=n, num_return_sequences=n, early_stopping=True, length_penalty=1.0,
                                      eos_token_id=self.end_ids, pad_token_id=self.pad_id)
        return [self.tokenizer.decode(out[j, ids.shape[1]:], skip_special_tokens=True) for j in range(out.shape[0])]

    def close(self):
        self.model = None
        self.tokenizer = None
        free_gpu()


def _contexts_for(query, use_nav=True):
    # 戻り値: (最終の資料, 書かれた記事を使ったか)。use_nav = False なら run033 と同じ
    ordered, score = _base_rank(query)
    nav_title = _NAV_TITLE.get(query) if use_nav else None
    alt = _NAV_ALT.get(query) if use_nav else None
    selected, added, used = _select_contexts(query, ordered, CONTEXT_TOP_K, score, nav_title, alt)
    extra = [c for c in selected if c["chunk_id"] not in score and c["chunk_id"] not in added]   # 候補になかった、記事の先頭のチャンク
    point = dict(score)   # _BASE の中身は変えない
    point.update(added)
    if extra:
        point.update({c["chunk_id"]: s for c, s in zip(extra, _rerank_scores(query, extra))})
    contexts = sorted(selected, key=lambda c: (-point[c["chunk_id"]], c["chunk_id"]))
    return contexts, used


def retrieve(query):
    # 検索側の出口は、最終順位順のchunk_id・title・textを持つdictのリスト。
    if reranker is None or bm25 is None:
        # この検索はリランカーと BM25 が前提。どちらかがなければ配布版と同じ処理
        fused = fuse({name: SEARCHERS[name](query) for name in RETRIEVERS})
        candidate_ids = fused[:RERANK_CANDIDATES] if reranker is not None else fused[:CONTEXT_TOP_K]
        contexts = get_chunks(candidate_ids)
        if reranker is not None and contexts:
            scores = _rerank_scores(query, contexts)
            order = sorted(range(len(contexts)), key=lambda i: (-scores[i], contexts[i]["chunk_id"]))
            contexts = [contexts[i] for i in order[:CONTEXT_TOP_K]]
        return [{"chunk_id": c["chunk_id"], "title": c["title"], "text": c["text"]} for c in contexts]
    if query not in _NAV_FINAL:
        _NAV_FINAL[query] = _contexts_for(query, use_nav=NAV_ENABLED)
    return [{"chunk_id": c["chunk_id"], "title": c["title"], "text": c["text"]} for c in _NAV_FINAL[query][0]]


def _nav_free_bm25():
    # BM25 の索引の配列を解放する。全問の 1 回目の検索が済んだあとは、BM25 を使わない(_base_rank は _BASE の控えを返す)。
    # 解放したあとに BM25 で検索しようとすると、エラーで止まる(黙って空の結果を返すことはない)
    bm25.indptr = bm25.indices = bm25.weights = None
    bm25.vocab = None
    free_gpu()
    try:
        import ctypes
        ctypes.CDLL("libc.so.6").malloc_trim(0)
    except Exception:
        pass


def _nav_ft_load():
    # ft005 を読み込み、点を 1 回試す。設定(kind、max_length、batch_size)は配布の bge と同じで、model と revision だけが違う
    global _NAV_FT
    _NAV_FT = Reranker(RERANKER_CONFIGS[NAV_FT_NAME])
    test = _NAV_FT.score("テスト", ["テスト\nテストの文です。", "別の題名\n関係のない文です。"])
    assert len(test) == 2 and all(isinstance(x, float) for x in test), "ft005 の点が数 2 個で返らない。ここで止める"


def _nav_ft_free():
    # ft005 を解放する(全問の最終の資料を作り終えたあと。[step7.2] の vLLM より前)
    global _NAV_FT
    _NAV_FT = None
    free_gpu()


def nav_prepare(questions):
    # 全問を先に処理する(冒頭の「処理の順番」のとおり)。questions は質問文のリスト。もう処理した問いは飛ばす
    todo = [q for q in dict.fromkeys(questions) if q not in _NAV_RAW]
    if not todo:
        return
    assert bm25.weights is not None, "BM25 の索引をもう解放している。[step3.1 bm25] から実行し直す"
    t0 = time.time()
    if NAV_FT:
        _nav_ft_load()
        print("[nav] ft005 を読み込み、点を 1 回試した(%.0f s)" % (time.time() - t0))
    llm = _NavLLM()
    test = llm.generate("「テスト」と書いてください。")
    assert isinstance(test, str), "LLM の生成が文字列を返さない"
    if NAV_ALT:
        test = llm.beam("「テスト」と書いてください。", NAV_ALT_BEAMS)
        assert isinstance(test, list) and len(test) == NAV_ALT_BEAMS and all(isinstance(t, str) for t in test), \
            "ビーム探索の生成が、文字列 %d 個を返さない" % NAV_ALT_BEAMS
    print("[nav] LLM を読み込み、生成を試した(%.0f s)" % (time.time() - t0))
    for i, q in enumerate(todo, 1):
        _base_rank(q)
        if i % 50 == 0 or i == len(todo):
            print("[nav] 1 回目の検索 %d / %d 問(%.0f s)" % (i, len(todo), time.time() - t0))
    if NAV_FREE_BM25:
        _nav_free_bm25()
        print("[nav] BM25 の索引の配列を解放した(このあとは使わない)")
    t1 = time.time()
    for i, q in enumerate(todo, 1):
        top = _BASE[q][0][:NAV_READ_K]
        _NAV_RAW[q] = _nav_clean(llm.generate(nav_prompt(q, top))) if top else ""
        _NAV_TITLE[q] = _nav_resolve(_NAV_RAW[q], _BASE[q][0])
        if i % 50 == 0 or i == len(todo):
            print("[nav] 記事名の生成 %d / %d 問(%.0f s)" % (i, len(todo), time.time() - t1))
    if NAV_ALT:
        # 2 つ目の候補。結果が変わりうる問い(1 つ目の名前が題名に当たらない問いと、1 つ目の記事を使う問い)だけ、ビーム探索を行う
        t1 = time.time()
        for i, q in enumerate(todo, 1):
            ordered = _BASE[q][0]
            top, title1 = ordered[:NAV_READ_K], _NAV_TITLE[q]
            _NAV_ALT[q] = None
            if top and ((title1 is None and NAV_ALT_FALLBACK) or _nav_usable(q, ordered, title1)):
                for raw in llm.beam(nav_prompt(q, top), NAV_ALT_BEAMS):
                    t = _nav_resolve(_nav_clean(raw), ordered)
                    if t is not None and t != title1 and _nav_usable(q, ordered, t):
                        _NAV_ALT[q] = t
                        break
            if i % 50 == 0 or i == len(todo):
                print("[nav] 2 つ目の候補 %d / %d 問(%.0f s)" % (i, len(todo), time.time() - t1))
    llm.close()
    llm = None
    free_gpu()
    t1 = time.time()
    for i, q in enumerate(todo, 1):
        _NAV_FINAL[q] = _contexts_for(q, use_nav=True)
        if i % 50 == 0 or i == len(todo):
            print("[nav] 最終の資料 %d / %d 問(%.0f s)" % (i, len(todo), time.time() - t1))
    if NAV_FT:
        _nav_ft_free()
    if _NAV_VERBOSE:
        # 手元の物差しのときだけ表示する(本番では、質問に由来する数を表示しない)
        print("[nav] 手元の物差し: 質問 %d 問、名前を書けた %d、題名に当たった %d、書かれた記事を使った %d、2 つ目の候補がある %d"
              % (len(todo), sum(1 for q in todo if _NAV_RAW[q]), sum(1 for q in todo if _NAV_TITLE[q] is not None),
                 sum(1 for q in todo if _NAV_FINAL[q][1]), sum(1 for q in todo if _NAV_ALT.get(q) is not None)))
    print("[nav] 準備完了(全体 %.0f s)。設定: READ_K %d / MAX_NEW_TOKENS %d / ARTICLE_MAX %d / LAYOUT %s / QTITLE %s(%d 件ずつ + %s)/ "
          "ALT %s(ビーム %d、%s、FALLBACK %s)/ FREE_BM25 %s / FT %s / モデル %s / revision %s"
          % (time.time() - t0, NAV_READ_K, NAV_MAX_NEW_TOKENS, NAV_ARTICLE_MAX, NAV_LAYOUT, NAV_QTITLE, NAV_QTITLE_PER_TITLE,
             NAV_QTITLE_LAYOUT, NAV_ALT, NAV_ALT_BEAMS, NAV_ALT_LAYOUT, NAV_ALT_FALLBACK, NAV_FREE_BM25,
             ("%s(bge の点との和。%s、revision %s)" % (NAV_FT_NAME, RERANKER_CONFIGS[NAV_FT_NAME]["model"], RERANKER_CONFIGS[NAV_FT_NAME]["revision"]))
             if NAV_FT else "False",
             NAV_MODEL, NAV_REVISION))


if NAV_ENABLED and reranker is not None and bm25 is not None:
    nav_prepare([q["question"] for q in TARGET_QUESTIONS])

# ---- ここまで ----

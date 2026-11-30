# =====================================================================
# gen025: 自分で追加学習した 3 つの生成モデル(gen022、gen023、gen020)の重みを平均して、1 つのモデルにする
# (Google Colab で実行。GPU は不要。学習はしない)
# ---------------------------------------------------------------------
# ねらい(2026/11/29):
#  - gen024(gen022 と gen023 を 0.5 : 0.5 で平均)は、LB で 0.7093 → 0.73588(+8.0 点)になった(run055)。
#    元の 2 つは同点だったので、平均そのものが効いたとみられる(理由は確かめていない)。
#  - 3 つ目に、別に最初から学習したモデルを少し混ぜる。gen020 は、gen015 と同じ問いに run033 の検索で資料を付け直して、
#    元の Qwen/Qwen3.5-0.8B から学習したもの(run040 = 0.52658。同じ検索で gen015 は 0.52824 で、差は 0.5 点)。
#    gen015 は入れない(gen022 が gen015 の続きなので、学習の道筋が重なる)。
#  - 割合は gen022 0.375、gen023 0.375、gen020 0.25(= gen024 を 3、gen020 を 1)。
#    gen020 は資料 5 件の形で学習したモデルなので、本番(7 件)の形で学習した 2 つを多めにする。
#  - 効果は未検証(上がる・変わらない・下がるのどれもありうる)。手元の数字で確かめる方法はなく、LB で 1 回だけ見る。
#    規約上の扱い(自分で学習したモデルどうしの重みの平均)は公開 Q&A に裁定がなく、本人が判断する。
#    推論は 1 問につき 1 回のまま(規約 6.5 の「複数回の生成から選ぶ」ではない)。
#
# 使い方:
#  1. 新しい notebook を CPU ランタイムで開く(3 つのモデルを同時に読むので、RAM は 8 GB ほど使う見込み。
#     標準の 12.7 GB で足りる見込みだが、ハイメモリを選べるならそのほうが安全)。
#  2. 下の「ここから」〜「ここまで」を 1 つのセルに貼って実行する。編集は要らない。
#  3. [gen-merge] の行を Claude Code に伝える(件数と数値だけ)。
#  4. そのあと src/gen_hf_upload.py(FT_RUN = "gen025")でアップロードする。
#
# 中身(src/gen_merge24.py を、モデルの数を決めない形に書き直したもの):
#  - モデルを、提出に使った revision を指定して HF から取得する
#  - 重み以外のファイル(config、トークナイザ、chat template など)がすべてのモデルで同じであることを確かめ、MERGE_PARAMS_FROM のものを写す
#  - 重みの名前・形・型がすべてのモデルで同じであることを確かめる。値が違う重みの数が、学習で置き換えた重みの数(train_log.json)と
#    同じであることも確かめる(違えば止める)
#  - 値が違う重みだけ、float32 で MERGE_SOURCES の割合の平均を取り、元の型に戻す。すべてのモデルで同じ重みはそのまま
#  - ランタイムの中で作り、保存したファイルを読み直して確かめてから、FT_DIR/gen025 に写す
#  - train_log.json には、元にしたモデルの名前・revision・割合・学習の記録(params)を書く(gen_hf_upload.py が README に使う)
# =====================================================================

# ---- ここから ----

import hashlib, json, os, shutil

import torch
from google.colab import drive
from huggingface_hub import snapshot_download
from safetensors.torch import load_file, save_file

drive.mount("/content/drive")

FT_DIR = "/content/drive/MyDrive/LLM講座最終コンペ_ft"
MERGE_RUN = "gen025"
# (名前, HF のリポジトリ, 提出に使った revision, 平均での割合)
MERGE_SOURCES = [
    ("gen022", "Ch1c4g0/qwen3.5-0.8b-llmcourse2026-gen022", "f81cd747b5127606c4a8d0528ff8ff92a60a5ec8", 0.375),   # run053
    ("gen023", "Ch1c4g0/qwen3.5-0.8b-llmcourse2026-gen023", "05afd6e93fd66b85e1d8654aabfce3db7633d8b0", 0.375),   # run054
    ("gen020", "Ch1c4g0/qwen3.5-0.8b-llmcourse2026-gen020", "6272310706f60838588fcc66cc8f19fd865d2a91", 0.25),    # run040
]
MERGE_PARAMS_FROM = "gen023"      # 重み以外のファイルと、README の共通の欄(LoRA の設定など)に使う記録の出どころ
# モデルによって中身が違ってよいファイル(モデルカード、学習の記録、git の設定)。これ以外の重み以外のファイルは、同じでなければ止める
MERGE_MAY_DIFFER = {"README.md", "train_log.json", ".gitattributes"}

names = [s[0] for s in MERGE_SOURCES]
assert len(MERGE_SOURCES) >= 2 and len(set(names)) == len(names) and MERGE_PARAMS_FROM in names
assert all(0.0 < s[3] < 1.0 for s in MERGE_SOURCES) and abs(sum(s[3] for s in MERGE_SOURCES) - 1.0) < 1e-9, "割合の合計が 1 でない"
save_dir = os.path.join(FT_DIR, MERGE_RUN)
assert not os.path.exists(save_dir), "保存先がもうある: %s(消すか、MERGE_RUN を変える)" % save_dir
work_dir = "/content/" + MERGE_RUN + "_merge"     # すべての確認が通ってから Drive に写す
shutil.rmtree(work_dir, ignore_errors=True)
os.makedirs(work_dir)


def merge_sha(path):
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for block in iter(lambda: fh.read(1 << 24), b""):
            h.update(block)
    return h.hexdigest()


dirs, files = {}, {}
for name, repo, revision, _ in MERGE_SOURCES:
    dirs[name] = snapshot_download(repo, revision=revision)
    files[name] = sorted(f for f in os.listdir(dirs[name]) if os.path.isfile(os.path.join(dirs[name], f)))
ref = MERGE_PARAMS_FROM
shards = [f for f in files[ref] if f.endswith(".safetensors")]
assert shards, "重みのファイル(.safetensors)がない"
others = [f for f in files[ref] if not f.endswith(".safetensors")]      # 写すのは MERGE_PARAMS_FROM のファイル
must_same = [f for f in others if f not in MERGE_MAY_DIFFER]
for name in names:
    assert shards == [f for f in files[name] if f.endswith(".safetensors")], "重みのファイルの名前が違う: %s" % name
    only_one = sorted(set(files[name]) ^ set(files[ref]))
    assert not [f for f in only_one if f not in MERGE_MAY_DIFFER], "片方にしかないファイルがある(%s): %s。ここで止める" % (name, only_one)
    differ = [f for f in must_same if merge_sha(os.path.join(dirs[name], f)) != merge_sha(os.path.join(dirs[ref], f))]
    assert not differ, "重み以外のファイルが違う(%s): %s。ここで止める" % (name, differ)
print("[gen-merge] 取得した: %s。重みのファイル %s、重み以外のファイル %d 個は同じ"
      % ("、".join("%s(%s)× %g" % (s[0], s[2][:8], s[3]) for s in MERGE_SOURCES), shards, len(must_same)))

logs = {}
for name in names:
    path = os.path.join(dirs[name], "train_log.json")
    if not os.path.exists(path):      # HF に学習の記録がないモデルは、Drive の記録を使う
        path = os.path.join(FT_DIR, name, "train_log.json")
    assert os.path.exists(path), "学習の記録(train_log.json)が見つからない: %s" % name
    with open(path, encoding="utf-8") as f:
        logs[name] = json.load(f)["params"]
    assert not logs[name].get("smoke_test"), "試運転のモデルは使わない: %s" % name
    assert logs[name].get("task") != "title", "回答を書く役のモデルではない: %s" % name
n_known = sorted(set(logs[name]["n_updated_weights"] for name in names if "n_updated_weights" in logs[name]))
assert len(n_known) == 1, "学習で置き換えた重みの数が、モデルによって違うか、記録がない: %s" % n_known
n_expected = n_known[0]

for f in others:
    if f != "train_log.json":
        shutil.copy(os.path.join(dirs[ref], f), os.path.join(work_dir, f))

weights = [s[3] for s in MERGE_SOURCES]
n_same = n_avg = n_total = 0
max_gap = 0.0
probe = None      # 保存のあとの確かめに使う重みの名前と値(平均を取った最初の 1 つ)
for f in shards:
    loaded = [load_file(os.path.join(dirs[name], f)) for name in names]
    out = loaded[0]
    for name, d in zip(names, loaded):
        assert set(d) == set(out), "重みの名前が違う: %s(%s)" % (f, name)
    for k in sorted(out):
        ts = [out[k]] + [d.pop(k) for d in loaded[1:]]
        a = ts[0]
        for name, t in zip(names, ts):
            assert t.shape == a.shape and t.dtype == a.dtype, "形か型が違う: %s(%s: %s %s / %s %s)" % (k, name, t.shape, t.dtype, a.shape, a.dtype)
        n_total += 1
        if all(torch.equal(a, t) for t in ts[1:]):
            n_same += 1
            continue
        assert a.dtype.is_floating_point, "小数でない重みの値がモデルによって違う: %s。ここで止める" % k
        acc = torch.zeros(a.shape, dtype=torch.float32)
        a32 = a.float()
        for w, t in zip(weights, ts):
            t32 = t.float()
            max_gap = max(max_gap, (t32 - a32).abs().max().item())
            acc += t32 * w
        merged = acc.to(a.dtype).contiguous()
        assert torch.isfinite(merged.float()).all(), "平均した重みに無限大か NaN がある: %s" % k
        out[k] = merged
        if probe is None:
            probe = (f, k, merged.clone())
        n_avg += 1
        del acc, a32, t32, merged, ts
    save_file(out, os.path.join(work_dir, f), metadata={"format": "pt"})
    del out, loaded
assert n_avg == n_expected, "値が違う重みの数(%d)が、学習で置き換えた重みの数(%d)と違う。ここで止める" % (n_avg, n_expected)
print("[gen-merge] 重み %d 個: すべてのモデルで同じ %d 個(そのまま)、平均を取った %d 個(学習で置き換えた重みの数と同じ)。%s との差の最大 %.5f"
      % (n_total, n_same, n_avg, names[0], max_gap))

# 保存したファイルを読み直して確かめる(名前の数と、平均を取った重みの 1 つ)
n_saved = 0
for f in shards:
    saved = load_file(os.path.join(work_dir, f))
    n_saved += len(saved)
    if f == probe[0]:
        assert torch.equal(saved[probe[1]], probe[2]), "保存した重みが、平均した値と違う: %s" % probe[1]
    del saved
assert n_saved == n_total, "保存した重みの数が違う"

params = dict(logs[ref])
params["merge_of"] = [{"run": s[0], "model": s[1], "revision": s[2], "weight": s[3]} for s in MERGE_SOURCES]
params["merge_n_averaged"] = n_avg
params["merge_max_gap"] = max_gap
with open(os.path.join(work_dir, "train_log.json"), "w", encoding="utf-8") as f:
    json.dump({"params": params, "history": [], "sources": logs}, f, ensure_ascii=False, indent=2)
shutil.copytree(work_dir, save_dir)
for f in shards:
    assert merge_sha(os.path.join(save_dir, f)) == merge_sha(os.path.join(work_dir, f)), "Drive に写した重みが、作ったものと違う: %s" % f
print("[gen-merge] 保存した: %s(%s)" % (save_dir, " + ".join("%s × %g" % (s[0], s[3]) for s in MERGE_SOURCES)))
for f in sorted(os.listdir(save_dir)):
    print("[gen-merge] 保存したファイル: %s %.1f MB" % (f, os.path.getsize(os.path.join(save_dir, f)) / 1e6))
drive.flush_and_unmount()
print("[gen-merge] Drive への書き込みが終わった。ランタイムを削除してよい")

# ---- ここまで ----

# 標準ライブラリ: 指数関数 exp を提供（softmax の核心演算）
import math

# 標準ライブラリ: リストやタプルなど「順序付きの要素列」を表す型
# list だけでなく、将来タプル入力にも対応できるよう引数の型ヒントに使用
from collections.abc import Sequence


def softmax(x: Sequence[float]) -> list[float]:
    # 空入力は softmax の定義域外のため、明示的にエラーとする
    if not x:
        raise ValueError("softmax requires at least one element")

    # 数値安定化: 各要素から最大値を引いてから exp する
    # softmax(x) = softmax(x - c) が成り立つため、結果は変わらず exp のオーバーフローを防げる
    x_max = max(x)

    # シフト後の各要素に exp を適用し、正の値のみのリストを作る
    exps = [math.exp(v - x_max) for v in x]

    # 分母: 全要素の exp 値の合計（正規化定数）
    total = sum(exps)

    # 各 exp 値を合計で割り、確率分布（合計 1）に変換して返す
    return [e / total for e in exps]


if __name__ == "__main__":
    # サンプル入力: ロジット（スコア）のベクトル
    logits = [2.0, 1.0, 0.1]

    # ロジットを softmax で確率に変換
    probs = softmax(logits)

    print("logits:", logits)
    print("probs: ", [round(p, 4) for p in probs])
    # 確率の合計が 1 になることを確認
    print("sum:   ", round(sum(probs), 6))

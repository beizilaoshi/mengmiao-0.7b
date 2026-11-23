"""问几条 v1/v2 暴露过的「听懂了但没接住」的句子。

    $env:EVAL_PORT='8766'; python -X utf8 _probe.py
"""
import os
import sys

import _qwen_eval as E

PROBES = [
    "同事今天夸我了",
    "我有点想家",
    "明天要早起赶飞机",
    "我做的红烧肉糊了",
    "我妈非让我周末去她家吃饭",
    "今天在电梯里遇到邻居家的小孩",
    "我把茶杯磕了个口子",
    "我在等一个很重要的回复",
]


def main():
    port = os.environ.get("EVAL_PORT", "8766")
    E.PORT = int(port)
    for q in PROBES:
        try:
            print(q, "->", E.ask(q))
        except Exception as exc:  # noqa: BLE001
            print(q, "-> <失败>", exc)
    return 0


if __name__ == "__main__":
    sys.exit(main())

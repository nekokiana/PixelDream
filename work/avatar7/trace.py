"""Scratch 3 blocks for inspecting the actual latent DDIM trajectory.

The owner supplies 查看步 and 查看维度 (both 1-based). Call reset before
starting a sample, record once immediately after each latent update and
inspect when selecting an already computed step and dimension.
"""

from blocks import *  # noqa: F403


def install(z, net):
    dim = net["D"]
    steps = len(net["A"])
    assert net["A"][0] != 0 and steps == len(net["P"]) == len(net["Q"])
    assert net["alpha"][-1] == 1 and net["sigma"][-1] == 0

    traces = ("轨迹潜值", "轨迹速度", "轨迹净值", "轨迹均方根")
    z.define({name: [] for name in traces}, True)
    if "中间读数" not in z.names:
        z.define({"中间读数": []}, True)
    z.define(
        {
            name: 0
            for name in (
                "跟踪维", "跟踪平方和", "跟踪索引", "跟踪信号", "跟踪噪声",
                "读数整数", "读数补位", "读数符号",
            )
        }
    )

    reset = "清空扩散轨迹"
    record = "记录扩散轨迹"
    inspect = "读取扩散中间值"
    output = "追加四位小数 %s"
    z.script(
        20100, 50,
        info(procdef(reset), "重新采样时清空上一次的轨迹。手动换色不影响潜变量。"),
        *(Clear(key) for key in (*traces, "中间读数")),
    )

    i, sq = V("跟踪维"), V("跟踪平方和")
    new, vel = Item("潜变量", i), Item("速度", i)
    # The sampler overwrites z in place. Only the very first pre-update z
    # needs inversion. All later inputs are the previous recorded outputs.
    z.script(
        20100, 720,
        info(
            procdef(record),
            "每步按维度顺序记录更新后的潜向量、网络速度和无噪估计。"
            "首步输入由 (z′ − B × v) / A 还原，此后的输入直接读取前一步输出。"
            "向量均方根等于各维平方的平均数开平方。",
        ),
        If(
            Eq(Len("轨迹潜值"), 0),
            [
                Set("跟踪维", 1),
                Repeat(
                    dim,
                    Add("轨迹潜值", Div(Sub(new, Mul(Item("B", 1), vel)), Item("A", 1))),
                    Inc("跟踪维"),
                ),
            ],
        ),
        Set("跟踪维", 1),
        Set("跟踪平方和", 0),
        Repeat(
            dim,
            Add("轨迹潜值", new),
            Add("轨迹速度", vel),
            Add("轨迹净值", Item("预测", i)),
            Inc("跟踪平方和", Squared(new)),
            Inc("跟踪维"),
        ),
        Add("轨迹均方根", Sqrt(Div(sq, dim))),
    )

    # Concatenate characters explicitly so 1 and -0.00001 display as
    # "1.0000" and "0.0000" in Scratch, regardless of number formatting.
    x, n, pad = arg("读数"), V("读数整数"), V("读数补位")
    fraction = Join(Join(Char(2, pad), Char(3, pad)), Join(Char(4, pad), Char(5, pad)))
    z.script(
        21900, 50,
        info(
            procdef(output, "读数"),
            "绝对值放大一万倍后四舍五入。小数部分先加一万，再取末四位，保留前导零。"
            "仅在舍入后仍非零时添加负号。",
        ),
        Set("读数整数", Round(Mul(Abs(x), 10000))),
        Set("读数补位", Plus(10000, Mod(n, 10000))),
        Set("读数符号", ""),
        If(And(Lt(x, 0), Gt(n, 0)), [Set("读数符号", "-")]),
        Add(
            "中间读数",
            Join(Join(V("读数符号"), Floor(Div(n, 10000))), Join(".", fraction)),
        ),
    )

    t, k, pos = V("查看步"), V("查看维度"), V("跟踪索引")
    alpha, sigma = V("跟踪信号"), V("跟踪噪声")
    current, speed = Item("轨迹潜值", pos), Item("轨迹速度", pos)
    epsilon = Plus(Mul(sigma, current), Mul(alpha, speed))

    def show(value):
        return call(output, value)

    z.script(
        21900, 850,
        info(
            procdef(inspect),
            "按步数和维度读取真实轨迹。α = P，σ = −Q，末步的下一时刻为 (1, 0)。"
            "由速度参数化可得无噪估计 αz − σv 和噪声估计 σz + αv。"
            "只在显示时舍入，采样值保持原始精度。",
        ),
        Clear("中间读数"),
        Set("跟踪索引", Plus(Mul(Sub(t, 1), dim), k)),
        Set("跟踪信号", Item("P", t)),
        Set("跟踪噪声", Sub(0, Item("Q", t))),
        show(alpha),
        show(sigma),
        If(
            Lt(t, steps),
            [show(Item("P", Plus(t, 1))), show(Sub(0, Item("Q", Plus(t, 1))))],
            [show(1), show(0)],
        ),
        show(current),
        show(speed),
        show(Item("轨迹净值", pos)),
        show(epsilon),
        show(Item("轨迹潜值", Plus(pos, dim))),
        show(Item("轨迹均方根", t)),
    )
    return [call(reset)], [call(record)], [call(inspect)]

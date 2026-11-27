"""Complete the four original visualization tasks. Keep plotting separate from fitting."""
import numpy as np

# Task #1, slides 43–46 — 2D decision regions
def plot_regions(ax, xx, yy, region, X, y):
    # TODO A: contourf for predicted labels, scatter for measured labels, axis units.
    # 在图上画上两层，背景是模型预测的类别，散点是真实值，已经模型运算过了，现在是数据回传然后建图
    class_name = ("setosa", "versicolor", "virginica")
    colors = ("tab:blue", "tab:orange", "tab:green")
    #第一层 ：按测试类别给背景上色
    ax.contourf(
        xx, yy, region,
        levels = [-0.5, 0.5, 1.5, 2.5],
        colors = colors,
        alpha = 0.25,
    )
    #第二层： 按真实类别画花朵散点
    for label, (name, color) in enumerate(zip(class_name, colors)):
        mask = y == label
        ax.scatter(X[mask, 0], X[mask, 1], color=color, label=name)
    ax.set_xlabel("Petal length (cm)")
    ax.set_ylabel("Petal width (cm)")
    ax.legend()

# Task #1, slides 47–49 — probability maps for each classifier
def plot_probabilities(axes, xx, yy, probabilities, class_names):
    # TODO B: one panel per class, same 0..1 levels and meaningful colorbars.
    #画出三张子图，每张子图上是该物种在网格图上的预测概率，相当于可以看出预测概率差距
    # 有了这些子图的比较就可以看出，模型在哪些地方预测的可信度高一点，或者说预测正确率可能会大一点
    levels = np.linspace(0, 1, 11)
    for k, ax in enumerate(axes):
        class_probabilities = probabilities[:, :, k] #取出第三维的第k个，也就是该物种的信息
        filled =ax.contourf(
            xx, yy, class_probabilities,
            levels = levels,
            cmap = "viridis", #配色
        )#建图
        #加上标题，坐标轴和色条
        ax.set_title(class_names[k])
        ax.set_xlabel("Petal length (cm)")
        ax.set_ylabel("Petal width (cm)")
        ax.figure.colorbar(filled, ax = ax, label="Predicted probability")
        #ax就是色条

# Task #2, slides 50–52 — binary decision plane
def plot_boundary_3d(ax, model, X, y):
    # TODO C: observed points + linear binary 0.5 boundary plane.
    # The supplied binary model is fitted in raw feature units.
    #已经训练好的模型取出系数和截距
    w2, w3, w4 = model.coef_[0]
    b = model.intercept_[0]
    #固定前两个坐标，求决策平面上的第三个坐标
    x2 = np.linspace(X[:, 0].min(), X[:, 0].max(), 30)
    x3 = np.linspace(X[:, 1].min(), X[:, 1].max(), 30)
    xx2 , xx3 = np.meshgrid(x2, x3)
    #因为决策平面就是双方的概率持平，有一分数s = w2x2 + w3x3 + w4x4 + b
    #当s=0时概率持平，所以有下面的公式求xx4
    xx4 = -(w2 * xx2 + w3 * xx3 + b) / w4
    ax.plot_surface(xx2, xx3, xx4, color="grey", alpha=0.3)
    #画真实的散点，分别是橙色和绿色
    for label, name, color in(
        (1, "versicolor","tab:orange"),
        (2, "virginica", "tab:green"),
    ):
        mask = y == label
        ax.scatter(X[mask, 0], X[mask, 1], X[mask, 2], color=color, label=name, )
    ax.set_xlabel("Sepal width (cm)")
    ax.set_ylabel("Petal length (cm)")
    ax.set_zlabel("Petal width (cm)")
    ax.legend()


# Task #3, slide 53 — probabilities in 3D
def plot_probability_3d(ax, model, X, y):
    # TODO D: sample a 3D grid and show a class probability with a fixed scale.
    # Supplement the volume with slices if helpful. Label all three features.
    #看各个数据对于预测概率准确率的影响
    #每根特征轴各选10个值， 组合成1000个三维点
    x2 = np.linspace(X[:, 0].min(), X[:, 0].max(), 10)
    x3 = np.linspace(X[:, 1].min(), X[:, 1].max(), 10)
    x4 = np.linspace(X[:, 2].min(), X[:, 2].max(), 10)
    xx2, xx3, xx4 = np.meshgrid(x2, x3, x4, indexing="ij")

    #每行是一组【萼片宽度， 花瓣长度， 花瓣宽度】
    probes = np.column_stack((xx2.ravel(), xx3.ravel(), xx4.ravel()))

    # classes_ 是 [1, 2]，标签 2 对应概率表的第二列。
    probabilities = model.predict_proba(probes)
    p_virginica = probabilities[:, 1]

    #三维特征决定点的位置，概率决定点的颜色
    points = ax.scatter(
        probes[:, 0],probes[:, 1], probes[:, 2],
        c=p_virginica, cmap="viridis", vmin=0, vmax=1,
        s = 12, depthshade=False,
    )
    #增加色条，比对概率
    ax.figure.colorbar(points, ax = ax, label="P(virginica)")
    ax.set_xlabel("Sepal width (cm)")
    ax.set_ylabel("Petal length (cm)")
    ax.set_zlabel("Petal width (cm)")


# Task #4, slides 54–57 — replay saved classifier states
def draw_frame(ax, state, grid, shape, X, y):
    """Draw one saved state using a grid in both raw and standardized units."""
    weights, biases = state
    raw_grid, standardized_grid = grid

    # 分数最大的类别就是预测类别，背景仍然用原始厘米坐标来画。
    scores = standardized_grid @ weights + biases
    region = scores.argmax(axis=1).reshape(shape)
    xx = raw_grid[:, 0].reshape(shape)
    yy = raw_grid[:, 1].reshape(shape)
    #上面这个是算分之后给图像上色

    ax.clear()
    plot_regions(ax, xx, yy, region, X, y)

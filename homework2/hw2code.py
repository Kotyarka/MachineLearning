import numpy as np
from collections import Counter


def find_best_split(feature_vector, target_vector):
    """
    Под критерием Джини здесь подразумевается следующая функция:
    $$Q(R) = -\frac {|R_l|}{|R|}H(R_l) -\frac {|R_r|}{|R|}H(R_r)$$,
    $R$ — множество объектов, $R_l$ и $R_r$ — объекты, попавшие в левое и правое поддерево,
     $H(R) = 1-p_1^2-p_0^2$, $p_1$, $p_0$ — доля объектов класса 1 и 0 соответственно.

    Указания:
    * Пороги, приводящие к попаданию в одно из поддеревьев пустого множества объектов, не рассматриваются.
    * В качестве порогов, нужно брать среднее двух сосдених (при сортировке) значений признака
    * Поведение функции в случае константного признака может быть любым.
    * При одинаковых приростах Джини нужно выбирать минимальный сплит.
    * За наличие в функции циклов балл будет снижен. Векторизуйте! :)

    :param feature_vector: вещественнозначный вектор значений признака
    :param target_vector: вектор классов объектов,  len(feature_vector) == len(target_vector)

    :return thresholds: отсортированный по возрастанию вектор со всеми возможными порогами, по которым объекты можно
     разделить на две различные подвыборки, или поддерева
    :return ginis: вектор со значениями критерия Джини для каждого из порогов в thresholds len(ginis) == len(thresholds)
    :return threshold_best: оптимальный порог (число)
    :return gini_best: оптимальное значение критерия Джини (число)
    """
    x = np.asarray(feature_vector, dtype=float)
    y = np.asarray(target_vector)

    order = np.argsort(x)
    x = x[order]
    y = y[order]
    cuts = np.flatnonzero(x[:-1] < x[1:])
    thresholds = (x[cuts] + x[cuts + 1]) / 2

    if thresholds.size == 0:
        return thresholds, np.array([]), None, None

    n_left = cuts + 1
    n_right = len(x) - n_left

    cumulative_ones = np.cumsum(y == 1)
    ones_left = cumulative_ones[cuts]
    ones_right = cumulative_ones[-1] - ones_left
    zeros_left = n_left - ones_left
    zeros_right = n_right - ones_right
    numerator = (
        ones_left * zeros_left * n_right
        + ones_right * zeros_right * n_left
    )
    ginis = -2.0 * numerator / (len(x) * n_left * n_right)

    best = np.argmax(ginis)
    return thresholds, ginis, thresholds[best], ginis[best]


class DecisionTree:
    def __init__(self, feature_types, max_depth=None, min_samples_split=None, min_samples_leaf=None):
        if np.any(list(map(lambda x: x != "real" and x != "categorical", feature_types))):
            raise ValueError("There is unknown feature type")

        self._tree = {}
        self._feature_types = feature_types
        self._max_depth = max_depth
        self._min_samples_split = min_samples_split
        self._min_samples_leaf = min_samples_leaf

    def _fit_node(self, sub_X, sub_y, node, depth=0):
        node["type"] = "terminal"
        node["class"] = Counter(sub_y).most_common(1)[0][0]

        if np.all(sub_y == sub_y[0]):
            return

        best_feature = None
        best_gini = -np.inf

        for feature, feature_type in enumerate(self._feature_types):
            column = sub_X[:, feature]

            if feature_type == "real":
                values = column.astype(float)
            else:
                counts = Counter(column)
                ones = Counter(column[sub_y == 1])

                categories = sorted(
                    counts,
                    key=lambda c: (ones[c] / counts[c], c)
                )
                ranks = {c: i for i, c in enumerate(categories)}
                values = np.array([ranks[c] for c in column])

            thresholds, ginis, _, _ = find_best_split(values, sub_y)

            if len(thresholds) == 0:
                continue

            _, value_counts = np.unique(values, return_counts=True)
            left_sizes = np.cumsum(value_counts)[:-1]
            right_sizes = len(values) - left_sizes

            valid = np.flatnonzero(
                (left_sizes >= self._min_leaf_count)
                & (right_sizes >= self._min_leaf_count)
            )

            if len(valid) == 0:
                continue

            best_index = valid[np.argmax(ginis[valid])]
            threshold = thresholds[best_index]
            gini = ginis[best_index]
            if gini > best_gini:
                best_gini = gini
                best_feature = feature
                best_threshold = threshold
                best_mask = values < threshold

                if feature_type == "categorical":
                    best_categories = {
                        c for c in categories if ranks[c] < threshold
                    }

        if self._max_depth is not None and depth >= self._max_depth:
            return

        if len(sub_y) < self._min_split_count:
            return
        
        if best_feature is None:
            return

        node["type"] = "nonterminal"
        node["feature_split"] = best_feature

        if self._feature_types[best_feature] == "real":
            node["threshold"] = best_threshold
        else:
            node["categories_split"] = best_categories

        node["left_child"] = {}
        node["right_child"] = {}

        self._fit_node(
            sub_X[best_mask], sub_y[best_mask], node["left_child"], depth + 1
        )
        self._fit_node(
            sub_X[~best_mask], sub_y[~best_mask], node["right_child"], depth + 1
        )

    def _predict_node(self, x, node):
        while node["type"] != "terminal":
            feature = node["feature_split"]

            if self._feature_types[feature] == "real":
                go_left = float(x[feature]) < node["threshold"]
            else:
                go_left = x[feature] in node["categories_split"]

            if go_left:
                node = node["left_child"]
            else:
                node = node["right_child"]

        return node["class"]

    def fit(self, X, y):
        min_split = 2 if self._min_samples_split is None else self._min_samples_split
        min_leaf = 1 if self._min_samples_leaf is None else self._min_samples_leaf

        if isinstance(min_split, (float, np.floating)):
            min_split = int(np.ceil(min_split * len(y)))
        if isinstance(min_leaf, (float, np.floating)):
            min_leaf = int(np.ceil(min_leaf * len(y)))

        self._min_split_count = max(2, min_split)
        self._min_leaf_count = max(1, min_leaf)
        self._tree = {}
        self._fit_node(X, y, self._tree)
    def predict(self, X):
        predicted = []
        for x in X:
            predicted.append(self._predict_node(x, self._tree))
        return np.array(predicted)

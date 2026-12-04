import numpy as np
from collections import Counter
from sklearn.base import BaseEstimator, ClassifierMixin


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
   
    feature = np.asarray(feature_vector, dtype=float)
    rrr, target = np.unique(target_vector, return_inverse=True)
    order = np.argsort(feature, kind="stable")
    feature = feature[order]
    target = target[order]

    # между одинаковыми значениями порог ничего не разделит
    different = feature[:-1] != feature[1:]
    lower = feature[:-1][different]
    upper = feature[1:][different]
    thresholds = lower / 2 + upper / 2
    # если середина округлилась вниз, сравнение x < верхнее значение
    # даёт то же разбиение, что и точная середина
    thresholds = np.where(thresholds > lower, thresholds, upper)
    if len(thresholds) == 0:
        return thresholds, np.array([]), None, None

    # накопленные суммы дают число единиц слева сразу для всех порогов
    left_size = np.arange(1, len(feature))[different]
    right_size = len(feature) - left_size
    left_ones = np.cumsum(target)[:-1][different]
    right_ones = target.sum() - left_ones

    left_term = 2.0 * left_ones * (left_size - left_ones) / left_size
    right_term = 2.0 * right_ones * (right_size - right_ones) / right_size
    ginis = -(left_term + right_term) / len(feature)

    best = _first_max(ginis)
    return thresholds, ginis, thresholds[best], ginis[best]


def _first_max(scores):
    """Индекс первого максимума с учётом округления float."""
    return np.argmax(scores >= scores.max() - 1e-15)


class DecisionTree(ClassifierMixin, BaseEstimator):
    def __init__(self, feature_types, max_depth=None, min_samples_split=None, min_samples_leaf=None):
        if np.any(list(map(lambda x: x != "real" and x != "categorical", feature_types))):
            raise ValueError("There is unknown feature type")
        
        #исправление
        self._tree = {}
        self._feature_types = self.feature_types = feature_types
        self._max_depth = self.max_depth = max_depth
        self._min_samples_split = self.min_samples_split = min_samples_split
        self._min_samples_leaf = self.min_samples_leaf = min_samples_leaf

    def _fit_node(self, sub_X, sub_y, node, depth=0):
        if np.all(sub_y == sub_y[0]):
            node["type"] = "terminal"
            node["class"] = sub_y[0]
            return

        # Бонус!!! останавливаем рост по глубине и числу объектов
        if ((self._max_depth is not None and depth >= self._max_depth)
                or len(sub_y) < (self._min_samples_split or 2)):
            node["type"] = "terminal"
            node["class"] = Counter(sub_y).most_common(1)[0][0]
            return

        feature_best, threshold_best, gini_best, split = None, None, None, None
        #начинаем с нулевого элемента
        for feature in range(sub_X.shape[1]):
            feature_type = self._feature_types[feature]
            categories_map = {}

            if feature_type == "real":
                feature_vector = sub_X[:, feature].astype(float)
            elif feature_type == "categorical":
                counts = Counter(sub_X[:, feature])
                clicks = Counter(sub_X[sub_y == self.classes_[-1], feature])
                ratio = {}
                for key, current_count in counts.items():
                    if key in clicks:
                        current_click = clicks[key]
                    else:
                        current_click = 0
                    ratio[key] = current_click / current_count
                sorted_categories = list(map(lambda x: x[0], sorted(ratio.items(), key=lambda x: (x[1], x[0]))))
                categories_map = dict(zip(sorted_categories, list(range(len(sorted_categories)))))

                feature_vector = np.array(list(map(lambda x: categories_map[x], sub_X[:, feature])))
            else:
                raise ValueError

            thresholds, ginis, threshold, gini = find_best_split(feature_vector, sub_y)
            if threshold is None:
                continue

            # Выбираем лучший порог среди тех, где оба листа достаточно большие
            if self._min_samples_leaf is not None:
                left_size = np.searchsorted(np.sort(feature_vector), thresholds)
                allowed = ((left_size >= self._min_samples_leaf)
                           & (len(sub_y) - left_size >= self._min_samples_leaf))
                if not allowed.any():
                    continue
                thresholds, ginis = thresholds[allowed], ginis[allowed]
                best = _first_max(ginis)
                threshold, gini = thresholds[best], ginis[best]

            if gini_best is None or gini > gini_best + 1e-15:
                feature_best = feature
                gini_best = gini
                split = feature_vector < threshold

                if feature_type == "real":
                    threshold_best = threshold
                elif feature_type == "categorical":
                    threshold_best = list(map(lambda x: x[0],
                                              filter(lambda x: x[1] < threshold, categories_map.items())))
                else:
                    raise ValueError

        if feature_best is None:
            node["type"] = "terminal"
            node["class"] = Counter(sub_y).most_common(1)[0][0]
            return

        node["type"] = "nonterminal"

        node["feature_split"] = feature_best
        if self._feature_types[feature_best] == "real":
            node["threshold"] = threshold_best
        elif self._feature_types[feature_best] == "categorical":
            node["categories_split"] = threshold_best
        else:
            raise ValueError
        node["left_child"], node["right_child"] = {}, {}
        self._fit_node(sub_X[split], sub_y[split], node["left_child"], depth + 1)
        # Справа используем правую маску и для признаков, и для ответов
        right = np.logical_not(split)
        self._fit_node(sub_X[right], sub_y[right], node["right_child"], depth + 1)

    def _predict_node(self, x, node):
        if node["type"] == "terminal":
            return node["class"]

        feature = node["feature_split"]
        if self._feature_types[feature] == "real":
            go_left = float(x[feature]) < node["threshold"]
        else:
            go_left = x[feature] in node["categories_split"]
        if go_left:
            return self._predict_node(x, node["left_child"])
        return self._predict_node(x, node["right_child"])

    def fit(self, X, y):
        X, y = np.asarray(X), np.asarray(y)
        self.classes_ = np.unique(y)
        self._tree = {}
        self._fit_node(X, y, self._tree)
        return self

    def predict(self, X):
        predicted = []
        for x in X:
            predicted.append(self._predict_node(x, self._tree))
        return np.array(predicted)

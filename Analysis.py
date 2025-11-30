import matplotlib.pyplot as plt
import matplotlib.patches as patches
from AI_class import AiDetector
import numpy as np

class MultiCategoryLines:
    def __init__(self):
        self.categories = {}

    def add_category(self, name, numbers):
        self.categories[name] = numbers

    def plot(self):
        plt.figure(figsize=(10, 6))

        for category, numbers in self.categories.items():
            plt.plot(numbers, label=category)

        plt.title('График категорий')
        plt.grid(True)
        plt.show()


class SingleCategoryLine:
    def __init__(self, name):
        self.name = name
        self.numbers = []

    def add_number(self, number):
        self.numbers.append(number)

    def plot(self):
        plt.figure(figsize=(10, 6))
        plt.plot(self.numbers, label=self.name)
        plt.legend()
        plt.title(f'График категории: {self.name}')
        plt.grid(True)
        plt.show()


class SingleCategoryRectangle:
    def __init__(self, name):
        self.name = name
        self.number = None

    def set_number(self, number):
        self.number = number

    def plot(self, figsize=(8, 6), color='skyblue', alpha=0.7):
        fig, ax = plt.subplots(figsize=figsize)

        rect_height = self.number
        rect_width = 1

        rectangle = patches.Rectangle(
            (0, 0), rect_width, rect_height,
            linewidth=2, edgecolor='darkblue',
            facecolor=color, alpha=alpha
        )
        ax.add_patch(rectangle)

        ax.set_xlim(-0.5, 1.5)
        ax.set_ylim(0, rect_height * 1.1)  # +10% отступ сверху

        # Подписи
        ax.set_title(f'Число "{self.name}": {self.number}', fontsize=14, pad=20)
        ax.text(0.5, rect_height / 2, str(self.number),
                ha='center', va='center', fontsize=20, fontweight='bold')

        ax.set_xticks([])
        ax.set_yticks([])

        plt.tight_layout()
        plt.show()


class MultiCategoryRectangles:
    def __init__(self):
        self.categories = {}

    def add_category(self, name, number):
        self.categories[name] = number

    def plot_vertical(self, figsize=(12, 8), colors=None):
        fig, ax = plt.subplots(figsize=figsize)

        if colors is None:
            colors = plt.cm.Set3(np.linspace(0, 1, len(self.categories)))

        max_value = max(self.categories.values())
        normalized_values = {k: v / max_value for k, v in self.categories.items()}

        for i, (category, value) in enumerate(self.categories.items()):
            norm_value = normalized_values[category]

            rect = patches.Rectangle(
                (i * 1.2, 0), 0.8, norm_value * 0.9,
                facecolor=colors[i % len(colors)],
                edgecolor='black', linewidth=2,
                alpha=0.8
            )
            ax.add_patch(rect)

            ax.text(i * 1.2 + 0.4, norm_value * 0.9 + 0.05,
                    f'{value}', ha='center', va='bottom',
                    fontsize=12, fontweight='bold')

            ax.text(i * 1.2 + 0.4, -0.05, category,
                    ha='center', va='top', fontsize=11, rotation=45)

        ax.set_xlim(-0.5, len(self.categories) * 1.2 - 0.2)
        ax.set_ylim(-1, 1.1)
        ax.set_title('Сравнение категорий', fontsize=16, pad=20)
        ax.axis('off')

        plt.tight_layout()
        plt.show()

    def plot_horizontal(self, figsize=(12, 8), colors=None):
        fig, ax = plt.subplots(figsize=figsize)

        if colors is None:
            colors = plt.cm.Pastel1(np.linspace(0, 1, len(self.categories)))

        categories = list(self.categories.keys())
        values = list(self.categories.values())
        max_value = max(values)

        # Рисуем горизонтальные полосы
        for i, (category, value) in enumerate(self.categories.items()):
            # Прямоугольник (полоса)
            rect = patches.Rectangle(
                (0, i), value / max_value * 0.9, 0.6,
                facecolor=colors[i % len(colors)],
                edgecolor='black', linewidth=2,
                alpha=0.8
            )
            ax.add_patch(rect)

            # Подпись значения
            ax.text(value / max_value * 0.9 + 0.05, i + 0.3,
                    f'{value}', ha='left', va='center',
                    fontsize=11, fontweight='bold')

            # Подпись категории
            ax.text(-0.1, i + 0.3, category,
                    ha='right', va='center', fontsize=11)

        # Настройки графика
        ax.set_xlim(0, 1.2)
        ax.set_ylim(-0.5, len(categories))
        ax.set_title('Сравнение категорий (горизонтальное)', fontsize=16, pad=20)
        ax.axis('off')

        plt.tight_layout()
        plt.show()

    def plot_grouped(self, figsize=(14, 8)):

        fig, ax = plt.subplots(figsize=figsize)

        categories = list(self.categories.keys())
        values = list(self.categories.values())

        # Рисуем прямоугольники с реальными размерами
        max_height = max(values)
        bar_width = 0.6
        spacing = 0.4

        for i, (category, value) in enumerate(self.categories.items()):
            x_pos = i * (bar_width + spacing)

            # Прямоугольник
            rect = patches.Rectangle(
                (x_pos, 0), bar_width, value,
                facecolor=plt.cm.tab10(i % 10),
                edgecolor='black', linewidth=2,
                alpha=0.7
            )
            ax.add_patch(rect)

            # Подпись значения
            ax.text(x_pos + bar_width / 2, value + max_height * 0.02,
                    f'{value}', ha='center', va='bottom',
                    fontsize=12, fontweight='bold')

            # Подпись категории
            ax.text(x_pos + bar_width / 2, -max_height * 0.05, category,
                    ha='center', va='top', fontsize=11)

        # Настройки графика
        ax.set_xlim(-spacing, len(categories) * (bar_width + spacing) - spacing)
        ax.set_ylim(0, max_height * 1.15)
        ax.set_title('Сравнение категорий (абсолютные значения)', fontsize=16, pad=20)
        ax.axis('off')

        plt.tight_layout()
        plt.show()


def get_text(name='a.txt'):
    category = ''
    texts = {}
    with open(name, 'r', encoding='utf-8') as file:
        for text in file.readlines():
            if text == '\n':
                pass
            elif text[0] == '!':
                category = text[13:].replace('\n', '')
                texts[category] = []

            else:
                texts[category].append(text)
    return texts


def AI_Analys(detector, texts):
    category_nums = {}
    category_mid_num = {}
    for key in texts.keys():
        category_nums[key] = []
        for text in texts[key]:
            prediction, confidence = detector.predict_text(text)
            if prediction == 'AI':
                confidence *= -1
            category_nums[key].append(confidence)
        category_mid_num[key] = sum(category_nums[key]) / len(category_nums[key])
    return category_mid_num, category_nums


def multiLines(category_nums):
    print('do multi category, multi num')
    multi_data = MultiCategoryLines()
    for category, nums in category_nums.items():
        print(category, nums)
        multi_data.add_category(category, nums)

    multi_data.plot()

def oneLine(category, nums):
    print('do one category, multi num')
    visualizer = SingleCategoryLine(category)
    for num in nums:
        visualizer.add_number(num)

    visualizer.plot()

def multiRectangles(category_mid_num):
    print('do multi category, one num')
    multi_data = MultiCategoryRectangles()
    for category, num in category_mid_num.items():
        multi_data.add_category(category, num)

    multi_data.plot_vertical()

def oneRectangle(category, num):
    print('do one category, one num')
    visualizer = SingleCategoryRectangle(category)
    visualizer.set_number(num)

    visualizer.plot(color='lightblue')



if __name__ == '__main__':
    detector = AiDetector()
    text = get_text()
    category_mid_num, category_nums = AI_Analys(detector, text)
    print(category_mid_num)
    print(category_nums)
    multiLines(category_nums)
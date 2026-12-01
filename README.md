# Drum Sorter

[English](#english) | [Русский](#русский)

## English

Drum Sorter is a Windows command-line tool that organizes drum samples into five folders: clap, closed hi-hat, kick, open hi-hat, and snare. A convolutional neural network built with PyTorch classifies each WAV file using a log-power spectrogram.

### Quick start

Use Python 3.13 on Windows. From the project root, run:

```powershell
py -3.13 -m pip install -r program/requirements.txt
py -3.13 program/main.py
```

1. Copy your WAV files into `for_sorting/` in the project root. Create the folder if needed.
2. Select **4** in the menu. The tool scans the folder recursively and moves the files into `sorted/clap/`, `sorted/closed_hat/`, `sorted/kick/`, `sorted/open_hat/`, or `sorted/snare/`.
3. Check the results in `sorted/`. The tool sends everything left in `for_sorting/` to the Windows Recycle Bin after sorting.

Keep the trained model at `program/drum_model.pt`. Sorting runs on the CPU and works without the training dataset. Keep copies of the input files because sorting moves them.

### Training and visualization

Menu options **1** and **2** display spectrograms from the dataset. Option **3** trains the model and plots training and validation metrics. These options require `dataset/samples/` with the audio files, `dataset/samples_metadata.csv`, and `dataset/samples_types.csv`. Training uses CUDA when available and otherwise runs on the CPU.

## Русский

Drum Sorter - консольная программа для Windows, которая раскладывает сэмплы ударных по пяти папкам: хлопки, закрытые хай-хэты, бас-барабаны, открытые хай-хэты и малые барабаны. Свёрточная нейросеть на PyTorch определяет класс каждого WAV-файла по логарифмической спектрограмме мощности.

### Быстрый запуск

Понадобится Python 3.13 на Windows. Выполни команды из корня проекта:

```powershell
py -3.13 -m pip install -r program/requirements.txt
py -3.13 program/main.py
```

1. Скопируй WAV-файлы в папку `for_sorting/` в корне проекта. Если папки ещё нет, создай её.
2. Выбери пункт **4** в меню. Программа проверит папку и её подпапки и переместит файлы в `sorted/clap/`, `sorted/closed_hat/`, `sorted/kick/`, `sorted/open_hat/` или `sorted/snare/`.
3. Проверь результат в папке `sorted/`. После сортировки оставшееся содержимое `for_sorting/` отправится в корзину Windows.

Готовая модель должна лежать в `program/drum_model.pt`. Сортировка работает на процессоре и не требует обучающего датасета. Сохрани копии входных файлов, поскольку программа их перемещает.

### Обучение и просмотр спектрограмм

Пункты меню **1** и **2** показывают спектрограммы из датасета. Пункт **3** запускает обучение и строит графики метрик для обучающей и валидационной выборок. Для этих пунктов нужны аудиофайлы в `dataset/samples/` и файлы `dataset/samples_metadata.csv` и `dataset/samples_types.csv`. Для обучения программа использует CUDA при её наличии или запускает вычисления на процессоре.

# Запуск проекта на Windows

## Требования

- Windows 10/11;
- Docker Desktop;
- WSL 2 backend (в Docker Desktop: Settings → General → Use the WSL 2 based engine);
- WSL-дистрибутив Ubuntu.

## Подготовка

1. Распакуйте `ap-physicalai-1-markov.zip` в папку пользователя.
2. Запустите Docker Desktop и дождитесь статуса Engine running.
3. Откройте Ubuntu (WSL).
4. Перейдите в папку проекта. Например:

```bash
cd /mnt/c/Users/<имя>/Desktop/ap-physicalai-1-markov
```

5. Запустите CPU-контейнер:

```bash
bash scripts/run_container.sh --cpu
```

При первом запуске Docker скачает базовые образы и установит зависимости в образ. Это может занять время.

## Внутри контейнера

После запуска скрипт откроет терминал контейнера. Текущая рабочая папка — `/workspace`.

Проверьте параметры:

```bash
python3 train.py --help
```

Проверка создания конфигурации без обучения:

```bash
python3 train.py --exp_name config_check --num_envs 32 --max_iters 2 --learning_rate 0.001 --config_only
```

Проверка override веса награды:

```bash
python3 train.py --exp_name reward_check --num_envs 32 --max_iters 2 --reward_scale gripper_box=4.0 --config_only
```

Эта команда также проверяет, существует ли ключ `gripper_box` в фактической конфигурации среды. Если ключа нет, команда завершится с сообщением о доступных компонентах. Не записывайте эксперимент как выполненный, пока команда не завершилась успешно.

## Короткий пробный запуск

После успешной проверки конфигурации можно проверить сам цикл обучения на небольшом количестве итераций:

```bash
python3 train.py --exp_name smoke_test --num_envs 16 --max_iters 2 --save_interval 1
```

Это только проверка запуска и сохранения чекпоинта. Двух итераций недостаточно для оценки качества политики и для итоговых выводов по ЛР2.

## Остановка

Для выхода из контейнера:

```bash
exit
```

Для остановки контейнера из WSL/Ubuntu:

```bash
docker stop mujoco-sim-cpu
```

Если используется GPU-режим, он требует совместимой NVIDIA GPU, драйвера и NVIDIA Container Toolkit; обычный CPU-режим не требует NVIDIA.

# Публикация IvyAVX2 на GitHub

## Поля репозитория

- Owner: `pirelli20062`.
- Repository name: `IvyAVX2`.
- Visibility: `Public`.
- Add README: выключено.
- Add .gitignore: `No .gitignore`.
- Add license: `No license` на этапе создания пустого репозитория;
  готовые `LICENSE` (GPLv3) и `NOTICE` добавляются вместе с локальными файлами.
- Hash algorithm: SHA-1 для нового репозитория с настройками Git по умолчанию.

Описание для поля **Description**:

```text
Run AVX2/FMA/BMI x86-64 applications on AVX1 CPUs with DynamoRIO. Experimental Linux compatibility layer for Intel Ivy Bridge and Xeon E5 v2.
```

Русский вариант:

```text
Запуск AVX2/FMA/BMI-программ на процессорах с AVX1. Экспериментальный клиент DynamoRIO для Linux x86-64, Intel Ivy Bridge и Xeon E5 v2.
```

Topics: `avx2`, `avx`, `ivy-bridge`, `xeon`, `dynamorio`, `binary-translation`,
`linux`, `x86-64`, `compatibility`, `cpp`.

Технические имена библиотеки `libavx2_to_avx1.so`, конфигурации и опций сохранены.

## Первая загрузка

Создайте пустой репозиторий кнопкой **Create repository**.
README, `.gitignore` и лицензию не генерируйте на GitHub: они загружаются
вместе с проектом. Это исключает отдельный первоначальный коммит на сервере.

Если локальная папка ещё не является Git-репозиторием:

```bash
git init -b main
```

Если история уже существует, сохраните её и используйте существующую ветку.
В рабочей среде подготовки Git не распознал доступные метаданные `.git`,
поэтому локальные история, индекс и remotes здесь не проверены.
Первичная публикация выполнена через подключение GitHub; команды ниже
предназначены для обычного локального Git и последующих самостоятельных загрузок.

Добавьте подготовленные файлы из корня проекта:

```bash
git add .gitignore .editorconfig .github README.md README.ru.md CONTRIBUTING.md LICENSE NOTICE \
    CMakeLists.txt build.sh avx2_to_avx1.conf requirements-tools.txt \
    src tests bench scripts tools docs patches

git status --short
git diff --cached --stat
git diff --cached --check
git ls-files build third_party prebuilt Telemetry.log
```

Последняя команда должна вернуть пустой результат. `.gitignore` не удаляет
файлы, уже попавшие в индекс: если команда перечисляет файлы, разберите
этот список до коммита. Локальные зависимости, бинарники и логи должны остаться
на диске, но не попасть в исходный репозиторий.

Для нового репозитория с веткой `main` и без настроенного `origin`:

```bash
git commit -m "Prepare IvyAVX2 for public release"
git remote add origin https://github.com/pirelli20062/IvyAVX2.git
git push -u origin main
```

Если `origin` уже существует, сначала проверьте `git remote -v`; не заменяйте
его вслепую. Для HTTPS используйте настроенную авторизацию GitHub,
не записывайте токены в URL или файлы проекта.

## Лицензия

Выбрана **GNU GPL v3.0 only**. Правообладатель исходного кода:
**pirelli20062**, Copyright © 2026. Полные условия — в [LICENSE](../LICENSE),
уведомление об авторстве и границах лицензирования — в [NOTICE](../NOTICE).

GPLv3 разрешает использование, изменения, форки, коммерческое распространение
и повторное использование кода при соблюдении условий. Она требует сохранять
уведомления об авторских правах и лицензии и предоставлять получателям
распространяемых производных версий соответствующие исходники под GPL.
Приватные изменения сами по себе не требуют публикации.
[Текст и обзор GPLv3](https://choosealicense.com/licenses/gpl-3.0/).

Лицензия не передаёт авторские права пользователям: исходный код сохраняет
своего автора. Авторы форков сохраняют права на собственные дополнения,
но обязаны соблюдать GPL при распространении производных версий.

## Перед первым Release

1. Убедиться, что `LICENSE` и `NOTICE` включены в коммит и релизный архив.
2. Запустить workflow **Build and compare** и проверить сравнительные тесты.
3. Если публикуются бинарники, собрать их из выбранного тега и записать
   компилятор, glibc, DynamoRIO, ISA-флаги, опции и результаты тестов.
4. Добавить SHA-256 файлов, конфигурацию и инструкции запуска.
5. Для сборок с DynamoRIO приложить его лицензию и требуемые уведомления;
   исходники патчей и инструкции сборки уже находятся в проекте.
6. Не выдавать исторические бинарники v2.8 за сборку текущего состояния:
   локальный `prebuilt/BUILDINFO.txt` относится к прежней сборке.

Неизменённые зависимости и сборочные деревья из `third_party/` в Git не нужны.
Полный файл лицензий использованного комплекта DynamoRIO сохранён в
[licenses/DynamoRIO-License.txt](licenses/DynamoRIO-License.txt).

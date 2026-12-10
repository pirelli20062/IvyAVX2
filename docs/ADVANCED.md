# Расширенные заметки по запуску и разработке

> Сохранённый прежний README: история оптимизаций, примеры интеграции с Wine,
> Proton и PortProton, замеры и диагностика. Указанные версии, результаты
> интеграций и замеры относятся к прежним сессиям разработки и могут различаться
> между разделами. Актуальные требования и подтверждённый статус — в
> [README](../README.md) и [отчёте проверки](PROJECT_REVIEW.md).
> Команды выполняются из корня проекта. Файлы `prebuilt/` в исходный репозиторий
> не включаются; сначала соберите проект и DynamoRIO по основному README.

# avx2_to_avx1

Клиент DynamoRIO, который на процессорах без AVX2 (целевой: Intel Xeon E5-2697 v2,
Ivy Bridge-EP) прозрачно исполняет код, собранный с AVX2 / FMA3 / BMI1 / BMI2 /
LZCNT / MOVBE / ADX: при построении каждого базового блока «недостающие»
инструкции заменяются последовательностями AVX1/x86-64 прямо в кеше кода.

```
drrun -c build/libavx2_to_avx1.so [опции клиента] -- ./program args...
```

## Статус (читать обязательно)

| Что | Состояние |
|---|---|
| Трансляция AVX2 int, FMA3, BMI1/2, LZCNT, MOVBE, ADX, gather, CPUID | реализовано, см. [INSTRUCTIONS.md](INSTRUCTIONS.md) |
| Модульные тесты: 9 450 форм инструкций × 24 входа, побитно | проходят (эталон: настоящее AVX2-железо) |
| Фаззер циклов (все ymm живы, до 90 инструкций в теле) | 26/26 ctest; при разработке ~3900 случайных циклов × 3 режима без расхождений |
| Точность исключений, сигналы, 32 потока, fork | тесты проходят |
| Реальные программы | zstd (`-march=haswell`): сжатие бит-в-бит; numpy 2.5 (AVX2-ядра, argsort/сортировки/FFT/BLAS); Node.js 22 с нагрузкой на JIT V8; Python 3.12 |
| **Запуск на настоящем Ivy Bridge** | **не проводился**: у автора сборки не было такого CPU. Вместо этого: режим `-verify` (в блоке не остаётся ни одной непереведённой инструкции) и `avx2scan` по самому клиенту (0 инструкций AVX2/BMI) |
| Сравнение с Intel SDE | не проводилось (SDE недоступен при сборке); каркас тестов принимает `--ref "sde64 -hsw --"` |
| Сборка DynamoRIO из исходников | сценарий есть, но проверена только сборка с бинарным релизом 11.3.0 (`--dr-prebuilt`) |
| Интеграция llama.cpp / ffmpeg / OpenCV | не проверялась |
| `-rsb_returns` (v2.9, патч DynamoRIO: возвраты через аппаратный RSB) | экспериментально, по умолчанию выключено (`A2A_RSB=1`); см. «Скорость DynamoRIO» |
| Фаза 4 (расщеплённые ymm между блоками, макро-замены ядер, генерируемые stub'ы) | реализованы только кеш старших половин внутри блока и peephole-идиомы; остальное нет, см. [DESIGN.md](DESIGN.md) §9 |

## Сборка (Kubuntu / Ubuntu LTS)

```bash
sudo apt install build-essential cmake ninja-build git python3 python3-pip \
     zlib1g-dev libunwind-dev libsnappy-dev liblz4-dev
./build.sh                  # DynamoRIO из исходников GitHub + клиент + тесты
./build.sh --dr-prebuilt    # то же, но с официальным бинарным релизом DynamoRIO
./build.sh --dr /path/to/DynamoRIO   # уже имеющийся DynamoRIO
```

Результат: `build/libavx2_to_avx1.so`, обёртка `build/a2a-run`, тесты `build/tests`,
бенчмарки `build/bench`.

Тесты. На машине с AVX2 эталон считается нативно; на целевом Ivy Bridge нужен SDE:

```bash
./build.sh --test                           # хост с AVX2
./build.sh --test --ref "sde64 -hsw --"     # Ivy Bridge + Intel SDE
```

## Опции клиента

| Опция | По умолчанию | Смысл |
|---|---|---|
| `-fma_mode fast\|exact` | `fast` | `fast`: `vmul`+`vadd` (два округления); `exact`: побитно точный программный FMA (медленно) |
| `-cpuid_mode native\|spoof\|mask\|auto` | `native` | политика CPUID, см. ниже |
| `-cpuid_libc_spoof` | выкл | в режиме `spoof` показывать AVX2 и glibc (`ld.so`, `libc.so`); по умолчанию glibc видит настоящий CPU |
| `-no_hide_fsgsbase` | выкл | не скрывать FSGSBASE (AT_HWCAP2 и CPUID 7.EBX[0]); по умолчанию скрыт ради Wine |
| `-conf <файл>` | рядом с `.so` | `avx2_to_avx1.conf` для режима `auto` |
| `-liveness none\|scan\|abi` | `scan` | анализ живости на выходе из блока; `abi` быстрее, но предполагает SysV ABI на `call`/`ret` |
| `-lookahead N` | 48 | бюджет декодирования за концом блока |
| `-stats` | выкл | счётчики замен по опкодам (на этапе трансляции) |
| `-profile` | выкл | инлайн-счётчики исполнения по опкодам (замедляет) |
| `-trace_unhandled` | выкл | сообщать о непереводимых инструкциях (адрес, модуль, байты, мнемоника) |
| `-unhandled pass\|abort\|ud2` | `pass` | что делать с непереводимой инструкцией |
| `-verify` | выкл | проверять каждый блок: не осталось ли инструкций, которых нет на Ivy Bridge |
| `-dump_blocks` | выкл | дизассемблировать каждый переписанный блок в stderr |
| `-no_inplace` | выкл | только перезапускаемые последовательности (см. DESIGN §5) |
| `-no_hi_cache`, `-no_lazy_spill`, `-no_emul_markers` | выкл | отключение оптимизаций/меток эмуляции |
| `-no_loop_park`, `-no_lazy_ymm`, `-no_hoist` | выкл | отключение оптимизаций v2: парковки спиллов в циклах, ленивой сборки ymm, выноса констант цикла |
| `-debug_native_ops a,b` | пусто | отладка на хосте с AVX2: не переводить перечисленные опкоды (бисекция расхождений) |

### CPUID

* `native` — CPUID не трогается. Программы с рантайм-диспетчеризацией сами выберут
  SSE/AVX-ветки; это всегда быстрее трансляции. glibc `ld.so` не возьмёт
  `glibc-hwcaps/x86-64-v3`. Код, скомпилированный жёстко под AVX2 (без проверок),
  транслируется в любом режиме.
* `spoof` — дополнительно сообщаются AVX2, BMI1, BMI2 (лист 7), FMA, MOVBE (лист 1),
  LZCNT/ABM (лист 0x80000001); всё, чего клиент не эмулирует (AVX-512, SHA, VAES…),
  скрывается. Нужен программам, которые проверяют CPUID и отказываются стартовать.
  С v2.3 CPUID, выполненный внутри glibc (`ld-linux*.so`, `libc.so*`), получает
  набор Ivy Bridge: glibc остаётся на своих SSE2/AVX-вариантах `memcpy/strlen/...` и не
  берёт `glibc-hwcaps/x86-64-v3` (раньше они шли через трансляцию и были медленнее
  родных). Само приложение видит AVX2. Вернуть старое поведение: `-cpuid_libc_spoof`.
* `mask` — отчёт CPUID урезается до набора Ivy Bridge (для тестов на новых CPU).
* `auto` — режим берётся из `avx2_to_avx1.conf` по имени процесса; по умолчанию `native`.

Если программа под `native` падает с `SIGILL` или пишет «requires AVX2»:
`-trace_unhandled` покажет, что именно не переведено; если дело в проверке CPUID —
добавьте строку `<имя процесса> spoof` в `avx2_to_avx1.conf` (или `-cpuid_mode spoof`).
XGETBV не перехватывается (ОС на Ivy Bridge уже включает состояние YMM).

## Рекомендуемый запуск многопоточного приложения (llama.cpp и подобные)

```bash
drrun -vm_size 1G -no_enable_reset \
      -c build/libavx2_to_avx1.so -liveness abi -- ./llama-cli -m model.gguf -t 12 ...
```

* `-liveness abi` — главный рычаг скорости для кода, сгенерированного компилятором
  (убирает сохранение временных ymm в циклах). Не использовать с рукописным
  ассемблером, имеющим собственные соглашения о вызовах; при странном поведении
  первым делом вернуться к `-liveness scan`.
* `-no_enable_reset` — запрещает DR «сбрасывать» кеш с переносом потоков посреди
  фрагмента; это единственная ситуация, где неперезапускаемые (`in-place`)
  последовательности могли бы дать неверный результат (DESIGN §5).
* `-vm_size 1G` — это значение DynamoRIO по умолчанию для x86-64; указывать не обязательно.
* Опции DR, влияющие на скорость/безопасность: `-thread_private` (кеши на поток: меньше
  блокировок, больше памяти и прогрева), `-shared_bbs/-shared_traces` (по умолчанию
  включены, оптимальны для многих потоков), `-disable_traces` (медленнее в горячих
  циклах; полезно только для диагностики), `-max_bb_instrs N` (короче блоки — хуже
  анализ живости), `-no_hw_cache_consistency` (ускоряет, но ломает JIT/самомодифицирующийся
  код — только для заведомо статичного кода), `-follow_children` (по умолчанию включён:
  `fork/exec` остаются под клиентом).
* Профилирование: `-stats` покажет, какие опкоды вообще встречаются, `-profile` — какие
  исполняются чаще всего; `tools/avx2scan.py ./binary` — статическая гистограмма по ELF
  и его зависимостям.

## Если программа упала («internal crash at PC ...»)

Сначала определите, **где** упало: DynamoRIO подписывает сообщение именем клиента
(«avx2_to_avx1 internal crash»), даже если адрес лежит в самом DynamoRIO. `Base:` в
сообщении — адрес загрузки `libdynamorio.so`, а не клиента:

```bash
DR=third_party/DynamoRIO-Linux-11.3.0-1
off=$(( PC - BASE ))      # из сообщения
addr2line -f -i -e $DR/lib64/release/libdynamorio.so.debug $(printf 0x%x $((0x71000000 + off)))
```

Если строка указывает в `core/...` — это DynamoRIO, иначе — клиент. Сбои *в клиенте* при
трансляции с v2.2 перехватываются и печатаются так:

```
avx2_to_avx1: INTERNAL ERROR in basic-block translation (stage: translate)
  block 0x... libggml-cpu.so+0x1234
  instruction 0x...: c4 e2 7d 58 ... | vpbroadcastd ...
```

Чтобы найти виновную оптимизацию клиента, повторите запуск с опциями по очереди:
`-no_lazy_ymm`, `-no_loop_park`, `-no_hoist`, все вместе плюс `-no_lazy_spill` (режим v1).
Чтобы проверить DynamoRIO без клиента: `drrun -- программа`.

Отладочная сборка DynamoRIO (`drrun -debug`) с *любым* клиентом, подгружающим libc
приватно (наш, `samples/libbbcount.so`), останавливается при старте второго потока на
проверке «internal isa mode error» (`decode_shared.c:261`, вызов из
`privload_set_pthread_tls_fields`). Это проверка, которой нет в релизной сборке, а не ошибка
клиента; для диагностики сбоев используйте релизную сборку и `addr2line` выше.

### LM Studio (Electron)

Оба присланных сбоя (`PC − Base` = `0x96814` и `0x966ba`) находятся в DynamoRIO:
`core/vmareas.c: remove_fraglist_entry()` ← `vm_area_remove_fragment()`. Это удаление
фрагментов из кеша кода, которое запускается, когда приложение освобождает или
переписывает исполняемую память (JIT V8 в Electron делает это постоянно). Нагрузочный тест
с V8 (`node --stress-compaction --stress-flush-code`, 6 потоков, создание и выбрасывание
кода) под клиентом v2.3 проходит; сам LM Studio при сборке проверить было нельзя. Порядок
проверки на вашей машине:

```bash
drrun -- lm-studio --no-sandbox                                   # 1. DynamoRIO без клиента
drrun -c build/libavx2_to_avx1.so -- lm-studio --no-sandbox       # 2. клиент, без -vm_size/-no_enable_reset
drrun -disable_traces -c build/libavx2_to_avx1.so -- lm-studio --no-sandbox   # 3. без трасс
```

Если падает уже (1) — это ошибка DynamoRIO на этой программе, её надо обходить на его
стороне (issue в DynamoRIO с этим сообщением и версией). Для инференса вместо транслятора
быстрее собрать llama.cpp/ollama нативно (`-DGGML_NATIVE=ON` на самой машине даст AVX-ветку).

## Почему Geekbench под клиентом медленнее нативного и что с этим делать

Транслированный AVX2 не может обогнать родную SSE/AVX-ветку той же программы: лучшее,
что получается, — паритет (ядра `q4dot`, `axpy`, `dot_i8` в `bench/`, набор `bench/suite.c`).
Поверх перевода инструкций всегда есть цена самого DynamoRIO (кеш кода, поиск цели на
каждом `ret`/косвенном вызове), на C++-коде она бывает 10–50 %. Чтобы понять, какая часть
потерь чья, запустите:

```bash
scripts/where_time_goes.sh $DR/bin64/drrun build/libavx2_to_avx1.so \
    ./geekbench_x86_64 ./geekbench_avx2 "-cpuid_mode spoof"
```

Скрипт печатает баллы в четырёх конфигурациях: нативно; под DynamoRIO без клиента;
под клиентом без перевода; AVX2-сборка с переводом. Разница (2)−(1) — цена DynamoRIO (на
неё клиент не влияет), (3)−(2) — инфраструктура клиента, (4)−(3) — перевод инструкций. Если
(2) уже ниже цели, цель недостижима никаким ускорением перевода. Для (4) добавьте
`-profile` — клиент напечатает, какие переведённые инструкции исполнялись чаще всего.

Что изменилось в v2.3 для таких программ: убраны drreg и drx (каждый блок программы
строился медленнее, даже без перевода; на Python ~25 % времени), glibc больше не уходит на
транслируемые AVX2-строковые функции в режиме `spoof`, gather переписан без drx.

## Скорость DynamoRIO

Замеры на `bench/mtbench.c` (2 потока; 256 разных целей косвенного вызова, рекурсия, qsort —
то, на чём DynamoRIO теряет больше всего: каждый `ret` и косвенный `call/jmp` ищет цель в
хеш-таблице), на `bench/suite.c` и на интерпретаторе Python (много кода, короткий прогон).
ВМ с 2 vCPU, минимум из 3 запусков, мс / с:

| Конфигурация | mtbench | suite | Python |
|---|---|---|---|
| нативно | 105 | 97 | 0.29 |
| DynamoRIO по умолчанию | 184 | 98 | 0.99 |
| `-trace_threshold 20` | 179 | 97 | 0.86 |
| `-unsafe_ignore_eflags -trace_threshold 20` | **155** | 97 | **0.88** |

* `-unsafe_ignore_eflags` — поиск цели косвенного перехода не сохраняет и не
  восстанавливает EFLAGS (в стоковом DynamoRIO 11.3 этот режим не работал на x86-64:
  исправлено в `patches/dynamorio-11.3-avx2_to_avx1.patch` — порядок меток в патч-листе IBL и
  восстановление `rax` перед выходом из трассы). Отличие от железа: флаги сразу после `ret`,
  косвенного `call`/`jmp` не сохраняются. По ABI x86-64 флаги через вызовы/возвраты не живут,
  компиляторы на это не полагаются; рукописный ассемблер — теоретически может. Тесты, numpy,
  Node.js (V8 со сбросом JIT-кода), Wine проходят; единственное наблюдаемое отличие — флаги в
  контексте сигнала, если fault случился до первой инструкции, пишущей флаги, после косвенного
  перехода. Работает только с исправленным `libdynamorio.so`.
* `-trace_threshold 20` (по умолчанию 50) — трассы строятся раньше; для коротких прогонов с
  большим количеством кода (Geekbench) это быстрее, `200` заметно медленнее.
* Не помогли или вредны: `-thread_private` (медленнее), `-shared_*_ibt_tables` (без изменений),
  `-disable_traces` (Python быстрее, циклы медленнее на 30 %), `-max_trace_bbs 512`.
  `-bb_ibl_targets` ускоряет, но **ломает Node.js** — не использовать. `-inline_*_ibl`,
  `-speculate_last_exit` в DynamoRIO 11.3 x86-64 не работают.

`scripts/a2a-run` (Linux-программы) по умолчанию добавляет `-unsafe_ignore_eflags`
(`A2A_SAFE=1` убирает). `-trace_threshold 20` — только вручную через `A2A_DR_OPTS`: в одном из
прогонов Node.js с ним не завершился, Alan Wake 2 с ним (или с `-vm_base`) зависал на старте.
`scripts/a2a-wine` по умолчанию запускает с одним `-no_enable_reset` — это проверенная на играх
конфигурация. Для Wine `-unsafe_ignore_eflags` нельзя: Wine восстанавливает полный контекст
потока (с флагами) и уходит косвенным переходом.

```bash
scripts/a2a-run -cpuid_mode spoof -- ./geekbench_avx2
```

### Экспериментально: `-rsb_returns` (возвраты через аппаратный стек возвратов)

Обычные инструкции DynamoRIO исполняет нативно из своего кеша кода; основная потеря — на
переходах. Каждый `ret` под DynamoRIO превращается в поиск по хеш-таблице и **один общий**
косвенный `jmp` на всю программу, поэтому процессор теряет предсказание возвратов (RSB), а на
Ivy Bridge и предсказание косвенных переходов слабее, чем на новых ядрах.

`-rsb_returns` (только в исправленном `libdynamorio.so`, выключено по умолчанию):

* транслированный `call` делает настоящий `call` — процессор запоминает точку возврата в RSB;
  в таблицу потока (128 КБ сразу после TLS-страницы, индекс — младшие 16 бит `rsp`)
  записывается пара {адрес возврата программы → точка возврата в кеше};
* транслированный `ret` сверяет цель с ключом записи и при совпадении делает настоящий `ret`
  в кеш (его предсказывает RSB), затем прямой связанный переход на адрес возврата;
  несовпадение (longjmp, исключения, корутины, подмена адреса возврата) — обычный путь DR;
* всё без изменения флагов; адрес возврата на стеке программы прежний (одна 64-битная запись
  вместо двух 32-битных у стокового DR — заодно работает store-forwarding);
* при сбросе кода (JIT, `dlclose`, запись в исполняемую память) ключи таблицы стираются;
  сигнал временно отключает быстрый путь в прерванном фрагменте (иначе доставка могла бы
  задерживаться); прерывание посреди последовательности транслируется в точное состояние
  программы (`translate.c`, роли инструкций в `note`);
* включает `-disable_traces` и `-no_enable_reset` (трассы и сброс кеша с этой схемой пока
  несовместимы).

Проверено: 26/26 ctest, стресс (сигналы 5 кГц + потоки + longjmp + исключения C++ +
swapcontext + JIT-перезапись + dlopen/dlclose, 30+ прогонов, в т.ч. отладочной сборкой DR),
Python, Node.js, Wine. Скорость на тестовой ВМ (современный Xeon, у него хороший предсказатель
косвенных переходов, поэтому выигрыш здесь меньше, чем ожидается на Ivy Bridge), мс:

| тест | нативно | DR по умолчанию | `-disable_traces` | `-rsb_returns` |
|---|---|---|---|---|
| вызовы f/g (`call`/`ret`) | 207 | 841 | 1190 | **553** |
| косвенный вызов, 1 цель | 86 | 317 | 515 | **228** |
| косвенный вызов, 8 случайных целей | 507 | 748 | **730** | 828 |
| рекурсия fib | 38 | **98** | 142 | 132 |
| Python, 4 потока | 5.3 с | **8.8 с** | 12.0 с | 13.0 с |

Итог: где много вызовов/возвратов — заметно быстрее, где горячий код живёт в трассах —
медленнее. Проверьте на своей нагрузке:

```bash
scripts/a2a-run -cpuid_mode spoof -- ./geekbench_avx2                 # как сейчас
A2A_NOTRACES=1 scripts/a2a-run -cpuid_mode spoof -- ./geekbench_avx2  # без трасс
A2A_RSB=1 scripts/a2a-run -cpuid_mode spoof -- ./geekbench_avx2       # новый режим
A2A_RSB=1 <запуск через a2a-wine / Steam / PortProton>               # то же для Wine
```

## Steam

**Windows-игры (Proton).** Proton запускает игру командой `wine64 … steam.exe` внутри
контейнера Steam Linux Runtime (pressure-vessel), куда по умолчанию виден только домашний
каталог. `scripts/make_steam_proton.sh` делает рядом с установленным Proton отдельный
инструмент совместимости — символьные ссылки на исходный Proton и изменённый скрипт `proton`
(три строки: если задан `A2A_WRAP`, `wine64` игры запускается через `scripts/a2a-wine`):

```bash
scripts/make_steam_proton.sh ~/.steam/steam/steamapps/common/"Proton 10.0"
# перезапустить Steam; в свойствах игры -> Совместимость выбрать "Proton 10.0 + avx2_to_avx1"
```

Параметры запуска игры (одной строкой):

```
PRESSURE_VESSEL_FILESYSTEMS_RO=/путь/к/avx2_to_avx1 A2A_WRAP=/путь/к/avx2_to_avx1/scripts/a2a-wine A2A_LOG=/tmp/a2a-wine.log %command%
```

`PRESSURE_VESSEL_FILESYSTEMS_RO` делает каталог транслятора видимым в контейнере. Нужен
исправленный DynamoRIO (`scripts/install_patched_dynamorio.sh`) и клиент v2.8+: в контейнере
glibc 2.31, а клиент, собранный на свежем дистрибутиве, раньше требовал glibc 2.38
(`__isoc23_strtol`; теперь `src/compat_glibc.c`). Подготовка префикса (`wineboot`) идёт без
транслятора, под DynamoRIO — только процесс игры. Ограничения те же, что у PortProton:
только 64-битные игры, `-unsafe_ignore_eflags` для Wine не использовать.

**Нативные Linux-игры.** `/путь/к/avx2_to_avx1/scripts/a2a-run -cpuid_mode spoof -- %command%`
в параметрах запуска работает, если игра запускается без контейнера. Если Steam запускает её
через Steam Linux Runtime, `%command%` начинается с запуска контейнера, и DynamoRIO пришлось бы
идти через bubblewrap — так не делать.

## PortProton / Wine

Проверено на Wine 9.0 (Ubuntu 24.04): тестовая 64-битная Windows-программа с AVX2/FMA/BMI2
(`vpmulld/vpaddd ymm`, `vfmadd231pd`, `shlx`) под клиентом даёт тот же результат, что
нативно, `-profile` показывает переведённые инструкции. Реальная игра с DXVK не проверялась.

**Обязательно: исправленный DynamoRIO.** Стандартный DynamoRIO 11.3 теряет поток, когда
Wine ставит базу GS на TEB через `arch_prctl(ARCH_SET_GS)` (сообщения «Cannot correctly
handle received signal 11 ... native thread»). Патч `patches/dynamorio-11.3-avx2_to_avx1.patch`
эмулирует `ARCH_SET_GS/GET_GS` без системного вызова (ссылки приложения на `gs:` DynamoRIO
и так переписывает). Готовая библиотека — `prebuilt/dynamorio/libdynamorio.so`:

```bash
scripts/install_patched_dynamorio.sh third_party/DynamoRIO-Linux-11.3.0-1      # установить
scripts/install_patched_dynamorio.sh third_party/DynamoRIO-Linux-11.3.0-1 --restore
```

Для остальных программ патч ничего не меняет (тесты проходят с обеими версиями).
Клиент также скрывает от приложения FSGSBASE (бит в AT_HWCAP2 и CPUID 7.EBX[0]): иначе
Wine переключал бы базы FS/GS инструкциями `wrfsbase/wrgsbase` в обход DynamoRIO
(отключить: `-no_hide_fsgsbase`).

**Подключение к PortProton.** Игра запускается функцией `pw_run` командой
`"${WINELOADER}" игра.exe`, по умолчанию внутри контейнера Steam Runtime (pressure-vessel),
куда путь к DynamoRIO может не попасть. Перед запуском вызывается `add_in_start_portwine`
из `.ppdb`-файла игры. Рядом с `game.exe` откройте/создайте `game.exe.ppdb` и добавьте:

```bash
export PW_USE_RUNTIME="0"      # без контейнера Steam Runtime
add_in_start_portwine () {
    export A2A_REAL_WINE="$WINELOADER"
    export WINELOADER="/путь/к/avx2_to_avx1/scripts/a2a-wine"
    export A2A_LOG="$HOME/a2a-wine.log"            # необязательно
}
```

`scripts/a2a-wine` запускает настоящий wine через
`drrun -no_enable_reset -c libavx2_to_avx1.so -cpuid_mode spoof`. Предупреждения
«preloader: Warning: failed to reserve range 0000000000110000-0000000068000000» — память самого
DynamoRIO в нижних адресах; Alan Wake 2 с ними работает. `A2A_DR_OPTS="-no_enable_reset -vm_base
0x400000000 -no_vm_base_near_app"` их убирает, но с этим Alan Wake 2 зависал. (если wine — скрипт, то
через его интерпретатор). Опции: `A2A_DR_OPTS`, `A2A_OPTS`; `A2A_DISABLE=1` — без транслятора.

Ограничения: только 64-битные игры (32-битный код WoW64 DynamoRIO на Linux не поддерживает);
все процессы Wine (wineserver, services.exe, ...) тоже идут под DynamoRIO — запуск
медленнее (тестовая программа: 0.4 с → 3 с). Flatpak-версии PortProton нужен доступ к
каталогу: `flatpak override --user --filesystem=/путь/к/avx2_to_avx1 ru.linux_gaming.PortProton`.

## Если игра падает: как снять лог

`A2A_DIAG=1` включает режим диагностики в `scripts/a2a-wine` и `scripts/a2a-run`. Каждый
запуск пишет один файл `~/a2a-logs/<игра>.exe-<дата>-<pid>.log` (каталог меняется через
`A2A_LOGDIR`). В файле:

* система, CPU и его флаги, контрольные суммы `libdynamorio.so` и клиента, все опции,
  переменные окружения Wine/Proton/DXVK/PortProton;
* сообщения DynamoRIO (`-stderr_mask 15`: внутренние сбои с регистрами, предупреждения) и
  клиента (`-trace_unhandled`: инструкции, которые транслятор не умеет переводить);
* для Wine — `WINEDEBUG=+seh,+loaddll,err+all`: исключения Windows с адресами, какие DLL
  загружены и откуда, ошибки Wine (`A2A_WINEDEBUG` меняет набор каналов);
* вывод всех процессов игры и код завершения (`exit: 139 (killed by SIGSEGV)` и т.п.).

Логи больше 100 МБ обрезаются до первых 20 и последних 60 МБ. Предупреждение
`symbol lookup error: libdrmgr.so undefined symbol __memcpy_chk` безвредно.

**PortProton** — в `.ppdb` игры, рядом с остальными `export` в `add_in_start_portwine`:

```bash
    export A2A_DIAG=1
```

**Steam (Proton)** — в параметрах запуска (вместо `A2A_LOG=...`):

```
PRESSURE_VESSEL_FILESYSTEMS_RO=/путь/к/avx2_to_avx1 A2A_WRAP=/путь/к/avx2_to_avx1/scripts/a2a-wine A2A_DIAG=1 %command%
```

**Нативная Linux-игра:**

```bash
A2A_DIAG=1 scripts/a2a-run -cpuid_mode spoof -- ./игра
```

Пришлите файл из `~/a2a-logs` (если он большой — `xz -9` его хорошо сжимает) и коротко:
что видно на экране и когда падает (сразу, на заставке, в меню, в игре).

## Утилиты

* `tools/avx2scan.py FILE...` — гистограмма инструкций, недоступных на Ivy Bridge, по
  исполняемым секциям ELF и всех его `.so` (нужен `pip install capstone`), с пометкой,
  как каждая обрабатывается клиентом (`1:1`, `split`, `seq`, `slow`, `drx` — исторически
  gather, теперь собственная последовательность, `NONE`).
* `bench/run_bench.sh <drrun> <client.so>` — микробенчмарки (см. DESIGN §8).
* `bench/suite.c` — смешанные «прикладные» нагрузки (LZ-поиск, битовый декодер, Дейкстра,
  хеш-таблица слов, трассировщик лучей, фильтры изображения, sgemm, qsort, хеши); собирается
  `-march=haswell` и `-march=ivybridge` для сравнения: `suite [ядро|all] [повторы]`.
* `scripts/install_patched_dynamorio.sh` — установка исправленного libdynamorio.so (для Wine).
* `scripts/a2a-run` — запуск Linux-программы под клиентом с быстрыми опциями DynamoRIO.
* `bench/mtbench.c` — многопоточная нагрузка на косвенные переходы (цена DynamoRIO).
* `scripts/make_steam_proton.sh` — инструмент совместимости Steam «Proton + avx2_to_avx1».
* `scripts/dr_tune.sh` — подбор опций DynamoRIO на своей машине (mtbench).
* `scripts/a2a-wine` — обёртка wine для PortProton и других лаунчеров (см. выше).
* `scripts/where_time_goes.sh` — раскладка замедления по четырём конфигурациям (см. выше).

## Структура

```
src/optable.def   таблица инструкций (X-macro) — единственный источник правды
src/client.cpp    опции, события, диспетчер, статистика, -verify
src/liveness.cpp  живость ymm и флагов, look-ahead за конец блока
src/temps.cpp     временные ymm, TLS-спиллы, восстановление состояния при fault
src/h_simd.cpp    переименования, расщепление 256→2×128, vperm*, сдвиги, broadcast
src/h_fma.cpp     FMA3 (fast)            src/h_gpr.cpp  BMI/LZCNT/MOVBE/ADX/CPUID
src/slowpath.cpp, thunk.S, softfma.cpp   точный FMA, pdep/pext
tests/            генератор тестов, harness, fault/mt/cpuid-тесты, сравнение
tools/avx2scan.py bench/  docs/DESIGN.md  docs/INSTRUCTIONS.md
```

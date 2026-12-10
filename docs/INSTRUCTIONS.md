# Поддерживаемые инструкции

Источник: `src/optable.def`. Стоимость — число вставляемых инструкций и оценка для Ivy Bridge
(uop / задержка критического пути, по таблицам Agner Fog и uops.info; на реальном Ivy Bridge
не измерялось). «+T» — нужно T временных xmm/ymm (мёртвый регистр бесплатен, иначе спилл
= `vmovups` в TLS + `vmovups` обратно). Формы xmm у «только ymm»-инструкций есть в AVX1 и не
трогаются.

## 1:1 (смена опкода, 0 дополнительных uop)

| AVX2 | замена | формы |
|---|---|---|
| vpand, vpandn, vpor, vpxor | vandps, vandnps, vorps, vxorps | ymm |
| vinserti128, vextracti128, vperm2i128, vbroadcasti128 | …f128 | все |
| vpblendd | vblendps | xmm, ymm |
| vpmaskmovd / vpmaskmovq (load и store) | vmaskmovps / vmaskmovpd | xmm, ymm |

Логические операции уходят в FP-домен (p5, +1 такт обхода при целочисленном потребителе).

## Расщепление 256 → 2×128 (только ymm-формы)

С ленивой сборкой ymm (v2) типичная цепочка расщеплённых операций стоит 2 uop на операцию
(+ маркер `nop` без порта исполнения); `vinsertf128` выполняется только при выходе ymm «наружу».

reg,reg: `vextractf128`×(число разных источников) + op + op + `vinsertf128` — обычно 5 инстр.,
5 uop, +1…2 T; с кешем старших половин 3–4. reg,mem: 4 инстр., +2 T (младшая половина читается
первой, приёмник пишется в конце).

vpabs{b,w,d}; vpacksswb, vpackssdw, vpackusdw, vpackuswb; vpadd{b,w,d,q}, vpadds{b,w},
vpaddus{b,w}; vpsub{b,w,d,q}, vpsubs{b,w}, vpsubus{b,w}; vpalignr; vpavg{b,w}; vpblendvb;
vpblendw; vpcmpeq{b,w,d,q}; vpcmpgt{b,w,d,q}; vphadd{w,d}, vphaddsw, vphsub{w,d}, vphsubsw;
vpmaddubsw, vpmaddwd; vpmax/vpmin{sb,sw,sd,ub,uw,ud}; vpmuldq, vpmuludq, vpmulhrsw, vpmulhuw,
vpmulhw, vpmulld, vpmullw; vpsadbw; vpshufb, vpshufd, vpshufhw, vpshuflw; vpsign{b,w,d};
vpslldq, vpsrldq; vpunpck{h,l}{bw,wd,dq,qdq}; vmpsadbw (imm[2:0] — младшая линия, imm[5:3] —
старшая).

Идиомы: `vpcmpeq* y,x,x` → `vcmpps y,y,y,0x0F` (1 uop); `vpsub*/vpcmpgt* y,x,x` → `vxorps` (1 uop).

Сдвиги vpsll{w,d,q}, vpsrl{w,d,q}, vpsra{w,d}: с imm8 — обычное расщепление; со счётчиком
xmm/m128 — счётчик общий для обеих половин (m128 читается один раз), 4–5 инстр.

## Специальные последовательности

| Инструкция | Замена | Инстр. / uop / T |
|---|---|---|
| vpmovsx/zx{bw,bd,bq,wd,wq,dq} ymm | `vpsrldq` + 2×pmovx + insert; mem: 2×pmovx с m64/m32/m16 | 4 / 4 / 1–2 |
| vpmovmskb r32, ymm | extract, `vpshufd 0x4E`, movmsk, `bswap`, movmsk, `lea` — без флагов | 6 / ~7 / 1 + 1 GPR |
| vmovntdqa ymm, m256 | `vmovdqa ymm` | 1 |
| vpbroadcastd/q из памяти | `vbroadcastss/sd`, `vmovddup` | 1 |
| vpbroadcastb/w из памяти | `vpinsrb/w` + unpack/shuflw/punpcklqdq (+insert) | 3–5 / 0 T |
| vpbroadcast{b,w,d,q} из регистра | `vpshufb`(нулевой индекс) / `vpshuflw` / `vpshufd` / `vpunpcklqdq` (+insert) | 1–4 |
| vbroadcastss/sd из регистра | `vshufps` / `vunpcklpd` (+insert) | 1–2 |
| vpermq / vpermpd imm8 | `vperm2f128` (+`vpermilpd`), общий случай: 2×`vperm2f128` + `vshufpd` | 1–3 / 1–3 / 0–2 |
| vpermd / vpermps | маска `vandps`+`vcvtdq2ps`+`vcmpps`, 2×(`vperm2f128`+`vpermilps`), `vblendvps` | 8 / ~10 / 2–3, lat ≈ 9 |
| vpsllvq, vpsrlvq | на линию: 2 сдвига + `vpsrldq` + `vpblendw` | xmm 4; ymm 11 |
| vpsllvd | умножение на 2^count: `vpminud`+`vpcmpeqd` (count ≤ 31), `vpslld 23`+`vpaddd [1.0f]`+`vcvttps2dq`, `vpmulld`, `vpand` | xmm 7; ymm ~17 |
| vpsrlvd, vpsravd | на линию: 4 сдвига по одному элементу + 3 `vpblendw` | xmm 12 (~17 uop); ymm 27, до 5 T |
| vgather*/vpgather* | `h_gather.cpp`: маска и индексы в TLS, поэлементные скалярные загрузки, сборка результата в xmm (`vpinsrd/q`, `vinsertf128`) | ~5 инстр. на элемент + 4–6 векторных |

## FMA3

Все 60 опкодов: vf{,n}m{add,sub}{132,213,231}{ps,pd,ss,sd}, vfmaddsub/vfmsubadd{132,213,231}{ps,pd};
xmm и ymm; третий операнд — регистр или память.

| Режим | Замена | Цена |
|---|---|---|
| fast | `vmul` + `vadd`/`vsub`/`vaddsub` (+`vxor` для nm-вариантов, +`vmovups`,`vxor` для fmsubadd) | 2–4 инстр., 0–2 T; lat 8 против 5 |
| exact | C slow path, программный FMA | ≈ 600–700 тактов на ymm-инструкцию |

## BMI1 / BMI2 / LZCNT / MOVBE / ADX

Флаги: определённые SDM флаги воспроизводятся точно, когда они живы; инструкции, не меняющие
флаги, сохраняют их (только если флаги живы).

| Инструкция | Замена | Инстр. (флаги мертвы / живы) |
|---|---|---|
| andn | `mov; not; and` | 3 |
| blsi | `mov; neg; and` (+`neg; neg; inc; dec` для CF) | 3 / 7 |
| blsmsk, blsr | `lea [s-1]; xor/and` (+`cmp; dec/inc`) | 2 / 5 |
| bextr | два сдвига через `cl`, `cmova` для start/len ≥ размера, `test` | 12–14 |
| bzhi | `movzx` индекса + `and` с маской из таблицы (CF мёртв, источник — регистр); иначе маска через `shl cl`, `cmova` | 2–3 / 14 |
| tzcnt | `bsf; cmovz [const]` (+`test; bt`) | 2 / 4 |
| lzcnt | `bsr; cmovz [const]; xor` (+`bt`) | 3 / 4 |
| sarx, shlx, shrx | флаги мертвы и rcx свободен: `mov; [mov ecx,cnt]; shift cl`; иначе через xmm: `vmovq; vmovd; vpand [63]; vpsllq/vpsrlq/vpsrad; vmovq` (SARX r64 — всегда через CL) | 2–3 / 6 |
| rorx | `mov; ror imm` (+сохранение флагов CF/OF) | 2 / ~10 |
| mulx | приёмники как временные: `mov hi,rax; mov rax,rdx; mul; …` (+TLS для живого rdx и флагов) | 7–9 |
| movbe | `mov; bswap` (16 бит: `xchg` байтовых половин scratch a/b/c/d) | 2–3, без флагов |
| adcx, adox | `lahf; seto; adc; …; add al,0x7f; sahf` | 7–9 |
| pdep, pext | цикл по установленным битам маски без ветвлений по данным: `mov/neg/and` (младший бит), `or`+`test`+`cmovnz`, `add`, `xor` | ≈ 10 инстр. на бит маски; в 3,6 раза быстрее прежнего C-пути |

16-битные формы: tzcnt, lzcnt, movbe. Операнд памяти читается один раз первой инструкцией,
меняющей что-либо.

## CPUID

`-cpuid_mode spoof|mask`: сохранение eax/ecx в TLS, настоящий `cpuid`, цепочка сравнений с
`and/or` масками (флаги сохраняются через `lahf/seto`). `native` — инструкция не трогается.

## Не переводится

EVEX/AVX-512, RDSEED, SHA, RTM (xbegin/xend/xabort/xtest), CLFLUSHOPT, CLWB, RDPID, GFNI,
VAES/VPCLMULQDQ ymm, AVX-VNNI. Поведение задаётся `-unhandled`, диагностика — `-trace_unhandled`.

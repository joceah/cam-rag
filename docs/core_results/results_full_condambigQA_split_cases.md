# CondAmbigQA 全量实验：固定 352 道分裂题清单

记录日期：2026-12-05。来自原始干净集排除固定开发集 50 题后的 1,950 题实验；模型为 Qwen3-8B，CAM 二向溯因 v3 / 生成 v7，Top-M=20、Top-K=5。

[主结果与问题说明](D:/cam-rag/docs/core_results/results_full_condambigQA.md) · [可直接用于 --ids-file 的固定清单](D:/cam-rag/configs/diagnostic_condambigqa_full_split_352.json)

选择标准为旧版真实轨迹 `cam_trace.tree_leaf_count > 1`。共 352 题，占本轮 1,950 题的 18.05%；2 / 3 / 4 叶分别为 140 / 142 / 70 题。按逐题答案 F1，CAM 胜 140、负 210、平 2；不能将所有分裂题都视为错误样例。

**原始索引采用 0 基编号，即完整 ID 的末尾数字；它不是本轮 1,950 题内部的连续序号。** 已核对本清单各 ID 对应 `data/normalized/condambigqa/train.jsonl` 的第“索引 + 1”行，例如索引 275 对应第 276 行。完整 ID 是下一轮配对比较的主键。

本表按原始索引升序排列，F1 单位为 %，差值单位为百分点，均为现有 token-overlap proxy；G-eval 未执行。下一轮冻结全部 352 个 ID，即使重构后未再分裂，也保留其结果。

优先检查的问题样例：`5`、`275`、`638`、`1042`；同时保留正向对照 `271`、`1404`。这些样例的完整 ID、具体问题与解释见主文档。

## 全部题号与旧版逐题基线

| 原始索引（0 基） | 完整样本 ID | 问题 | 叶数 | CAM 答案 F1 | CF 答案 F1 | CAM − CF |
| ---: | --- | --- | ---: | ---: | ---: | ---: |
| 5 | `condambigqa:2k:train:5` | When did the show last man standing start? | 2 | 15.00 | 23.04 | -8.05 |
| 10 | `condambigqa:2k:train:10` | When was the first tesla electric car made? | 2 | 23.41 | 21.21 | +2.20 |
| 22 | `condambigqa:2k:train:22` | When did the us enter the second world war in europe? | 2 | 13.33 | 18.71 | -5.38 |
| 29 | `condambigqa:2k:train:29` | When did the federal student loan program start? | 3 | 17.98 | 20.05 | -2.07 |
| 33 | `condambigqa:2k:train:33` | Who wrote the song forever and ever amen? | 3 | 8.45 | 16.97 | -8.52 |
| 34 | `condambigqa:2k:train:34` | When did us currency leave the gold standard? | 4 | 20.08 | 33.80 | -13.73 |
| 36 | `condambigqa:2k:train:36` | When did england last make the quarter final of the world cup? | 4 | 12.12 | 12.44 | -0.32 |
| 41 | `condambigqa:2k:train:41` | When can a player be substituted in soccer? | 3 | 9.75 | 10.19 | -0.44 |
| 55 | `condambigqa:2k:train:55` | Who played the baby in baby's day out? | 2 | 10.80 | 13.56 | -2.75 |
| 56 | `condambigqa:2k:train:56` | When did the teenage mutant ninja turtles cartoon come out? | 4 | 17.31 | 37.83 | -20.52 |
| 62 | `condambigqa:2k:train:62` | When did the first cassette tape come out? | 2 | 11.67 | 10.06 | +1.60 |
| 64 | `condambigqa:2k:train:64` | When was the first fast and furious film made? | 2 | 12.93 | 13.77 | -0.84 |
| 69 | `condambigqa:2k:train:69` | Where did they film the movie in the heat of the night? | 4 | 31.47 | 35.66 | -4.18 |
| 71 | `condambigqa:2k:train:71` | Who voices rocket raccoon in guardians of the galaxy? | 4 | 43.45 | 36.12 | +7.33 |
| 76 | `condambigqa:2k:train:76` | What is the os of samsung smart tv? | 4 | 17.86 | 17.86 | 0.00 |
| 97 | `condambigqa:2k:train:97` | Where was 'top of the lake' filmed? | 3 | 16.63 | 32.37 | -15.74 |
| 109 | `condambigqa:2k:train:109` | When does the fifty shades of grey come out? | 2 | 24.81 | 22.02 | +2.79 |
| 128 | `condambigqa:2k:train:128` | What is the name of zobo in english? | 3 | 38.36 | 61.65 | -23.29 |
| 129 | `condambigqa:2k:train:129` | How many houses are in the british parliament? | 2 | 11.80 | 17.27 | -5.47 |
| 142 | `condambigqa:2k:train:142` | When did mccrory's go out of business? | 2 | 7.41 | 10.78 | -3.38 |
| 143 | `condambigqa:2k:train:143` | What is the name of the banjo player in deliverance? | 2 | 23.77 | 22.34 | +1.43 |
| 145 | `condambigqa:2k:train:145` | Who led the first voyage to circumnavigate the globe? | 4 | 16.39 | 16.93 | -0.54 |
| 146 | `condambigqa:2k:train:146` | When did construction start on the sydney harbour bridge? | 3 | 16.39 | 9.30 | +7.09 |
| 150 | `condambigqa:2k:train:150` | Who were the original twins in everybody loves raymond? | 2 | 20.24 | 20.92 | -0.68 |
| 155 | `condambigqa:2k:train:155` | Where was in the dark tv series filmed? | 3 | 15.33 | 15.82 | -0.49 |
| 157 | `condambigqa:2k:train:157` | When was the bellagio in las vegas built? | 2 | 12.96 | 24.07 | -11.11 |
| 163 | `condambigqa:2k:train:163` | What are the lines parallel to the equator called? | 2 | 19.83 | 18.52 | +1.32 |
| 164 | `condambigqa:2k:train:164` | Who plays the voice of darth vader in star wars? | 2 | 12.56 | 14.63 | -2.07 |
| 174 | `condambigqa:2k:train:174` | When was crude oil first discovered in nigeria? | 3 | 44.13 | 45.39 | -1.26 |
| 182 | `condambigqa:2k:train:182` | Who is opening for shania twain in ottawa? | 2 | 10.43 | 7.35 | +3.09 |
| 184 | `condambigqa:2k:train:184` | When does the 12th day of christmas begin? | 3 | 27.47 | 30.31 | -2.85 |
| 187 | `condambigqa:2k:train:187` | When was the first apple i phone made? | 3 | 22.29 | 26.73 | -4.44 |
| 195 | `condambigqa:2k:train:195` | When was the palace of fine arts built? | 3 | 24.03 | 20.30 | +3.73 |
| 198 | `condambigqa:2k:train:198` | Who was the lead singer of the manhattans? | 3 | 17.52 | 16.28 | +1.24 |
| 202 | `condambigqa:2k:train:202` | Where does the grand canal start and finish? | 3 | 32.44 | 27.64 | +4.80 |
| 210 | `condambigqa:2k:train:210` | Who plays cindy in the grinch who stole christmas? | 4 | 51.59 | 44.18 | +7.41 |
| 211 | `condambigqa:2k:train:211` | What date did the second world war end? | 3 | 32.04 | 25.68 | +6.36 |
| 215 | `condambigqa:2k:train:215` | Who wrote the song where do we go from here? | 3 | 23.42 | 31.45 | -8.03 |
| 221 | `condambigqa:2k:train:221` | When does qualifying for world cup 2022 start? | 4 | 19.40 | 19.22 | +0.18 |
| 222 | `condambigqa:2k:train:222` | Who are the kane county cougars affiliated with? | 2 | 11.04 | 13.33 | -2.29 |
| 225 | `condambigqa:2k:train:225` | When was ain't i a woman written? | 4 | 29.63 | 27.65 | +1.98 |
| 231 | `condambigqa:2k:train:231` | When did the state of the union address start? | 4 | 56.66 | 82.12 | -25.46 |
| 241 | `condambigqa:2k:train:241` | When does war of the worlds take place? | 3 | 33.42 | 40.85 | -7.42 |
| 246 | `condambigqa:2k:train:246` | When did they change the australian national anthem? | 3 | 24.83 | 31.36 | -6.53 |
| 256 | `condambigqa:2k:train:256` | Who is the actor who plays lord voldemort? | 3 | 32.43 | 35.83 | -3.40 |
| 257 | `condambigqa:2k:train:257` | What does it mean for a single to go platinum? | 2 | 23.90 | 31.06 | -7.17 |
| 261 | `condambigqa:2k:train:261` | What year did the black album come out? | 4 | 19.07 | 16.01 | +3.06 |
| 264 | `condambigqa:2k:train:264` | Who sings you make me feel like dancing? | 2 | 33.28 | 30.91 | +2.37 |
| 265 | `condambigqa:2k:train:265` | When does the next godzilla anime come out? | 2 | 15.62 | 33.30 | -17.69 |
| 270 | `condambigqa:2k:train:270` | Who was the last governor general of india? | 2 | 22.14 | 24.46 | -2.32 |
| 271 | `condambigqa:2k:train:271` | Who did stevie wonder sing happy birthday to? | 2 | 43.76 | 21.08 | +22.68 |
| 272 | `condambigqa:2k:train:272` | Who was the declaration of rights of man and citizen written by? | 3 | 24.29 | 21.39 | +2.90 |
| 275 | `condambigqa:2k:train:275` | Who was the last british female to win wimbledon? | 2 | 19.23 | 50.96 | -31.72 |
| 284 | `condambigqa:2k:train:284` | When was free health care introduced in canada? | 3 | 31.01 | 41.97 | -10.96 |
| 308 | `condambigqa:2k:train:308` | Where did the nationalists meet in 1786 to discuss the issues regarding the united states government? | 3 | 32.58 | 16.31 | +16.28 |
| 328 | `condambigqa:2k:train:328` | What kind of book is the coldest winter ever? | 4 | 21.64 | 24.33 | -2.69 |
| 347 | `condambigqa:2k:train:347` | Who voices the man in the yellow hat? | 2 | 15.86 | 15.69 | +0.17 |
| 348 | `condambigqa:2k:train:348` | Actress who played amy pond in doctor who? | 2 | 25.40 | 22.55 | +2.85 |
| 351 | `condambigqa:2k:train:351` | Who sang i've been thinking about you? | 2 | 18.36 | 18.04 | +0.33 |
| 355 | `condambigqa:2k:train:355` | When does the movie summer of 84 come out? | 3 | 24.37 | 26.99 | -2.62 |
| 357 | `condambigqa:2k:train:357` | Where does the show death in paradise take place? | 4 | 21.72 | 22.58 | -0.86 |
| 372 | `condambigqa:2k:train:372` | Who invented movable type and the machine to reproduce text? | 3 | 18.72 | 20.56 | -1.84 |
| 373 | `condambigqa:2k:train:373` | Who plays the husband in life of the party? | 2 | 12.40 | 19.27 | -6.87 |
| 375 | `condambigqa:2k:train:375` | When did the new york rangers last win the stanley cup? | 3 | 10.83 | 15.59 | -4.77 |
| 379 | `condambigqa:2k:train:379` | When did the disney jungle book come out? | 2 | 22.77 | 29.44 | -6.67 |
| 380 | `condambigqa:2k:train:380` | What year is outlander season 3 set in? | 4 | 23.36 | 20.72 | +2.64 |
| 382 | `condambigqa:2k:train:382` | When did the brisbane broncos last won a premiership? | 4 | 18.42 | 17.17 | +1.25 |
| 386 | `condambigqa:2k:train:386` | What is the population of the phoenix area? | 3 | 22.40 | 22.36 | +0.04 |
| 387 | `condambigqa:2k:train:387` | When was i'll be there for you released? | 2 | 32.65 | 41.50 | -8.84 |
| 390 | `condambigqa:2k:train:390` | Who raps in the gorillaz song clint eastwood? | 2 | 22.52 | 31.23 | -8.70 |
| 406 | `condambigqa:2k:train:406` | When was the east india company established in india? | 2 | 18.59 | 18.34 | +0.26 |
| 409 | `condambigqa:2k:train:409` | When was the lovesong of j alfred prufrock published? | 2 | 38.90 | 24.36 | +14.53 |
| 417 | `condambigqa:2k:train:417` | When did japan give cherry trees to washington dc? | 3 | 22.07 | 18.21 | +3.86 |
| 431 | `condambigqa:2k:train:431` | What was the longest war in the us? | 4 | 21.29 | 30.60 | -9.31 |
| 432 | `condambigqa:2k:train:432` | Who wrote the soundtrack for la la land? | 4 | 14.81 | 15.22 | -0.41 |
| 436 | `condambigqa:2k:train:436` | When did japan send cherry trees to washington dc? | 3 | 33.39 | 23.82 | +9.58 |
| 437 | `condambigqa:2k:train:437` | When was the last time america declared war? | 4 | 16.84 | 18.36 | -1.51 |
| 439 | `condambigqa:2k:train:439` | When was my big fat greek wedding filmed? | 4 | 26.19 | 32.71 | -6.52 |
| 442 | `condambigqa:2k:train:442` | When is the fa cup semi final played? | 4 | 32.97 | 25.22 | +7.75 |
| 455 | `condambigqa:2k:train:455` | Who played james west in the wild wild west? | 3 | 24.38 | 22.55 | +1.82 |
| 460 | `condambigqa:2k:train:460` | Who owns the golden nugget in atlantic city? | 4 | 14.25 | 20.97 | -6.71 |
| 461 | `condambigqa:2k:train:461` | Where did they film the girl with the dragon tattoo? | 4 | 30.39 | 31.54 | -1.16 |
| 463 | `condambigqa:2k:train:463` | What season does meredith and derek get married in grey's anatomy? | 4 | 21.23 | 23.76 | -2.53 |
| 468 | `condambigqa:2k:train:468` | What year was air conditioning put in cars? | 3 | 37.05 | 41.47 | -4.42 |
| 470 | `condambigqa:2k:train:470` | Who gets to lie in state at capitol? | 4 | 19.39 | 21.21 | -1.82 |
| 472 | `condambigqa:2k:train:472` | What was the result of the 100 year war? | 2 | 23.34 | 19.06 | +4.28 |
| 477 | `condambigqa:2k:train:477` | When was st paul's cathedral melbourne built? | 3 | 8.08 | 25.20 | -17.12 |
| 480 | `condambigqa:2k:train:480` | Where did the american war of independence start? | 2 | 23.99 | 21.81 | +2.19 |
| 489 | `condambigqa:2k:train:489` | Who does the director of the fbi report to? | 2 | 23.26 | 13.71 | +9.54 |
| 493 | `condambigqa:2k:train:493` | When was emily dickinson's poetry first published? | 2 | 38.84 | 34.40 | +4.44 |
| 498 | `condambigqa:2k:train:498` | Consubstantial with the father in the creed means what? | 2 | 25.68 | 33.07 | -7.39 |
| 504 | `condambigqa:2k:train:504` | Where will the next world cup be held 2022? | 2 | 18.04 | 19.27 | -1.23 |
| 523 | `condambigqa:2k:train:523` | What is the meaning of ccc in religion? | 2 | 27.71 | 34.44 | -6.73 |
| 531 | `condambigqa:2k:train:531` | In which episode of smallville does jonathan die? | 3 | 13.25 | 12.45 | +0.80 |
| 536 | `condambigqa:2k:train:536` | When does man in the high castle come out? | 4 | 8.75 | 12.80 | -4.05 |
| 540 | `condambigqa:2k:train:540` | Canada's national laboratory for particle and nuclear physics? | 2 | 22.98 | 15.78 | +7.20 |
| 546 | `condambigqa:2k:train:546` | Who plays kate pearson's mom on this is us? | 2 | 17.56 | 8.26 | +9.29 |
| 548 | `condambigqa:2k:train:548` | Youngest female figure skater to win olympic gold? | 4 | 27.34 | 29.20 | -1.86 |
| 560 | `condambigqa:2k:train:560` | What movie was the song material girl in? | 2 | 14.74 | 25.55 | -10.80 |
| 571 | `condambigqa:2k:train:571` | When did motown the musical open on broadway? | 2 | 16.84 | 19.20 | -2.37 |
| 572 | `condambigqa:2k:train:572` | When was first season of dancing with the stars? | 2 | 28.19 | 22.53 | +5.67 |
| 577 | `condambigqa:2k:train:577` | How many episodes does the dragonball z series have? | 3 | 32.64 | 33.70 | -1.06 |
| 588 | `condambigqa:2k:train:588` | Who made up the big three in ww2? | 2 | 44.86 | 27.98 | +16.88 |
| 592 | `condambigqa:2k:train:592` | Who plays the voice of the chief in moana? | 2 | 21.40 | 18.41 | +2.99 |
| 607 | `condambigqa:2k:train:607` | When was the last time the jazz went to the playoffs? | 4 | 11.94 | 9.76 | +2.18 |
| 609 | `condambigqa:2k:train:609` | Who won survivor heroes vs healers vs hustlers? | 2 | 32.39 | 13.22 | +19.18 |
| 613 | `condambigqa:2k:train:613` | Where is the new chargers stadium being built? | 2 | 12.87 | 11.79 | +1.08 |
| 621 | `condambigqa:2k:train:621` | When was south africa banned from international cricket? | 3 | 45.89 | 43.22 | +2.67 |
| 623 | `condambigqa:2k:train:623` | Who played the first ryan on last man standing? | 2 | 12.17 | 12.08 | +0.09 |
| 630 | `condambigqa:2k:train:630` | When was harry potter and the sorcerers stone book released? | 3 | 21.29 | 30.41 | -9.12 |
| 632 | `condambigqa:2k:train:632` | Where is the due process clause found in the constitution? | 3 | 13.99 | 16.11 | -2.12 |
| 633 | `condambigqa:2k:train:633` | Where does jersey shore family vacation take place? | 2 | 25.03 | 25.32 | -0.29 |
| 634 | `condambigqa:2k:train:634` | Who plays peter on guardians of the galaxy? | 2 | 19.74 | 22.18 | -2.44 |
| 636 | `condambigqa:2k:train:636` | When does clark kent and lois lane get together in smallville? | 3 | 24.09 | 28.57 | -4.47 |
| 638 | `condambigqa:2k:train:638` | Who killed dennis rickman in eastenders in 2005? | 2 | 11.62 | 47.68 | -36.07 |
| 639 | `condambigqa:2k:train:639` | Who played nelson mandela in the 2013 movie? | 3 | 35.43 | 20.34 | +15.09 |
| 643 | `condambigqa:2k:train:643` | When was the indian flag hoisted for the first time? | 2 | 41.67 | 52.47 | -10.80 |
| 647 | `condambigqa:2k:train:647` | When was the first video game released to the public? | 4 | 30.43 | 34.04 | -3.61 |
| 655 | `condambigqa:2k:train:655` | When did the song lean on me come out? | 4 | 33.87 | 41.27 | -7.39 |
| 662 | `condambigqa:2k:train:662` | Who played the headless horseman in tim burton's sleepy hollow? | 4 | 8.16 | 12.79 | -4.62 |
| 667 | `condambigqa:2k:train:667` | Who played pumbaa in the lion king movie? | 3 | 20.12 | 21.03 | -0.91 |
| 671 | `condambigqa:2k:train:671` | When does the new solo movie come out? | 3 | 50.95 | 35.27 | +15.68 |
| 673 | `condambigqa:2k:train:673` | When will the first tesla model 3 be delivered? | 3 | 22.61 | 23.26 | -0.65 |
| 674 | `condambigqa:2k:train:674` | Who played lexie carver on days of our lives? | 2 | 31.28 | 25.36 | +5.92 |
| 677 | `condambigqa:2k:train:677` | Where was the second session of ipl played? | 4 | 27.34 | 23.18 | +4.16 |
| 707 | `condambigqa:2k:train:707` | What is the capital of andhra pradesh and telangana? | 4 | 12.45 | 15.82 | -3.36 |
| 713 | `condambigqa:2k:train:713` | Who played mayella in to kill a mockingbird? | 3 | 8.96 | 31.11 | -22.16 |
| 734 | `condambigqa:2k:train:734` | When was the night begins to shine created? | 3 | 13.55 | 16.19 | -2.64 |
| 741 | `condambigqa:2k:train:741` | Dark side of the moon weeks on chart? | 2 | 39.71 | 32.44 | +7.27 |
| 758 | `condambigqa:2k:train:758` | How many medals india won in gold coast 2018? | 2 | 15.13 | 16.67 | -1.54 |
| 760 | `condambigqa:2k:train:760` | Where does the movie it take place 2017? | 2 | 20.73 | 13.76 | +6.97 |
| 789 | `condambigqa:2k:train:789` | Who sings dont want to miss a thing? | 2 | 26.88 | 28.37 | -1.50 |
| 792 | `condambigqa:2k:train:792` | Who did the ottoman empire fight in ww1? | 2 | 24.68 | 26.40 | -1.72 |
| 794 | `condambigqa:2k:train:794` | When did the first indian expedition to antarctica take place? | 4 | 20.96 | 28.00 | -7.04 |
| 795 | `condambigqa:2k:train:795` | Leader who declared war on russia to support austria hungary? | 3 | 14.20 | 18.80 | -4.60 |
| 796 | `condambigqa:2k:train:796` | Who sings do you think im a nasty girl? | 2 | 37.89 | 46.37 | -8.48 |
| 799 | `condambigqa:2k:train:799` | Who challenged jimmy carter for the democratic nomination for president in 1980? | 2 | 8.74 | 34.71 | -25.97 |
| 805 | `condambigqa:2k:train:805` | How long was the eiffel tower the tallest building in the world? | 2 | 27.33 | 24.65 | +2.68 |
| 806 | `condambigqa:2k:train:806` | Who plays beast in the movie beauty and the beast? | 3 | 22.30 | 23.93 | -1.63 |
| 807 | `condambigqa:2k:train:807` | What is the hair on a horse called? | 2 | 37.66 | 43.83 | -6.17 |
| 811 | `condambigqa:2k:train:811` | Who is the cast of the new show the resident? | 4 | 18.69 | 27.45 | -8.76 |
| 814 | `condambigqa:2k:train:814` | Who has won more trophies chelsea or manchester united? | 2 | 21.53 | 24.85 | -3.32 |
| 815 | `condambigqa:2k:train:815` | What is the capital of isle of man? | 2 | 20.80 | 13.10 | +7.70 |
| 823 | `condambigqa:2k:train:823` | Who wrote like a bird on a wire? | 3 | 13.25 | 29.71 | -16.46 |
| 824 | `condambigqa:2k:train:824` | What is on the back of a canadian nickel? | 3 | 23.51 | 17.97 | +5.55 |
| 826 | `condambigqa:2k:train:826` | When did the first spanish explore north america who was it where did they land? | 2 | 17.74 | 22.34 | -4.60 |
| 832 | `condambigqa:2k:train:832` | Who has scored the most goals in the fifa world cup? | 3 | 20.93 | 25.53 | -4.59 |
| 837 | `condambigqa:2k:train:837` | Who did the music for the dark knight? | 3 | 12.74 | 9.74 | +3.00 |
| 838 | `condambigqa:2k:train:838` | When was the earliest use we know about for concrete? | 3 | 32.80 | 31.44 | +1.37 |
| 840 | `condambigqa:2k:train:840` | Who established mission san francisco de la espada? | 3 | 22.74 | 23.80 | -1.06 |
| 841 | `condambigqa:2k:train:841` | When did the vietnam war start for us? | 3 | 37.25 | 38.13 | -0.88 |
| 842 | `condambigqa:2k:train:842` | Who plays belle's father in the beauty and the beast? | 4 | 17.37 | 32.24 | -14.87 |
| 846 | `condambigqa:2k:train:846` | When have the bills been in the super bowl? | 3 | 11.54 | 12.35 | -0.81 |
| 848 | `condambigqa:2k:train:848` | Which is the most populated country in europe? | 3 | 20.24 | 25.53 | -5.29 |
| 850 | `condambigqa:2k:train:850` | Who was the starting quarterback for the vikings? | 3 | 26.80 | 26.78 | +0.01 |
| 854 | `condambigqa:2k:train:854` | When does chromosome replication occur in eukaryotic cell? | 4 | 24.25 | 26.33 | -2.09 |
| 862 | `condambigqa:2k:train:862` | When did the first video recorder come out? | 4 | 32.59 | 34.37 | -1.78 |
| 863 | `condambigqa:2k:train:863` | Who plays lily on how i met your mother? | 3 | 11.63 | 10.48 | +1.15 |
| 873 | `condambigqa:2k:train:873` | What animal is 1982 in the chinese zodiac? | 2 | 12.38 | 13.62 | -1.23 |
| 887 | `condambigqa:2k:train:887` | What came first luke cage or jessica jones? | 3 | 20.50 | 29.43 | -8.93 |
| 889 | `condambigqa:2k:train:889` | Who won the most world cups in soccer? | 4 | 29.47 | 26.65 | +2.82 |
| 890 | `condambigqa:2k:train:890` | When did seasons in the sun come out? | 3 | 30.57 | 34.76 | -4.19 |
| 891 | `condambigqa:2k:train:891` | When does toby come back to the office? | 2 | 12.44 | 14.60 | -2.15 |
| 892 | `condambigqa:2k:train:892` | Who is the current chairman of african union commission? | 4 | 7.34 | 16.91 | -9.56 |
| 906 | `condambigqa:2k:train:906` | Where are the guys from rascal flatts from? | 2 | 29.15 | 29.78 | -0.63 |
| 921 | `condambigqa:2k:train:921` | What movie is the song all star from? | 3 | 22.45 | 20.89 | +1.56 |
| 924 | `condambigqa:2k:train:924` | Who governed the kingdom of naples and sicily 1815? | 3 | 10.90 | 13.86 | -2.96 |
| 925 | `condambigqa:2k:train:925` | Who played wicked witch of the west in oz? | 2 | 34.12 | 30.40 | +3.71 |
| 927 | `condambigqa:2k:train:927` | Who died in harry potter half blood prince? | 2 | 12.58 | 9.71 | +2.87 |
| 932 | `condambigqa:2k:train:932` | Who was blamed for the explosion of the uss maine? | 3 | 21.97 | 29.33 | -7.36 |
| 941 | `condambigqa:2k:train:941` | Jon b are you still down release date? | 3 | 13.77 | 20.06 | -6.29 |
| 952 | `condambigqa:2k:train:952` | When did the air raids started in ww2? | 2 | 32.11 | 34.10 | -1.99 |
| 953 | `condambigqa:2k:train:953` | When did hurricane irene hit the united states? | 2 | 25.31 | 23.31 | +2.00 |
| 959 | `condambigqa:2k:train:959` | When did the united nations ban chemical weapons? | 3 | 21.59 | 22.64 | -1.05 |
| 970 | `condambigqa:2k:train:970` | When did apple tv 4th generation come out? | 4 | 9.92 | 18.68 | -8.76 |
| 974 | `condambigqa:2k:train:974` | Who plays jack skeleton in nightmare before christmas? | 3 | 28.70 | 40.02 | -11.32 |
| 975 | `condambigqa:2k:train:975` | Who plays liam on season 8 of shameless? | 2 | 21.02 | 24.64 | -3.62 |
| 976 | `condambigqa:2k:train:976` | When was france occupied by germany in ww2? | 2 | 24.34 | 23.18 | +1.15 |
| 978 | `condambigqa:2k:train:978` | When did the slave trade end in britain? | 4 | 23.84 | 27.07 | -3.23 |
| 988 | `condambigqa:2k:train:988` | Who presides over the texas house of representatives? | 2 | 12.48 | 15.79 | -3.31 |
| 995 | `condambigqa:2k:train:995` | When is the season finale pretty little liars? | 3 | 19.01 | 19.55 | -0.54 |
| 1000 | `condambigqa:2k:train:1000` | What are wind speeds in a category 5 hurricane? | 2 | 23.84 | 22.01 | +1.83 |
| 1002 | `condambigqa:2k:train:1002` | When was the declaration of independence officially signed? | 2 | 29.70 | 29.72 | -0.01 |
| 1003 | `condambigqa:2k:train:1003` | How many episodes of sherlock are there in season 1? | 2 | 42.11 | 52.17 | -10.07 |
| 1008 | `condambigqa:2k:train:1008` | Who is the best selling latin artist of all time? | 3 | 15.28 | 14.66 | +0.62 |
| 1028 | `condambigqa:2k:train:1028` | What's the longest win streak in mlb? | 2 | 40.11 | 49.29 | -9.17 |
| 1029 | `condambigqa:2k:train:1029` | When does the next season of portlandia start? | 2 | 10.13 | 9.04 | +1.09 |
| 1040 | `condambigqa:2k:train:1040` | How many episodes are there in the future diary? | 3 | 26.13 | 23.72 | +2.41 |
| 1042 | `condambigqa:2k:train:1042` | Who wrote the song the house i live in? | 2 | 5.39 | 33.82 | -28.43 |
| 1053 | `condambigqa:2k:train:1053` | Where was the nuclear test ban treaty signed? | 2 | 23.02 | 25.26 | -2.24 |
| 1057 | `condambigqa:2k:train:1057` | Who drove the car over the cliff in thelma and louise? | 3 | 8.96 | 10.77 | -1.81 |
| 1073 | `condambigqa:2k:train:1073` | Where was the world war 1 armistice signed? | 3 | 12.70 | 12.12 | +0.58 |
| 1077 | `condambigqa:2k:train:1077` | When was the first globe of the world made? | 2 | 26.93 | 45.15 | -18.22 |
| 1078 | `condambigqa:2k:train:1078` | Who sings now that we found love what are we going to do with it? | 3 | 20.21 | 38.95 | -18.74 |
| 1080 | `condambigqa:2k:train:1080` | When was the national world war ii memorial built? | 2 | 13.01 | 8.33 | +4.67 |
| 1082 | `condambigqa:2k:train:1082` | Who sings don't get hooked on me? | 2 | 7.26 | 13.42 | -6.16 |
| 1083 | `condambigqa:2k:train:1083` | When was the last time a lunar eclipse occurred? | 4 | 29.12 | 30.22 | -1.10 |
| 1086 | `condambigqa:2k:train:1086` | Who was the commander of the british forces in boston? | 3 | 25.06 | 33.73 | -8.68 |
| 1093 | `condambigqa:2k:train:1093` | What is the most popular sport played in australia? | 3 | 31.77 | 33.27 | -1.50 |
| 1100 | `condambigqa:2k:train:1100` | When did the afghanistan war start and end? | 3 | 20.95 | 21.13 | -0.18 |
| 1101 | `condambigqa:2k:train:1101` | Who plays jack kelly in newsies on broadway? | 3 | 34.44 | 27.26 | +7.18 |
| 1107 | `condambigqa:2k:train:1107` | When was 500 rs note introduced in india? | 4 | 26.00 | 22.10 | +3.90 |
| 1111 | `condambigqa:2k:train:1111` | When is my friend dahmer movie coming out? | 4 | 13.75 | 25.56 | -11.82 |
| 1112 | `condambigqa:2k:train:1112` | When's the last time dallas won a playoff game? | 4 | 21.28 | 30.08 | -8.80 |
| 1114 | `condambigqa:2k:train:1114` | Who said et tu brute in julius caesar? | 2 | 26.45 | 25.68 | +0.77 |
| 1120 | `condambigqa:2k:train:1120` | When did the great wall of china started building? | 4 | 29.04 | 28.73 | +0.31 |
| 1125 | `condambigqa:2k:train:1125` | What are the names of the gemini twins? | 3 | 45.24 | 35.64 | +9.60 |
| 1126 | `condambigqa:2k:train:1126` | Who wrote in the heart of the sea? | 4 | 14.49 | 25.91 | -11.42 |
| 1129 | `condambigqa:2k:train:1129` | Who does sansa marry on game of thrones? | 4 | 38.53 | 35.11 | +3.42 |
| 1134 | `condambigqa:2k:train:1134` | Who does seth curry's brother play for? | 2 | 10.80 | 34.19 | -23.39 |
| 1139 | `condambigqa:2k:train:1139` | Who is the highest selling girl group of all time? | 3 | 19.18 | 19.03 | +0.15 |
| 1145 | `condambigqa:2k:train:1145` | When did they stop making the saturn vue? | 3 | 19.79 | 16.45 | +3.34 |
| 1146 | `condambigqa:2k:train:1146` | Who took control of the italian government in 1922? | 2 | 11.00 | 37.17 | -26.16 |
| 1147 | `condambigqa:2k:train:1147` | When was the first iron man comic released? | 3 | 14.82 | 28.78 | -13.95 |
| 1161 | `condambigqa:2k:train:1161` | When was the first helicopter made and flown? | 4 | 41.07 | 40.66 | +0.41 |
| 1162 | `condambigqa:2k:train:1162` | When did nc state win the national championship? | 3 | 18.38 | 22.05 | -3.67 |
| 1180 | `condambigqa:2k:train:1180` | Who owned the farmhouse where the two commanders of the civil war met to end the war? | 2 | 27.37 | 24.98 | +2.39 |
| 1182 | `condambigqa:2k:train:1182` | How long do contestants get to answer on jeopardy? | 3 | 16.28 | 23.78 | -7.51 |
| 1193 | `condambigqa:2k:train:1193` | Who was the longest living president of the united states? | 2 | 21.28 | 22.56 | -1.28 |
| 1197 | `condambigqa:2k:train:1197` | How many times does the bride and bridegroom walk around the fire during the hindu wedding ceremony? | 3 | 26.01 | 20.49 | +5.52 |
| 1201 | `condambigqa:2k:train:1201` | Who plays janet in rocky horror picture show? | 4 | 22.13 | 23.43 | -1.30 |
| 1202 | `condambigqa:2k:train:1202` | Who played the diva in the movie fifth element? | 2 | 29.59 | 17.13 | +12.45 |
| 1222 | `condambigqa:2k:train:1222` | When does bloom by troye sivan come out? | 2 | 24.29 | 25.35 | -1.06 |
| 1240 | `condambigqa:2k:train:1240` | When did tinkerbell and the neverbeast come out? | 3 | 14.41 | 21.72 | -7.30 |
| 1243 | `condambigqa:2k:train:1243` | When did the new england patriots change their logo? | 3 | 25.51 | 32.37 | -6.86 |
| 1245 | `condambigqa:2k:train:1245` | When did sweden change to right hand drive? | 3 | 25.87 | 28.81 | -2.94 |
| 1252 | `condambigqa:2k:train:1252` | When did birth control become legal in ireland? | 4 | 24.47 | 28.40 | -3.93 |
| 1253 | `condambigqa:2k:train:1253` | When does the next season of a league of their own start? | 3 | 16.23 | 23.78 | -7.55 |
| 1257 | `condambigqa:2k:train:1257` | How many african-american head coaches in the nfl? | 3 | 19.51 | 18.99 | +0.52 |
| 1259 | `condambigqa:2k:train:1259` | When is the last time georgia played in the sec championship? | 4 | 24.33 | 28.66 | -4.33 |
| 1268 | `condambigqa:2k:train:1268` | Who plays elizabeth swann in pirates of the caribbean? | 3 | 29.77 | 23.60 | +6.17 |
| 1270 | `condambigqa:2k:train:1270` | Who wrote the music for avatar the last airbender? | 3 | 45.57 | 38.22 | +7.36 |
| 1283 | `condambigqa:2k:train:1283` | Where were the treaty of versailles meetings held? | 2 | 25.77 | 31.65 | -5.88 |
| 1286 | `condambigqa:2k:train:1286` | Who plays fiona's boss on shameless season 4? | 2 | 20.00 | 15.38 | +4.62 |
| 1288 | `condambigqa:2k:train:1288` | What teams are in the carolina panthers division? | 4 | 16.02 | 15.05 | +0.97 |
| 1293 | `condambigqa:2k:train:1293` | Where did they escape to in the sound of music? | 3 | 24.45 | 21.87 | +2.57 |
| 1294 | `condambigqa:2k:train:1294` | Who does bridget end up with in bridget jones baby? | 3 | 11.79 | 11.88 | -0.09 |
| 1296 | `condambigqa:2k:train:1296` | Who has played on the most mlb teams? | 2 | 17.28 | 17.09 | +0.20 |
| 1298 | `condambigqa:2k:train:1298` | Who has the authority to impeach the president? | 2 | 30.37 | 19.75 | +10.62 |
| 1319 | `condambigqa:2k:train:1319` | When was the australian national anthem first performed? | 4 | 16.58 | 22.98 | -6.41 |
| 1323 | `condambigqa:2k:train:1323` | When did latvia became part of the soviet union? | 2 | 26.40 | 20.29 | +6.11 |
| 1339 | `condambigqa:2k:train:1339` | Who is the killer in the original scream movie? | 2 | 11.49 | 13.87 | -2.38 |
| 1344 | `condambigqa:2k:train:1344` | Purdue football players in nfl hall of fame? | 2 | 17.06 | 21.37 | -4.31 |
| 1349 | `condambigqa:2k:train:1349` | Who has the mind stone in infinity war? | 3 | 27.39 | 19.82 | +7.57 |
| 1359 | `condambigqa:2k:train:1359` | When does the regular football season start for nfl? | 3 | 18.88 | 26.26 | -7.38 |
| 1367 | `condambigqa:2k:train:1367` | Who organized the native resistance to the british? | 3 | 25.83 | 25.61 | +0.21 |
| 1370 | `condambigqa:2k:train:1370` | How many cvs stores are there in the usa? | 2 | 11.59 | 10.37 | +1.22 |
| 1371 | `condambigqa:2k:train:1371` | Who is in charge if president is impeached? | 3 | 24.18 | 25.56 | -1.38 |
| 1376 | `condambigqa:2k:train:1376` | Who did the allies sign a truce with in 1918 (end of the war)? | 3 | 10.43 | 33.56 | -23.13 |
| 1377 | `condambigqa:2k:train:1377` | When did the concept of sustainable development come into existence? | 3 | 27.18 | 28.22 | -1.05 |
| 1393 | `condambigqa:2k:train:1393` | Which team has the most championships in the nfl? | 3 | 18.17 | 14.69 | +3.48 |
| 1398 | `condambigqa:2k:train:1398` | Who plays rocket's voice in guardians of the galaxy? | 2 | 30.36 | 30.65 | -0.29 |
| 1403 | `condambigqa:2k:train:1403` | The medical procedure for drawing a sample of venous blood into a vacuum tube is known as? | 3 | 39.24 | 28.20 | +11.04 |
| 1404 | `condambigqa:2k:train:1404` | What year does outlander season 3 take place? | 3 | 43.86 | 15.57 | +28.29 |
| 1405 | `condambigqa:2k:train:1405` | Who did the music for wonder woman movie? | 4 | 45.69 | 30.73 | +14.95 |
| 1408 | `condambigqa:2k:train:1408` | Who did robert horry won his championships with? | 2 | 12.93 | 14.37 | -1.44 |
| 1418 | `condambigqa:2k:train:1418` | Alex real name from orange is the new black? | 4 | 30.61 | 27.96 | +2.65 |
| 1424 | `condambigqa:2k:train:1424` | When did my sister's keeper come out? | 2 | 25.15 | 36.17 | -11.02 |
| 1439 | `condambigqa:2k:train:1439` | Who played charlie's voice on charlie's angels? | 4 | 25.27 | 34.02 | -8.74 |
| 1442 | `condambigqa:2k:train:1442` | Who does the voice of max from a goofy movie? | 3 | 7.56 | 10.61 | -3.05 |
| 1452 | `condambigqa:2k:train:1452` | What country flag is white with red cross? | 3 | 34.98 | 34.54 | +0.44 |
| 1458 | `condambigqa:2k:train:1458` | When did american beauty/american psycho come out? | 3 | 31.80 | 34.77 | -2.98 |
| 1460 | `condambigqa:2k:train:1460` | When did pirates of the caribbean 2 come out? | 2 | 9.46 | 8.04 | +1.42 |
| 1464 | `condambigqa:2k:train:1464` | How many times did brazil win the fifa world cup? | 2 | 16.06 | 18.23 | -2.18 |
| 1470 | `condambigqa:2k:train:1470` | When did the draft began for the vietnam war? | 3 | 27.32 | 29.22 | -1.89 |
| 1473 | `condambigqa:2k:train:1473` | How many jimmy john's are there in the world? | 2 | 5.59 | 17.27 | -11.67 |
| 1474 | `condambigqa:2k:train:1474` | Who played santa in miracle on 34th st? | 3 | 37.34 | 24.21 | +13.13 |
| 1476 | `condambigqa:2k:train:1476` | Where was the first mcdonald's built in the usa? | 2 | 27.21 | 24.95 | +2.27 |
| 1488 | `condambigqa:2k:train:1488` | Who played the beaver in leave it to beaver? | 3 | 22.64 | 33.61 | -10.96 |
| 1511 | `condambigqa:2k:train:1511` | When was thanksgiving made a national holiday in the united states? | 4 | 10.80 | 12.85 | -2.05 |
| 1513 | `condambigqa:2k:train:1513` | What gland is also known as the mixed gland? | 2 | 33.02 | 23.37 | +9.65 |
| 1517 | `condambigqa:2k:train:1517` | When did jackie robinson retire from the brooklyn dodgers? | 2 | 13.00 | 13.96 | -0.97 |
| 1520 | `condambigqa:2k:train:1520` | When has argentina won the fifa world cup? | 3 | 10.16 | 12.84 | -2.67 |
| 1524 | `condambigqa:2k:train:1524` | When was the last time england got through to the quarter finals in world cup? | 4 | 20.96 | 22.73 | -1.77 |
| 1529 | `condambigqa:2k:train:1529` | What book of the bible is the ten commandments in? | 2 | 9.20 | 9.32 | -0.13 |
| 1535 | `condambigqa:2k:train:1535` | The miranda warning explains a person's rights under the? | 2 | 19.64 | 11.96 | +7.69 |
| 1543 | `condambigqa:2k:train:1543` | Who won the college football championship in 2010? | 3 | 25.32 | 24.08 | +1.24 |
| 1560 | `condambigqa:2k:train:1560` | Who sings you put the lime in the coconut? | 3 | 23.18 | 19.83 | +3.35 |
| 1565 | `condambigqa:2k:train:1565` | What is the population of rochester new york? | 3 | 19.80 | 17.19 | +2.61 |
| 1574 | `condambigqa:2k:train:1574` | When did the battle of omaha beach start? | 2 | 18.29 | 10.68 | +7.61 |
| 1575 | `condambigqa:2k:train:1575` | When did the red river rebellion start and end? | 3 | 21.21 | 36.36 | -15.15 |
| 1578 | `condambigqa:2k:train:1578` | Where is the new tv series yellowstone filmed? | 3 | 18.89 | 45.33 | -26.44 |
| 1587 | `condambigqa:2k:train:1587` | Who does lesean mccoy play for in the nfl? | 3 | 14.90 | 23.18 | -8.27 |
| 1593 | `condambigqa:2k:train:1593` | When was the first government formed in the world? | 2 | 24.60 | 25.62 | -1.02 |
| 1596 | `condambigqa:2k:train:1596` | Who is the speaker of the lok sabha? | 3 | 19.26 | 20.32 | -1.06 |
| 1597 | `condambigqa:2k:train:1597` | What was the owls name in mr rogers? | 2 | 19.15 | 11.87 | +7.28 |
| 1599 | `condambigqa:2k:train:1599` | Who sings cory in the house theme song? | 3 | 25.35 | 22.30 | +3.05 |
| 1611 | `condambigqa:2k:train:1611` | Where was the film guns of navarone filmed? | 3 | 25.18 | 21.39 | +3.79 |
| 1615 | `condambigqa:2k:train:1615` | Where do all nerves in the arm root from? | 2 | 9.14 | 13.23 | -4.09 |
| 1617 | `condambigqa:2k:train:1617` | Where are the 2020 olympic games being held? | 2 | 18.94 | 10.62 | +8.32 |
| 1618 | `condambigqa:2k:train:1618` | Who play the role of kattappa in bahubali? | 2 | 8.96 | 6.00 | +2.96 |
| 1636 | `condambigqa:2k:train:1636` | When did the boston celtics win their first championship? | 4 | 10.40 | 12.43 | -2.03 |
| 1638 | `condambigqa:2k:train:1638` | Where does the myocardium receives oxygenated blood from? | 2 | 18.36 | 16.02 | +2.34 |
| 1644 | `condambigqa:2k:train:1644` | What are the final electron acceptors for the electron transport chains in light reactions? | 2 | 32.35 | 27.87 | +4.48 |
| 1646 | `condambigqa:2k:train:1646` | What was the number 1 song in january 2006? | 2 | 21.63 | 35.25 | -13.61 |
| 1651 | `condambigqa:2k:train:1651` | What is a set of kettledrums in an orchestra called? | 3 | 8.12 | 9.36 | -1.24 |
| 1658 | `condambigqa:2k:train:1658` | Who is the most paid player in the mlb? | 3 | 16.37 | 26.55 | -10.18 |
| 1661 | `condambigqa:2k:train:1661` | How many books are lord of the rings? | 2 | 20.07 | 23.85 | -3.77 |
| 1670 | `condambigqa:2k:train:1670` | What is the minimum age to get married in illinois? | 3 | 9.97 | 17.32 | -7.35 |
| 1682 | `condambigqa:2k:train:1682` | Who was the first european to discover the mississippi river? | 3 | 38.45 | 34.05 | +4.40 |
| 1688 | `condambigqa:2k:train:1688` | What is the population of desmet south dakota? | 2 | 6.85 | 6.85 | 0.00 |
| 1689 | `condambigqa:2k:train:1689` | How many basketball national championships does louisville have? | 3 | 27.24 | 33.85 | -6.61 |
| 1698 | `condambigqa:2k:train:1698` | Who sings the song she's come undone? | 2 | 19.75 | 28.97 | -9.22 |
| 1703 | `condambigqa:2k:train:1703` | Who narrates the new beauty and the beast? | 3 | 16.58 | 25.67 | -9.09 |
| 1709 | `condambigqa:2k:train:1709` | What is the name of india's first arctic research station setup? | 4 | 26.71 | 27.78 | -1.07 |
| 1717 | `condambigqa:2k:train:1717` | When does carrie find out about sebastian and maggie? | 3 | 15.10 | 17.41 | -2.31 |
| 1724 | `condambigqa:2k:train:1724` | When is the last time the dolphins made the playoffs? | 2 | 6.50 | 12.36 | -5.86 |
| 1734 | `condambigqa:2k:train:1734` | Who wrote the song billy don't be a hero? | 3 | 19.90 | 12.51 | +7.39 |
| 1741 | `condambigqa:2k:train:1741` | When did the han solo movie come out? | 2 | 14.34 | 26.80 | -12.46 |
| 1755 | `condambigqa:2k:train:1755` | When does the rockefeller tree get put up? | 3 | 12.54 | 13.22 | -0.68 |
| 1765 | `condambigqa:2k:train:1765` | When does the 2017 tax plan take effect? | 2 | 10.14 | 11.74 | -1.60 |
| 1781 | `condambigqa:2k:train:1781` | When did the runner up stop becoming vice president? | 3 | 19.89 | 30.80 | -10.91 |
| 1782 | `condambigqa:2k:train:1782` | When did the carolina panthers become a franchise? | 2 | 14.17 | 18.56 | -4.39 |
| 1789 | `condambigqa:2k:train:1789` | Who is the mayor in horton hears a who? | 3 | 26.36 | 20.41 | +5.95 |
| 1810 | `condambigqa:2k:train:1810` | Who wrote the music for shrek the musical? | 3 | 9.14 | 13.99 | -4.85 |
| 1812 | `condambigqa:2k:train:1812` | Who sang the song the day the music died? | 2 | 39.85 | 32.31 | +7.54 |
| 1814 | `condambigqa:2k:train:1814` | Number of branches of jammu and kashmir bank? | 4 | 27.15 | 18.74 | +8.41 |
| 1817 | `condambigqa:2k:train:1817` | Who was the first writer of fiction in indian english literature? | 3 | 12.89 | 12.24 | +0.64 |
| 1823 | `condambigqa:2k:train:1823` | Who does chris marry in parks and rec? | 4 | 13.95 | 11.92 | +2.03 |
| 1824 | `condambigqa:2k:train:1824` | Power rangers spd cast pink ranger real name? | 4 | 4.38 | 5.21 | -0.83 |
| 1828 | `condambigqa:2k:train:1828` | When does steve come back in shameless season 5? | 3 | 13.50 | 8.72 | +4.78 |
| 1839 | `condambigqa:2k:train:1839` | When did america get rid of the draft? | 3 | 28.51 | 24.34 | +4.17 |
| 1840 | `condambigqa:2k:train:1840` | How many members are in the senate in france? | 2 | 6.84 | 13.13 | -6.29 |
| 1843 | `condambigqa:2k:train:1843` | When did the winter olympic games begin and where? | 2 | 21.00 | 15.00 | +6.00 |
| 1854 | `condambigqa:2k:train:1854` | Who wrote the lyrics to all you need is love? | 2 | 12.90 | 14.36 | -1.46 |
| 1869 | `condambigqa:2k:train:1869` | Who sings the song what does the fox say? | 2 | 8.22 | 9.80 | -1.58 |
| 1871 | `condambigqa:2k:train:1871` | Where was tiger spy in the jungle filmed? | 4 | 5.82 | 4.55 | +1.27 |
| 1878 | `condambigqa:2k:train:1878` | Who won the men's figure skating 2018 olympics? | 2 | 12.61 | 13.33 | -0.72 |
| 1882 | `condambigqa:2k:train:1882` | Which is bigger kansas city or st louis? | 3 | 19.19 | 29.52 | -10.33 |
| 1892 | `condambigqa:2k:train:1892` | Which is the shortest day in the southern hemisphere? | 2 | 20.20 | 17.66 | +2.54 |
| 1893 | `condambigqa:2k:train:1893` | Where is the largest mall in the united states located? | 2 | 30.36 | 23.44 | +6.92 |
| 1899 | `condambigqa:2k:train:1899` | When did lord of the rings become popular? | 3 | 18.71 | 26.37 | -7.67 |
| 1900 | `condambigqa:2k:train:1900` | When did the uk declare war on germany in ww2? | 3 | 13.64 | 15.04 | -1.40 |
| 1908 | `condambigqa:2k:train:1908` | Who's baby is georgina on gossip girl? | 2 | 12.95 | 11.89 | +1.06 |
| 1910 | `condambigqa:2k:train:1910` | Who did green bay lose to in the playoffs last year? | 3 | 40.12 | 24.14 | +15.98 |
| 1919 | `condambigqa:2k:train:1919` | Where did the 2017 eclipse start and end? | 3 | 30.92 | 22.52 | +8.40 |
| 1922 | `condambigqa:2k:train:1922` | Who won the battle of stoney creek in the war of 1812? | 2 | 24.68 | 48.72 | -24.03 |
| 1925 | `condambigqa:2k:train:1925` | Most of the earth's fresh water is found in? | 3 | 32.41 | 24.74 | +7.67 |
| 1927 | `condambigqa:2k:train:1927` | Who plays leonard on the big bang theory? | 4 | 26.15 | 17.50 | +8.66 |
| 1933 | `condambigqa:2k:train:1933` | When did the apple tv 4k come out? | 4 | 14.60 | 22.22 | -7.62 |
| 1935 | `condambigqa:2k:train:1935` | When did little rock central high school close? | 3 | 25.06 | 31.55 | -6.49 |
| 1938 | `condambigqa:2k:train:1938` | Which is the most powerful god in hinduism? | 4 | 33.22 | 31.07 | +2.15 |
| 1940 | `condambigqa:2k:train:1940` | Who sang you dropped a bomb on me? | 2 | 11.52 | 10.14 | +1.39 |
| 1945 | `condambigqa:2k:train:1945` | How many times has the us congress declared war? | 4 | 17.38 | 20.04 | -2.66 |
| 1954 | `condambigqa:2k:train:1954` | What people group established an empire in the valley of mexico? | 3 | 22.22 | 25.47 | -3.25 |
| 1955 | `condambigqa:2k:train:1955` | Who's playing quarterback for green bay packers? | 2 | 27.01 | 31.55 | -4.54 |
| 1956 | `condambigqa:2k:train:1956` | Who sings in spite of ourselves with john prine? | 3 | 20.66 | 20.75 | -0.09 |
| 1957 | `condambigqa:2k:train:1957` | Where was the first mardi gras parade held? | 2 | 22.59 | 30.91 | -8.32 |
| 1987 | `condambigqa:2k:train:1987` | When was the statue of zeus at olympia destroyed? | 3 | 24.16 | 21.29 | +2.88 |
| 1992 | `condambigqa:2k:train:1992` | Where did we first land on the moon? | 3 | 35.35 | 33.55 | +1.80 |
| 1996 | `condambigqa:2k:train:1996` | What movie was welcome home by radical face in? | 3 | 5.68 | 8.33 | -2.65 |
| 1998 | `condambigqa:2k:train:1998` | When was soccer first introduced in the olympics? | 3 | 22.26 | 26.18 | -3.93 |

原始依据：[CAM 完整轨迹](D:/cam-rag/results/condambigqa_full_excl_dev50_qwen3_8b_20261204/cam/predictions.jsonl)、[逐题指标](D:/cam-rag/results/condambigqa_full_excl_dev50_qwen3_8b_20261204/per_question.jsonl)、[分组诊断](D:/cam-rag/results/condambigqa_full_excl_dev50_qwen3_8b_20261204/cam_vs_condition_first_diagnosis.json)。

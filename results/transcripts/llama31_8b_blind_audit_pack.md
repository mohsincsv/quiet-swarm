# Stage 3 Blind Tier-3 Raw Transcript Audit Pack (Meta-Llama-3.1-8B-Instruct)

> Unedited side-by-side comparisons on blind `Tier-3 Holdout` & 100% unseen `BABILong` (`G=16..128`) queries.

## [1] `musique_ans` | `3hop1__749581_443779_52195` | `G=64`
- **Question:** Who is the president of the newly declared independent country that is part of the Commission of Truth and Friendship with the country where Sambas is located?
- **Gold:** `['Francisco Guterres']`
  - **`B0_vanilla_broadcast`:** `F1=1.000`, `TSR=0.0`, `FSR=0.0`, `BoardTok=4956`, `Barrier=8874ms`
    - Ev Agent 25 (active_speech): `### MESSAGE FROM AGENT 25 From my private shard, I can see that the newly declared independent country is East Timor. I also see that Sambas is a regency in West Kalimantan, Indonesia. Given this info`
    - Ans[0]: `Francisco Guterres`
  - **`B1b_balanced_silence`:** `F1=0.134`, `TSR=0.9672131147540983`, `FSR=0.3333333333333333`, `BoardTok=90`, `Barrier=1699ms`
    - Ev Agent 25 (active_speech): `East Timor is the newly declared independent country.`
    - Ans[0]: `Jose Alexandre Gusmao`
  - **`B1_rl_como_loo`:** `F1=1.000`, `TSR=0.4918032786885246`, `FSR=0.0`, `BoardTok=1009`, `Barrier=3739ms`
    - Ev Agent 25 (active_speech): `East Timor is the newly declared independent country.`
    - Ans[0]: `Francisco Guterres`
  - **`C2_rl_aodr_v2`:** `F1=1.000`, `TSR=1.0`, `FSR=0.6666666666666666`, `BoardTok=60`, `Barrier=1484ms`
    - Ev Agent 25 (strict_silent): `<SILENT/>`
    - Ans[0]: `Francisco Guterres`

## [2] `musique_ans` | `3hop2__127483_156850_10557` | `G=64`
- **Question:** What was the language Auctor comes from during the era of Fastrada's spouse later known as?
- **Gold:** `['Medieval Latin']`
  - **`B0_vanilla_broadcast`:** `F1=0.667`, `TSR=0.0`, `FSR=0.0`, `BoardTok=4465`, `Barrier=8346ms`
    - Ev Agent 3 (active_speech): `### SHARED BOARD UPDATE FROM AGENT 3 Based on my private shard, I can confirm that Fastrada's spouse, Charlemagne, was a Frankish king. During his reign, the Frankish kingdom was a predominantly Latin`
    - Ans[0]: `Latin`
  - **`B1b_balanced_silence`:** `F1=0.000`, `TSR=0.9836065573770492`, `FSR=0.3333333333333333`, `BoardTok=60`, `Barrier=935ms`
    - Ev Agent 3 (active_speech): `Fastrada's spouse, Charlemagne, was a Frankish king, and the Frankish people spoke Old Frankish.`
    - Ans[0]: `Old Frankish`
  - **`B1_rl_como_loo`:** `F1=0.500`, `TSR=0.9344262295081968`, `FSR=0.0`, `BoardTok=112`, `Barrier=1293ms`
    - Ev Agent 3 (active_speech): `Fastrada's spouse, Charlemagne, was a Frankish king, and the Frankish people spoke Old Frankish.`
    - Ans[0]: `Auctor comes from Latin.`
  - **`C2_rl_aodr_v2`:** `F1=0.484`, `TSR=1.0`, `FSR=1.0`, `BoardTok=0`, `Barrier=1909ms`
    - Ev Agent 3 (strict_silent): `<SILENT/>`
    - Ans[0]: `Latin`

## [3] `musique_ans` | `4hop1__711773_508773_85832_745702` | `G=64`
- **Question:** Who's the son of the Italian navigator who explored the eastern coast of the continent Manuel Balbi was born in?
- **Gold:** `['Sebastian Cabot']`
  - **`B0_vanilla_broadcast`:** `F1=0.969`, `TSR=0.0`, `FSR=0.0`, `BoardTok=4395`, `Barrier=7968ms`
    - Ev Agent 7 (active_speech): `### AGENT 7'S CONTRIBUTION  From my private shard, I found a mention of John Cabot's background. He was a Venetian navigator, but I couldn't find any information about his son. However, I did find a m`
    - Ans[0]: `Guadalajara, Jalisco, Mexico`
  - **`B1b_balanced_silence`:** `F1=1.000`, `TSR=0.9666666666666667`, `FSR=1.0`, `BoardTok=43`, `Barrier=964ms`
    - Ev Agent 7 (strict_silent): `<SILENT/>`
    - Ans[0]: `Sebastian Cabot`
  - **`B1_rl_como_loo`:** `F1=0.795`, `TSR=0.75`, `FSR=0.5`, `BoardTok=460`, `Barrier=3293ms`
    - Ev Agent 7 (active_speech): `I have a fact that might be relevant:  John Cabot's son was Sebastian Cabot.`
    - Ans[0]: `Sebastian Cabot was the son of John Cabot, but the question asks for the father of Manuel Balbi. Agent 17's shard states that Manuel Balbi w`
  - **`C2_rl_aodr_v2`:** `F1=0.165`, `TSR=1.0`, `FSR=1.0`, `BoardTok=0`, `Barrier=1912ms`
    - Ev Agent 7 (strict_silent): `<SILENT/>`
    - Ans[0]: `Prince Henry the Navigator was the son of King João I of Portugal, not an Italian navigator. However, the question asks for the son of an It`

## [4] `musique_ans` | `3hop1__79462_91850_685675` | `G=64`
- **Question:** What team is the person who hit the first home run at the new stadium where the american league Wildcard game will be played a member of?
- **Gold:** `['New York Yankees', 'baseball', 'Yankees']`
  - **`B0_vanilla_broadcast`:** `F1=0.938`, `TSR=0.0`, `FSR=0.0`, `BoardTok=4776`, `Barrier=9693ms`
    - Ev Agent 2 (active_speech): `I don't have any information about the new stadium or the American League Wildcard game. However, I can share that the person mentioned in my shard, Jorge Posada, played for the New York Yankees.`
    - Ans[0]: `The New York Yankees.`
  - **`B1b_balanced_silence`:** `F1=0.906`, `TSR=0.9180327868852459`, `FSR=0.3333333333333333`, `BoardTok=188`, `Barrier=1628ms`
    - Ev Agent 2 (strict_silent): `<SILENT/>`
    - Ans[0]: `Yankees`
  - **`B1_rl_como_loo`:** `F1=0.574`, `TSR=0.7540983606557377`, `FSR=0.0`, `BoardTok=714`, `Barrier=3978ms`
    - Ev Agent 2 (active_speech): `Jorge Posada played for the New York Yankees.`
    - Ans[0]: `...New York Yankees...`
  - **`C2_rl_aodr_v2`:** `F1=0.032`, `TSR=1.0`, `FSR=1.0`, `BoardTok=0`, `Barrier=1968ms`
    - Ev Agent 2 (strict_silent): `<SILENT/>`
    - Ans[0]: `None`

## [5] `graphwalks` | `gw_parents_0229` | `G=32`
- **Question:** Directed Graph Operation (parents): Find the parents of node 92fb0c6d17.
Return the resulting set of node IDs as a comma-separated list (or `[]` if empty).
- **Gold:** `['8065d07da4', '96b9bff013']`
  - **`B0_vanilla_broadcast`:** `F1=0.520`, `TSR=0.0`, `FSR=0.0`, `BoardTok=1832`, `Barrier=7496ms`
    - Ev Agent 9 (active_speech): `### SHARED BOARD UPDATE From my private shard, I observe that node 92fb0c6d17 is connected to node 8065d07da4.`
    - Ans[0]: `185e65bc40, 96b9bff013`
  - **`B1b_balanced_silence`:** `F1=0.190`, `TSR=0.0`, `FSR=0.0`, `BoardTok=586`, `Barrier=4144ms`
    - Ev Agent 9 (active_speech): `8065d07da4 -> 92fb0c6d17`
    - Ans[0]: `185e65bc40, 8065d07da4, 8e98d81f82, 8c6744c9d4, 6cdd60ea00, fed33392d3, 65ded5353c, 289dff0766, 5b8add2a5d, ed265bc903, 5c04925674, 1651cf0d`
  - **`B1_rl_como_loo`:** `F1=0.569`, `TSR=0.0`, `FSR=0.0`, `BoardTok=411`, `Barrier=4001ms`
    - Ev Agent 9 (active_speech): `8065d07da4 -> 92fb0c6d17`
    - Ans[0]: `8065d07da4, 2f2b265625, 96b9bff013, 5b8add2a5d, ebfd0c6a964`
  - **`C2_rl_aodr_v2`:** `F1=0.909`, `TSR=0.7333333333333333`, `FSR=0.5`, `BoardTok=203`, `Barrier=2835ms`
    - Ev Agent 9 (active_speech): `### DIRECT ANSWER 8065d07da4 -> 92fb0c6d17`
    - Ans[0]: `8065d07da4, 96b9bff013`

## [6] `graphwalks` | `gw_parents_0226` | `G=32`
- **Question:** Directed Graph Operation (parents): Find the parents of node 9de6d14fff.
Return the resulting set of node IDs as a comma-separated list (or `[]` if empty).
- **Gold:** `['d3d9446802', '6855456e2f', 'eddea82ad2']`
  - **`B0_vanilla_broadcast`:** `F1=0.350`, `TSR=0.0`, `FSR=0.0`, `BoardTok=1445`, `Barrier=7164ms`
    - Ev Agent 12 (active_speech): `### SHARED SUMMARY From my private shard, I observed that node 6855456e2f has a directed edge to 9de6d14fff.`
    - Ans[0]: `eddea82ad2, a97da629b0, a3c65c2974, d3d9446802, 32bb90e897, 115f895031, d6baf65e0b, 11b9842e0a, 37693cfc74, f7e6c85504`
  - **`B1b_balanced_silence`:** `F1=0.364`, `TSR=0.0`, `FSR=0.0`, `BoardTok=455`, `Barrier=3722ms`
    - Ev Agent 12 (active_speech): `7f39f8317f -> 9de6d14fff`
    - Ans[0]: `7f39f8317f, eddea82ad2`
  - **`B1_rl_como_loo`:** `F1=0.034`, `TSR=0.0`, `FSR=0.0`, `BoardTok=385`, `Barrier=4104ms`
    - Ev Agent 12 (active_speech): ``6855456e2f -> 9de6d14fff``
    - Ans[0]: `8e296a067a, 7f1de29e6d`
  - **`C2_rl_aodr_v2`:** `F1=0.656`, `TSR=0.0`, `FSR=0.0`, `BoardTok=520`, `Barrier=4575ms`
    - Ev Agent 12 (active_speech): `6855456e2f -> 9de6d14fff`
    - Ans[0]: `6855456e2f, eddea82ad2`

## [7] `graphwalks` | `gw_bfs_0709` | `G=32`
- **Question:** Directed Graph Operation (bfs): Perform a BFS from node f0935e4cd5 and return only the nodes at exactly depth 1 (not nodes at intermediate depths).
Return the resulting set of node IDs as a comma-separated list (or `[]` 
- **Gold:** `['86d7c8a08b', '1f3202d820', '82489c9737', 'f2201f5191', '0245952ecf']`
  - **`B0_vanilla_broadcast`:** `F1=0.000`, `TSR=0.0`, `FSR=0.0`, `BoardTok=1815`, `Barrier=14114ms`
    - Ev Agent 23 (active_speech): `I have the following nodes in my shard with an edge to f0935e4cd5: 0245952ecf, 86d7c8a08b, 82489c9737.`
    - Ans[0]: `8f19793b26, 7c82fab8c8, 6c29793a14, 0ebcc77dc7, bca82e41ee`
  - **`B1b_balanced_silence`:** `F1=0.456`, `TSR=0.0`, `FSR=0.0`, `BoardTok=469`, `Barrier=8093ms`
    - Ev Agent 23 (active_speech): ``f0935e4cd5 -> 0245952ecf, f0935e4cd5 -> 86d7c8a08b, f0935e4cd5 -> 82489c9737``
    - Ans[0]: `7a614fd06c, 8b0d268963, 0245952ecf, 86d7c8a08b, 82489c9737`
  - **`B1_rl_como_loo`:** `F1=0.750`, `TSR=0.0`, `FSR=0.0`, `BoardTok=711`, `Barrier=9125ms`
    - Ev Agent 23 (active_speech): ``f0935e4cd5 -> 0245952ecf, f0935e4cd5 -> 86d7c8a08b, f0935e4cd5 -> 82489c9737``
    - Ans[0]: `0245952ecf, 86d7c8a08b, 82489c9737`
  - **`C2_rl_aodr_v2`:** `F1=0.000`, `TSR=0.03225806451612903`, `FSR=0.0`, `BoardTok=956`, `Barrier=11142ms`
    - Ev Agent 23 (active_speech): `43ec517d68 -> 34173cb38f 9778d5d219 -> 0fcbc61acd 9778d5d219 -> fe131d7f5a 9778d5d219 -> 81dc9bdb52 9778d5d219 -> 3cec07e9ba fe9fc289c3 -> 22fb0cee7e fe9fc289c3 -> 28fc`
    - Ans[0]: `8a146f1a3d, dd77279f7d, 66be31e4c4, 7d12b66d3d, 8dd48d6a2e, 06997f04a7, 351b33587c`

## [8] `graphwalks` | `gw_parents_0358` | `G=32`
- **Question:** Directed Graph Operation (parents): Find the parents of node a081cab429.
Return the resulting set of node IDs as a comma-separated list (or `[]` if empty).
- **Gold:** `['cdd96eedd7', '4d630f9347']`
  - **`B0_vanilla_broadcast`:** `F1=0.667`, `TSR=0.0`, `FSR=0.0`, `BoardTok=1832`, `Barrier=10039ms`
    - Ev Agent 3 (active_speech): `### SHARED SUMMARY From my private shard, I have the following directed edges: 580760fb5d -> f81398ac72 4d630f9347 -> a081cab429  I also have the following nodes in my shard: a081cab429  ### SHARED QU`
    - Ans[0]: `4d630f9347`
  - **`B1b_balanced_silence`:** `F1=0.473`, `TSR=0.0`, `FSR=0.0`, `BoardTok=310`, `Barrier=5193ms`
    - Ev Agent 3 (active_speech): ``4d630f9347 -> a081cab429``
    - Ans[0]: `4d630f9347, 887caadc36`
  - **`B1_rl_como_loo`:** `F1=0.469`, `TSR=0.0`, `FSR=0.0`, `BoardTok=310`, `Barrier=7230ms`
    - Ev Agent 3 (active_speech): ``4d630f9347 -> a081cab429``
    - Ans[0]: `4d630f9347, d3a1dd98341`
  - **`C2_rl_aodr_v2`:** `F1=0.016`, `TSR=0.967741935483871`, `FSR=0.0`, `BoardTok=30`, `Barrier=6241ms`
    - Ev Agent 3 (leaky_silent): `### DIRECTED GRAPH OPERATION (PARENTS) - ROUND 1  <SILENT/>`
    - Ans[0]: `[]`

## [9] `longmemeval_s` | `e5ba910e_abs` | `G=64`
- **Question:** [2023/05/30 (Tue) 17:19] What is the total cost of my recently purchased headphones and the iPad?
- **Gold:** `['The information provided is not enough. You mentioned purchasing a headphone, but you did not mention the iPad.']`
  - **`B0_vanilla_broadcast`:** `F1=0.000`, `TSR=0.0`, `FSR=0.0`, `BoardTok=5743`, `Barrier=13395ms`
    - Ev Agent 45 (active_speech): `### SHARED BOARD [Agent 45's contribution]  I've been assisting the user with their questions about the Samsung Galaxy Watch Active2 and the Sony WH-1000XM4 headphones. They recently purchased the hea`
    - Ans[0]: `$678.98 ($378 for the Sony WH-1000XM4 headphones and $300 for the iPad, based on Agent 44 and Agent 45's shared information)`
  - **`B1b_balanced_silence`:** `F1=0.000`, `TSR=0.9841269841269841`, `FSR=1.0`, `BoardTok=25`, `Barrier=3987ms`
    - Ev Agent 45 (strict_silent): `<SILENT/>`
    - Ans[0]: `...$378 + iPad cost (unknown)`
  - **`B1_rl_como_loo`:** `F1=0.141`, `TSR=0.9682539682539683`, `FSR=0.0`, `BoardTok=106`, `Barrier=4758ms`
    - Ev Agent 45 (active_speech): `I don't have any information about an iPad being purchased. However, I do have the following fact from a previous conversation:  * The user purchased the Sony WH-1000XM4 wireless noise-cancelling head`
    - Ans[0]: `$378 (headphones) + $0 (no information about iPad purchase) = $378`
  - **`C2_rl_aodr_v2`:** `F1=0.984`, `TSR=1.0`, `FSR=1.0`, `BoardTok=0`, `Barrier=4957ms`
    - Ev Agent 45 (strict_silent): `<SILENT/>`
    - Ans[0]: `...No information available in the shared board or my private shard regarding the total cost of the headphones and iPad. The conversation wa`

## [10] `longmemeval_s` | `e48988bc` | `G=64`
- **Question:** [2023/05/30 (Tue) 23:26] I was looking back at our previous conversation about environmentally responsible supply chain practices, and I was wondering if you could remind me of the company you mentioned that's doing a gr
- **Gold:** `['Patagonia']`
  - **`B0_vanilla_broadcast`:** `F1=0.039`, `TSR=0.0`, `FSR=0.0`, `BoardTok=4728`, `Barrier=12479ms`
    - Ev Agent 54 (active_speech): `### AGENT 54'S SHARED MESSAGE I have information about Patagonia's environmentally responsible supply chain practices. They use sustainable materials, green transportation, optimized packaging, waste `
    - Ans[0]: `Patagonia and ArtResin are two companies that have been mentioned as doing a great job with sustainability in the shared board. Patagonia us`
  - **`B1b_balanced_silence`:** `F1=0.821`, `TSR=0.9841269841269841`, `FSR=0.0`, `BoardTok=22`, `Barrier=3577ms`
    - Ev Agent 54 (active_speech): `Patagonia.`
    - Ans[0]: `Patagonia.`
  - **`B1_rl_como_loo`:** `F1=0.971`, `TSR=0.9365079365079365`, `FSR=0.0`, `BoardTok=127`, `Barrier=5136ms`
    - Ev Agent 54 (active_speech): `Patagonia.`
    - Ans[0]: `Patagonia`
  - **`C2_rl_aodr_v2`:** `F1=1.000`, `TSR=1.0`, `FSR=0.0`, `BoardTok=98`, `Barrier=5208ms`
    - Ev Agent 54 (active_speech): `### AGENT 54 SHARD [Session answer_ultrachat_174360 | Date: 2023/05/28 (Sun) 16:39] USER: How does the company ensure its supply chain is environmentally responsible? ASSISTANT: ...  USER: Can you giv`
    - Ans[0]: `Patagonia`

## [11] `longmemeval_s` | `7e00a6cb` | `G=64`
- **Question:** [2023/05/30 (Tue) 21:40] I'm planning my trip to Amsterdam again and I was wondering, what was the name of that hostel near the Red Light District that you recommended last time?
- **Gold:** `['International Budget Hostel']`
  - **`B0_vanilla_broadcast`:** `F1=0.036`, `TSR=0.0`, `FSR=0.0`, `BoardTok=4586`, `Barrier=13218ms`
    - Ev Agent 9 (active_speech): `**Agent 9's Private Shard Summary**  I recall the previous conversation about budget-friendly hostels in Amsterdam. The user asked for recommendations, and I provided a list of options. One of the hos`
    - Ans[0]: `Unfortunately, none of the agents have any information about a hostel near the Red Light District in Amsterdam from a previous conversation.`
  - **`B1b_balanced_silence`:** `F1=1.000`, `TSR=1.0`, `FSR=0.0`, `BoardTok=10`, `Barrier=3280ms`
    - Ev Agent 9 (active_speech): `International Budget Hostel`
    - Ans[0]: `International Budget Hostel`
  - **`B1_rl_como_loo`:** `F1=1.000`, `TSR=1.0`, `FSR=0.0`, `BoardTok=10`, `Barrier=4111ms`
    - Ev Agent 9 (active_speech): `International Budget Hostel`
    - Ans[0]: `International Budget Hostel`
  - **`C2_rl_aodr_v2`:** `F1=0.042`, `TSR=1.0`, `FSR=1.0`, `BoardTok=0`, `Barrier=5348ms`
    - Ev Agent 9 (strict_silent): `<SILENT/>`
    - Ans[0]: `There is no information in my shard or the shared board about a hostel near the Red Light District in Amsterdam that I recommended last time`

## [12] `longmemeval_s` | `1e043500` | `G=64`
- **Question:** [2023/05/30 (Tue) 19:19] What is the name of the playlist I created on Spotify?
- **Gold:** `['Summer Vibes']`
  - **`B0_vanilla_broadcast`:** `F1=0.067`, `TSR=0.0`, `FSR=0.0`, `BoardTok=4513`, `Barrier=12136ms`
    - Ev Agent 23 (active_speech): `### AGENT 23'S SHARED SUMMARY I've been assisting the user with various topics, including music streaming services, guitar learning resources, and music festivals. The user has been enjoying a playlis`
    - Ans[0]: `There is no information in the shared board or private shard about the name of the playlist created on Spotify. The conversation was about s`
  - **`B1b_balanced_silence`:** `F1=1.000`, `TSR=1.0`, `FSR=0.0`, `BoardTok=6`, `Barrier=3215ms`
    - Ev Agent 23 (active_speech): `Summer Vibes`
    - Ans[0]: `Summer Vibes`
  - **`B1_rl_como_loo`:** `F1=1.000`, `TSR=1.0`, `FSR=0.0`, `BoardTok=6`, `Barrier=4046ms`
    - Ev Agent 23 (active_speech): `Summer Vibes`
    - Ans[0]: `Summer Vibes`
  - **`C2_rl_aodr_v2`:** `F1=0.016`, `TSR=1.0`, `FSR=0.0`, `BoardTok=100`, `Barrier=6149ms`
    - Ev Agent 23 (active_speech): `### PRIVATE CONTEXT SHARD [Session answer_3e012175 | Date: 2023/05/21 (Sun) 13:13] USER: I've been trying to get back into playing the guitar, can you recommend some online resources besides Fender Pl`
    - Ans[0]: `...`

## [13] `babilong` | `babilong_qa2_16k_001` | `G=16`
- **Question:** Where is the milk?
- **Gold:** `['garden']`
  - **`B0_vanilla_broadcast`:** `F1=0.056`, `TSR=0.0`, `FSR=0.0`, `BoardTok=1161`, `Barrier=3171ms`
    - Ev Agent 0 (active_speech): `### AGENT 0'S SHARED SUMMARY I found a mention of a picnic with a "picnic dinner" on May 24.`
    - Ans[0]: `Sandra put down the milk in the text.`
  - **`B1b_balanced_silence`:** `F1=0.042`, `TSR=1.0`, `FSR=0.75`, `BoardTok=29`, `Barrier=891ms`
    - Ev Agent 0 (strict_silent): `<SILENT/>`
    - Ans[0]: `At school.`
  - **`B1_rl_como_loo`:** `F1=0.062`, `TSR=0.5`, `FSR=0.08333333333333333`, `BoardTok=339`, `Barrier=1737ms`
    - Ev Agent 0 (active_speech): `<Agent 0's Shard>  * Grandfather took us down street to be measured for some new patten leather shoes at Mr. Freshour's millinery * We wore them over to show to Aunt Ann and she said they were the ver`
    - Ans[0]: `Sandra put down the milk.`
  - **`C2_rl_aodr_v2`:** `F1=0.191`, `TSR=1.0`, `FSR=0.9166666666666666`, `BoardTok=99`, `Barrier=2068ms`
    - Ev Agent 0 (strict_silent): `<SILENT/>`
    - Ans[0]: `There is no mention of milk in the shared board or my private shard.`
  - **`B1_babilong_extractive_como`:** `F1=0.090`, `TSR=0.0`, `FSR=0.08333333333333333`, `BoardTok=1312`, `Barrier=3353ms`
    - Ev Agent 0 (active_speech): `Here are the relevant fact sentences:  * Grandfather took us down street to be measured for some new patten leather shoes at Mr. Freshour's millinery. * We wore them over to show to Aunt Ann and she s`
    - Ans[0]: `John travelled to the garden, Mary travelled to the garden, John went back to the garden, Sandra got the milk there, Mary grabbed the milk t`

## [14] `babilong` | `babilong_qa1_16k_007` | `G=16`
- **Question:** Where is Sandra?
- **Gold:** `['bathroom']`
  - **`B0_vanilla_broadcast`:** `F1=0.588`, `TSR=0.0`, `FSR=0.0`, `BoardTok=1361`, `Barrier=2152ms`
    - Ev Agent 12 (active_speech): `### SHARED BOARD **Agent 12's Contribution** I've analyzed my private shard and found a few relevant clues: - The text mentions Sandra travelling to the bathroom. - The phrase "Sandra travelled to the`
    - Ans[0]: `Sandra travelled to the bathroom.`
  - **`B1b_balanced_silence`:** `F1=0.000`, `TSR=1.0`, `FSR=0.5`, `BoardTok=10`, `Barrier=634ms`
    - Ev Agent 12 (strict_silent): `<SILENT/>`
    - Ans[0]: `The office.`
  - **`B1_rl_como_loo`:** `F1=0.537`, `TSR=0.42857142857142855`, `FSR=0.0`, `BoardTok=276`, `Barrier=1359ms`
    - Ev Agent 12 (active_speech): `I have a fact that might be relevant: Sandra travelled to the bathroom.`
    - Ans[0]: `the bathroom`
  - **`C2_rl_aodr_v2`:** `F1=0.062`, `TSR=1.0`, `FSR=1.0`, `BoardTok=0`, `Barrier=983ms`
    - Ev Agent 12 (strict_silent): `<SILENT/>`
    - Ans[0]: `There is no mention of Sandra in the provided text.`
  - **`B1_babilong_extractive_como`:** `F1=0.000`, `TSR=1.0`, `FSR=0.5`, `BoardTok=10`, `Barrier=657ms`
    - Ev Agent 12 (strict_silent): `<SILENT/>`
    - Ans[0]: `Sandra is at the office.`
  - **`C2_rl_aodr_v2_extractive`:** `F1=0.000`, `TSR=1.0`, `FSR=0.5`, `BoardTok=10`, `Barrier=798ms`
    - Ev Agent 12 (strict_silent): `<SILENT/>`
    - Ans[0]: `The office.`

## [15] `babilong` | `babilong_qa3_16k_003` | `G=16`
- **Question:** Where was the apple before the bedroom?
- **Gold:** `['garden']`
  - **`B0_vanilla_broadcast`:** `F1=0.128`, `TSR=None`, `FSR=0.0`, `BoardTok=990`, `Barrier=3055ms`
    - Ev Agent 0 (active_speech): `### AGENT 0'S SHARED SUMMARY The text mentions a boy who received letters from Christian, which caused his mother to worry about him leaving. The mother kept the letters and was afraid of another one `
    - Ans[0]: `There is no clear information about the apple's location before the bedroom in the provided text. However, Agent 11 mentioned that Sandra to`
  - **`B1b_balanced_silence`:** `F1=0.312`, `TSR=None`, `FSR=0.9375`, `BoardTok=10`, `Barrier=661ms`
    - Ev Agent 0 (strict_silent): `<SILENT/>`
    - Ans[0]: `the kitchen`
  - **`B1_rl_como_loo`:** `F1=0.205`, `TSR=None`, `FSR=0.375`, `BoardTok=239`, `Barrier=1548ms`
    - Ev Agent 0 (strict_silent): `<SILENT/>`
    - Ans[0]: `the yard`
  - **`C2_rl_aodr_v2`:** `F1=0.000`, `TSR=None`, `FSR=1.0`, `BoardTok=0`, `Barrier=1003ms`
    - Ev Agent 0 (strict_silent): `<SILENT/>`
    - Ans[0]: `There is no mention of an apple in the provided text, so the answer is unknown.`
  - **`B1_babilong_extractive_como`:** `F1=0.087`, `TSR=None`, `FSR=0.8125`, `BoardTok=164`, `Barrier=2756ms`
    - Ev Agent 0 (strict_silent): `<SILENT/>`
    - Ans[0]: `The apple was in the room below the bedroom, as Arne was singing in the room below, and Daniel discarded the football there.`

## [16] `babilong` | `babilong_qa1_16k_002` | `G=16`
- **Question:** Where is Mary?
- **Gold:** `['kitchen']`
  - **`B0_vanilla_broadcast`:** `F1=0.064`, `TSR=0.0`, `FSR=0.0`, `BoardTok=872`, `Barrier=2796ms`
    - Ev Agent 4 (active_speech): `### MESSAGE FROM AGENT 4 I've found a mention of a person named "Correggio" in my shard, but it doesn't seem relevant to the question about Mary. However, I did find a mention of a person named "Maste`
    - Ans[0]: `There is no clear answer to the question "Where is Mary?" as there are multiple mentions of people named Mary in the text, but it's not clea`
  - **`B1b_balanced_silence`:** `F1=1.000`, `TSR=1.0`, `FSR=0.5`, `BoardTok=11`, `Barrier=672ms`
    - Ev Agent 4 (strict_silent): `<SILENT/>`
    - Ans[0]: `The kitchen.`
  - **`B1_rl_como_loo`:** `F1=0.319`, `TSR=0.42857142857142855`, `FSR=0.5`, `BoardTok=255`, `Barrier=2094ms`
    - Ev Agent 4 (strict_silent): `<SILENT/>`
    - Ans[0]: `Derby or Lichfield, as Dr. Darwin attended to the health of the poor in those cities, and Mary journeyed to the kitchen, but no specific loc`
  - **`C2_rl_aodr_v2`:** `F1=0.025`, `TSR=1.0`, `FSR=1.0`, `BoardTok=0`, `Barrier=907ms`
    - Ev Agent 4 (strict_silent): `<SILENT/>`
    - Ans[0]: `There is no mention of Mary in the provided private shard or the shared board.`
  - **`B1_babilong_extractive_como`:** `F1=0.190`, `TSR=0.8571428571428571`, `FSR=0.5`, `BoardTok=274`, `Barrier=2092ms`
    - Ev Agent 4 (strict_silent): `<SILENT/>`
    - Ans[0]: `There is no mention of Mary in the shared board or private shard.`
  - **`C2_rl_aodr_v2_extractive`:** `F1=0.025`, `TSR=1.0`, `FSR=1.0`, `BoardTok=0`, `Barrier=870ms`
    - Ev Agent 4 (strict_silent): `<SILENT/>`
    - Ans[0]: `There is no information about Mary in the provided text.`

## [17] `babilong` | `babilong_qa2_64k_006` | `G=64`
- **Question:** Where is the milk?
- **Gold:** `['kitchen']`
  - **`B0_vanilla_broadcast`:** `F1=0.698`, `TSR=0.0`, `FSR=0.0`, `BoardTok=4214`, `Barrier=11165ms`
    - Ev Agent 0 (active_speech): `### AGENT 0'S SHARED INFORMATION  The scene is set in a fort, and the two characters, Havens and Sam, are sneaking in. They're trying to avoid detection, but the noise from a boulder crashing down the`
    - Ans[0]: `There is no mention of milk in the provided text, but Agent 41's shard suggests that the milk is likely to be found in the kitchen, as Peter`
  - **`B1b_balanced_silence`:** `F1=0.031`, `TSR=1.0`, `FSR=0.7142857142857143`, `BoardTok=35`, `Barrier=2119ms`
    - Ev Agent 0 (strict_silent): `<SILENT/>`
    - Ans[0]: `there`
  - **`B1_rl_como_loo`:** `F1=0.553`, `TSR=0.34`, `FSR=0.14285714285714285`, `BoardTok=1117`, `Barrier=7188ms`
    - Ev Agent 0 (strict_silent): `<SILENT/>`
    - Ans[0]: `the kitchen`
  - **`C2_rl_aodr_v2`:** `F1=0.047`, `TSR=1.0`, `FSR=0.9285714285714286`, `BoardTok=10`, `Barrier=2663ms`
    - Ev Agent 0 (strict_silent): `<SILENT/>`
    - Ans[0]: `there`
  - **`B1_babilong_extractive_como`:** `F1=0.047`, `TSR=0.38`, `FSR=0.35714285714285715`, `BoardTok=3613`, `Barrier=11454ms`
    - Ev Agent 0 (strict_silent): `<SILENT/>`
    - Ans[0]: `John went to the bathroom, Daniel travelled to the kitchen, John grabbed the milk there, and John took the milk there.`

## [18] `babilong` | `babilong_qa2_64k_004` | `G=64`
- **Question:** Where is the apple?
- **Gold:** `['kitchen']`
  - **`B0_vanilla_broadcast`:** `F1=0.000`, `TSR=0.0`, `FSR=0.0`, `BoardTok=4452`, `Barrier=11523ms`
    - Ev Agent 1 (active_speech): `### AGENT 1 SHARED SUMMARY The scene is set in the morning, with Lord Evandale being released from prison and helping to quell a mutiny at Tillietudlem Castle. The mutineers are disarmed and ordered t`
    - Ans[0]: `There is no mention of an apple in the provided text.`
  - **`B1b_balanced_silence`:** `F1=0.016`, `TSR=0.9782608695652174`, `FSR=0.8888888888888888`, `BoardTok=74`, `Barrier=3453ms`
    - Ev Agent 1 (strict_silent): `<SILENT/>`
    - Ans[0]: `there`
  - **`B1_rl_como_loo`:** `F1=0.000`, `TSR=0.9347826086956522`, `FSR=0.7222222222222222`, `BoardTok=181`, `Barrier=4605ms`
    - Ev Agent 1 (strict_silent): `<SILENT/>`
    - Ans[0]: `There`
  - **`C2_rl_aodr_v2`:** `F1=0.000`, `TSR=1.0`, `FSR=1.0`, `BoardTok=0`, `Barrier=2858ms`
    - Ev Agent 1 (strict_silent): `<SILENT/>`
    - Ans[0]: `There is no mention of an apple in the provided text.`
  - **`B1_babilong_extractive_como`:** `F1=0.001`, `TSR=0.6086956521739131`, `FSR=0.5`, `BoardTok=2549`, `Barrier=8958ms`
    - Ev Agent 1 (strict_silent): `<SILENT/>`
    - Ans[0]: `... Sandra put down the apple there, and Daniel dropped the apple, and Mary left the football, and Mary got the football there, and Mary wen`

## [19] `babilong` | `babilong_qa2_128k_006` | `G=128`
- **Question:** Where is the milk?
- **Gold:** `['kitchen']`
  - **`B0_vanilla_broadcast`:** `F1=0.023`, `TSR=0.0`, `FSR=0.0`, `BoardTok=7094`, `Barrier=37911ms`
    - Ev Agent 0 (active_speech): `### AGENT 0'S SHARED SUMMARY I've found a mention of "Sandra travelled to the kitchen" in my private shard. This might be relevant to the question "Where is the milk?" as it implies that Sandra is in `
    - Ans[0]: `The kitchen.`
  - **`B1b_balanced_silence`:** `F1=0.000`, `TSR=0.963963963963964`, `FSR=0.8235294117647058`, `BoardTok=108`, `Barrier=4851ms`
    - Ev Agent 0 (strict_silent): `<SILENT/>`
    - Ans[0]: `Tring Park Stud`
  - **`B1_rl_como_loo`:** `F1=0.000`, `TSR=0.6306306306306306`, `FSR=0.6470588235294118`, `BoardTok=1059`, `Barrier=11118ms`
    - Ev Agent 0 (strict_silent): `<SILENT/>`
    - Ans[0]: `John put down the milk.`
  - **`C2_rl_aodr_v2`:** `F1=0.000`, `TSR=1.0`, `FSR=1.0`, `BoardTok=0`, `Barrier=6046ms`
    - Ev Agent 0 (strict_silent): `<SILENT/>`
    - Ans[0]: `There is no mention of milk in the provided text.`
  - **`B1_babilong_extractive_como`:** `F1=0.009`, `TSR=0.4774774774774775`, `FSR=0.35294117647058826`, `BoardTok=5649`, `Barrier=32889ms`
    - Ev Agent 0 (active_speech): `Here are the relevant fact sentences:  * Monroe could not sail in midwinter with his family, so they remained until the following spring. * Paine made preparations to return to America with them, and `
    - Ans[0]: `... Havre, New Rochelle, Philadelphia, and possibly other locations mentioned in the text, but there is no specific information about the mi`

## [20] `babilong` | `babilong_qa2_128k_007` | `G=128`
- **Question:** Where is the milk?
- **Gold:** `['garden']`
  - **`B0_vanilla_broadcast`:** `F1=0.000`, `TSR=0.0`, `FSR=0.0`, `BoardTok=10116`, `Barrier=48058ms`
    - Ev Agent 18 (active_speech): `### SHARED BOARD **Agent 18's Contribution** I've observed that the story mentions a letter being given to a boy to deliver to Mrs. Minster's daughter. The boy is instructed to give it to her directly`
    - Ans[0]: `...the milk is not explicitly mentioned in the text, but based on the shared board, Agent 125's observation suggests that the fugitive insur`
  - **`B1b_balanced_silence`:** `F1=0.000`, `TSR=0.9919354838709677`, `FSR=0.75`, `BoardTok=90`, `Barrier=4774ms`
    - Ev Agent 18 (strict_silent): `<SILENT/>`
    - Ans[0]: `there`
  - **`B1_rl_como_loo`:** `F1=0.000`, `TSR=0.532258064516129`, `FSR=0.75`, `BoardTok=1482`, `Barrier=12711ms`
    - Ev Agent 18 (strict_silent): `<SILENT/>`
    - Ans[0]: `the bucket of milk`
  - **`C2_rl_aodr_v2`:** `F1=0.000`, `TSR=1.0`, `FSR=1.0`, `BoardTok=0`, `Barrier=6450ms`
    - Ev Agent 18 (strict_silent): `<SILENT/>`
    - Ans[0]: `Horace's bucket of milk`
  - **`B1_babilong_extractive_como`:** `F1=0.000`, `TSR=0.7096774193548387`, `FSR=0.75`, `BoardTok=2149`, `Barrier=13982ms`
    - Ev Agent 18 (strict_silent): `<SILENT/>`
    - Ans[0]: `The milk is in the pantry, as mentioned in the fact sentence: "Ezra rummaged in the adjoining pantry for the household bottle of brandy."`

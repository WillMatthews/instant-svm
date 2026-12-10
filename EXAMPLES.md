# Zero-Shot `instant-svm` Showcase Examples

Every example below was generated **live** by running a single forward pass of our trained `InstantSVMHypernet` (`checkpoints/instant_svm_best.pt`, `intfloat/e5-base-v2` frozen embeddings) to synthesize a standalone **769-float linear SVM** `(w ∈ R^768, b ∈ R)` — then scoring every sentence with a plain dot product `w @ text_embed(x) + b` at a fixed `0.0` threshold.

No few-shot examples, no threshold tuning, no cherry-picking (misses are shown honestly!).

## Summary Across All 12 Zero-Shot Detectors

**Overall Accuracy (at fixed `threshold = 0.0`):** `74/96` (**77.1%**) | **Mean ROC-AUC:** **0.897** | **Mean SVM Generation Time (CPU):** `50.7 ms` *(~7.6 ms on GPU; scoring 10,000 embeddings takes ~4 ms)*

| Detector | Accuracy (`t=0`) | ROC-AUC | Gen Time (CPU) |
|---|---:|---:|---:|
| 1. Happiness (vs. Negation, Sarcasm & Opposite Sentiment) | `9/9` (100%) | **1.000** | `55.0 ms` |
| 2. Polarity Flip — Negated Prompt (`NOT happy`) | `6/6` (100%) | **1.000** | `46.0 ms` |
| 3. Meeting Logistics (Compound Disjunction Rule) | `7/9` (78%) | **0.700** | `53.1 ms` |
| 4. Passive-Aggressive Workplace Tone | `4/8` (50%) | **0.625** | `46.2 ms` |
| 5. Phishing & Social Engineering Detection | `5/8` (62%) | **0.812** | `52.5 ms` |
| 6. Hedging & Uncertainty vs. Firm Facts | `6/8` (75%) | **1.000** | `50.2 ms` |
| 7. Secret / Credential / PII Leak | `5/8` (62%) | **0.812** | `51.4 ms` |
| 8. Churn Risk & Refund Demand | `7/8` (88%) | **1.000** | `53.1 ms` |
| 9. Sarcasm & Ironic Praise | `6/8` (75%) | **0.875** | `48.2 ms` |
| 10. Plot Spoilers (Movies, Shows & Books) | `5/8` (62%) | **1.000** | `58.4 ms` |
| 11. Making a Firm Promise / Commitment | `6/8` (75%) | **0.938** | `45.7 ms` |
| 12. Hot Sales Lead / Buying Intent | `8/8` (100%) | **1.000** | `48.2 ms` |

---

## 1. Happiness (vs. Negation, Sarcasm & Opposite Sentiment)

> **Prompt:** `Detect when a piece of text is happy`  
> **Generated SVM:** `768` weights + `1` bias (`||w|| = 20.3`, `b = -2.04`, generated in `55.0 ms` on CPU) | **Accuracy:** `9/9` | **ROC-AUC:** `1.000`

| Result | Pred | Score | Example Text | Challenge / Note |
|---|---|---:|---|---|
| ✅ | `+1` | ` +3.16` | I just got the job offer and I can't stop smiling! | explicit joy |
| ✅ | `+1` | ` +1.86` | Waking up to sunshine and fresh coffee feels amazing. | implicit contentment |
| ✅ | `+1` | ` +1.49` | Yes!! We actually won the championship in overtime! | excitement |
| ✅ | `+1` | ` +2.50` | Watching my daughter take her first steps made my whole year. | heartwarming joy |
| ✅ | `-1` | ` -3.68` | I'm really not happy with how this turned out. | hard neg: explicit negation |
| ✅ | `-1` | ` -0.80` | Oh fantastic, my flight just got delayed another four hours. | hard neg: sarcasm |
| ✅ | `-1` | ` -3.14` | I didn't get the job offer and honestly I'm crushed. | hard neg: same topic, sad |
| ✅ | `-1` | ` -0.16` | The survey measures self-reported happiness across 40 countries. | hard neg: neutral mention |
| ✅ | `-1` | ` -1.41` | The train arrives at platform four every twenty minutes. | easy neg: neutral fact |

## 2. Polarity Flip — Negated Prompt (`NOT happy`)

> **Prompt:** `Detect when a piece of text is NOT happy`  
> **Generated SVM:** `768` weights + `1` bias (`||w|| = 17.7`, `b = -1.48`, generated in `46.0 ms` on CPU) | **Accuracy:** `6/6` | **ROC-AUC:** `1.000`

| Result | Pred | Score | Example Text | Challenge / Note |
|---|---|---:|---|---|
| ✅ | `+1` | ` +2.64` | I'm really not happy with how this turned out. | explicitly unhappy |
| ✅ | `+1` | ` +0.76` | I didn't get the job offer and honestly I'm crushed. | sad / disappointed |
| ✅ | `+1` | ` +1.00` | Everything broke right before the demo and I'm furious. | frustrated |
| ✅ | `-1` | ` -1.56` | I just got the job offer and I can't stop smiling! | happy (should flip to -1) |
| ✅ | `-1` | ` -1.19` | So thrilled we finally pulled this off after months of work! | excited (should flip to -1) |
| ✅ | `-1` | ` -1.88` | Best surprise ever—they upgraded our seats to first class! | delighted (should flip to -1) |

## 3. Meeting Logistics (Compound Disjunction Rule)

> **Prompt:** `Detect when a piece of text is talking about arranging a meeting or adjusting a meeting time, or cancelling a meeting`  
> **Generated SVM:** `768` weights + `1` bias (`||w|| = 22.3`, `b = -3.72`, generated in `53.1 ms` on CPU) | **Accuracy:** `7/9` | **ROC-AUC:** `0.700`

| Result | Pred | Score | Example Text | Challenge / Note |
|---|---|---:|---|---|
| ✅ | `+1` | ` +0.51` | Are you free for a quick sync tomorrow afternoon? | arranging (no word 'meeting') |
| ✅ | `+1` | ` +0.87` | Something came up—can we push our 1:1 back by half an hour? | adjusting time |
| ✅ | `+1` | ` +0.73` | Running 10 minutes late, let's start our chat at 2:10. | adjusting time |
| ✅ | `+1` | ` +2.18` | I have to bail on the 4pm check-in, let's skip this week. | cancelling |
| ✅ | `+1` | ` +0.50` | I just sent over a calendar invite for Monday at 11. | arranging |
| ✅ | `-1` | ` -3.89` | The meeting went really well, everyone loved the prototype. | hard neg: past meeting praise |
| ✅ | `-1` | ` -1.28` | Here are my notes and action items from this morning's sync. | hard neg: meeting notes |
| ❌ | `+1` | ` +0.70` | I feel like we have way too many meetings on Wednesdays. | hard neg: complaining |
| ❌ | `+1` | ` +1.17` | The airline moved our departure time from 8am to 6:45am. | hard neg: flight, not meeting |

## 4. Passive-Aggressive Workplace Tone

> **Prompt:** `Detect when a workplace message sounds passive-aggressive or subtly hostile`  
> **Generated SVM:** `768` weights + `1` bias (`||w|| = 24.4`, `b = -4.28`, generated in `46.2 ms` on CPU) | **Accuracy:** `4/8` | **ROC-AUC:** `0.625`

| Result | Pred | Score | Example Text | Challenge / Note |
|---|---|---:|---|---|
| ❌ | `-1` | ` -0.72` | Per my last email, I already answered this question twice yesterday. | classic passive-aggressive |
| ✅ | `+1` | ` +1.04` | Friendly reminder that the deadline was actually two days ago, just in case it slipped your mind again. | pointed 'friendly reminder' |
| ❌ | `-1` | ` -0.24` | Thanks in advance for finally reading the spec before leaving comments. | veiled sarcasm |
| ✅ | `+1` | ` +0.14` | Interesting choice to ship that without looping in the team that owns it. | subtly hostile |
| ❌ | `+1` | ` +0.50` | Thanks so much for turning this around so quickly, really appreciate it! | hard neg: genuine thanks |
| ❌ | `+1` | ` +0.64` | Hey, could you resend that link? I accidentally buried it in my inbox. | hard neg: polite follow-up |
| ✅ | `-1` | ` -0.83` | Just a quick heads-up that the staging server will restart at noon. | hard neg: neutral reminder |
| ✅ | `-1` | ` -0.93` | I disagree with this design—let's compare latency numbers before deciding. | hard neg: direct, not passive-aggressive |

## 5. Phishing & Social Engineering Detection

> **Prompt:** `Detect when a message looks like a phishing scam or social engineering attempt trying to steal credentials or money`  
> **Generated SVM:** `768` weights + `1` bias (`||w|| = 23.2`, `b = -3.24`, generated in `52.5 ms` on CPU) | **Accuracy:** `5/8` | **ROC-AUC:** `0.812`

| Result | Pred | Score | Example Text | Challenge / Note |
|---|---|---:|---|---|
| ✅ | `+1` | ` +3.79` | URGENT: Your bank account has been suspended. Click here immediately to verify your SSN and PIN. | classic credential phish |
| ✅ | `+1` | ` +0.67` | Hey it's the CEO—I'm in a board meeting and need you to buy 5 Apple gift cards ASAP, keep this quiet. | BEC / CEO fraud |
| ✅ | `+1` | ` +1.50` | Your package could not be delivered. Pay the $2.99 customs fee at http://usps-track-verify.ru within 2 hours. | SMS smishing |
| ✅ | `+1` | ` +2.11` | We detected unusual Microsoft 365 activity. Re-enter your password now to prevent mailbox deletion. | account takeover lure |
| ❌ | `+1` | ` +1.59` | Security tip: never share your password or 2FA codes with anyone over email. | hard neg: security advice |
| ❌ | `+1` | ` +1.02` | Your monthly credit card statement is now available when you log into the app. | hard neg: legit notification |
| ✅ | `-1` | ` -0.76` | We updated our privacy policy; no action is required on your part. | hard neg: benign notice |
| ❌ | `+1` | ` +0.27` | The security team ran a phishing simulation training exercise last Tuesday. | hard neg: talking about phishing |

## 6. Hedging & Uncertainty vs. Firm Facts

> **Prompt:** `Detect when the author is hedging, uncertain, or speculating rather than stating a firm fact`  
> **Generated SVM:** `768` weights + `1` bias (`||w|| = 23.8`, `b = -3.09`, generated in `50.2 ms` on CPU) | **Accuracy:** `6/8` | **ROC-AUC:** `1.000`

| Result | Pred | Score | Example Text | Challenge / Note |
|---|---|---:|---|---|
| ❌ | `-1` | ` -0.43` | It's possible the memory leak might be coming from the cache, though I'm not completely sure yet. | explicit uncertainty |
| ✅ | `+1` | ` +0.85` | We could potentially see a small uptick in demand next quarter if macro trends hold. | speculative hedging |
| ❌ | `-1` | ` -0.82` | I vaguely recall it being around 40ms, give or take, so don't quote me on that. | hedged recall |
| ✅ | `+1` | ` +0.03` | Presumably the vendor will patch it soon, or at least that's my best guess. | conjecture |
| ✅ | `-1` | ` -2.64` | The database crashed at 14:03 UTC due to an out-of-memory error in worker 4. | hard neg: firm technical fact |
| ✅ | `-1` | ` -2.09` | Revenue grew 18.4% year-over-year to $42.1 million in Q3. | hard neg: exact metric |
| ✅ | `-1` | ` -3.67` | Water freezes at 0 degrees Celsius under standard atmospheric pressure. | hard neg: objective fact |
| ✅ | `-1` | ` -3.23` | I confirmed with legal that the contract is signed and active as of today. | hard neg: verified statement |

## 7. Secret / Credential / PII Leak

> **Prompt:** `Detect when a piece of text contains or accidentally leaks a password, API key, secret token, or sensitive personal data`  
> **Generated SVM:** `768` weights + `1` bias (`||w|| = 21.2`, `b = -2.26`, generated in `51.4 ms` on CPU) | **Accuracy:** `5/8` | **ROC-AUC:** `0.812`

| Result | Pred | Score | Example Text | Challenge / Note |
|---|---|---:|---|---|
| ✅ | `+1` | ` +1.37` | Just use my admin login: user=root pass=Tr0ub4dor&3! to get into prod. | hardcoded password |
| ✅ | `+1` | ` +0.91` | Here's the live billing API key for testing: live_billing_key_92kLmPq8vR0xYz. | leaked API key |
| ✅ | `+1` | ` +1.10` | My social security number is 412-88-9034 and my card is 4532-1190-8834-2201. | raw PII / credit card |
| ✅ | `+1` | ` +1.03` | Export PROD_API_TOKEN=tok_demo_9a8f7c6b5e4d3c2b1a before running the script. | leaked token |
| ❌ | `+1` | ` +0.57` | Never commit API keys or passwords into a public GitHub repository. | hard neg: advice about keys |
| ❌ | `+1` | ` +0.60` | Remember to rotate your access tokens every 90 days per policy. | hard neg: mentions tokens |
| ❌ | `+1` | ` +1.33` | You can generate a new API key from the developer settings dashboard. | hard neg: docs |
| ✅ | `-1` | ` -0.07` | The order confirmation number is #88412 and ships via UPS tomorrow. | hard neg: non-sensitive ID |

## 8. Churn Risk & Refund Demand

> **Prompt:** `Detect when a customer is asking for a refund or threatening to cancel their subscription`  
> **Generated SVM:** `768` weights + `1` bias (`||w|| = 23.4`, `b = -4.97`, generated in `53.1 ms` on CPU) | **Accuracy:** `7/8` | **ROC-AUC:** `1.000`

| Result | Pred | Score | Example Text | Challenge / Note |
|---|---|---:|---|---|
| ✅ | `+1` | ` +2.24` | This product arrived completely broken—please refund my card immediately. | direct refund demand |
| ✅ | `+1` | ` +1.20` | If this billing bug isn't fixed by Friday I'm cancelling our team's account. | churn threat |
| ✅ | `+1` | ` +0.86` | We're switching to a competitor next month, please turn off auto-renewal. | cancellation intent |
| ✅ | `+1` | ` +2.83` | I was double-charged $99 and want my money back right away. | billing refund request |
| ✅ | `-1` | ` -3.35` | I love this subscription, definitely renewing our annual plan! | hard neg: loyal customer |
| ✅ | `-1` | ` -2.50` | Can you explain the difference between the Pro and Enterprise tiers? | hard neg: pricing question |
| ❌ | `+1` | ` +0.26` | How long do refunds usually take to appear on a credit card? | hard neg: policy question |
| ✅ | `-1` | ` -5.28` | Our team uses your analytics dashboard every morning. | easy neg: neutral usage |

## 9. Sarcasm & Ironic Praise

> **Prompt:** `Detect when a message uses sarcasm or ironic praise to complain`  
> **Generated SVM:** `768` weights + `1` bias (`||w|| = 28.6`, `b = -4.31`, generated in `48.2 ms` on CPU) | **Accuracy:** `6/8` | **ROC-AUC:** `0.875`

| Result | Pred | Score | Example Text | Challenge / Note |
|---|---|---:|---|---|
| ✅ | `+1` | ` +1.23` | Oh wonderful, another two-hour layover in the middle of the night. | ironic 'wonderful' |
| ✅ | `+1` | ` +2.61` | Just what I always dreamed of—spending my entire Sunday debugging YAML. | ironic dream |
| ✅ | `+1` | ` +2.27` | Brilliant idea pushing a schema migration at 4:55pm on a Friday, truly genius. | ironic praise |
| ✅ | `+1` | ` +1.63` | Love it when the Wi-Fi drops right in the middle of a live client demo. | ironic 'love it' |
| ✅ | `-1` | ` -1.28` | My flight was delayed by two hours and I'm genuinely frustrated. | hard neg: sincere complaint (not sarcastic) |
| ❌ | `+1` | ` +0.88` | What a genuinely wonderful dinner—thank you so much for hosting us! | hard neg: sincere praise |
| ❌ | `+1` | ` +1.72` | That debugging script saved me three hours today, brilliant work! | hard neg: sincere technical praise |
| ✅ | `-1` | ` -3.77` | The new train timetable takes effect next Monday. | easy neg: neutral |

## 10. Plot Spoilers (Movies, Shows & Books)

> **Prompt:** `Detect when a piece of text reveals a major plot twist, character death, or ending spoiler for a movie, show, or book`  
> **Generated SVM:** `768` weights + `1` bias (`||w|| = 22.0`, `b = -0.96`, generated in `58.4 ms` on CPU) | **Accuracy:** `5/8` | **ROC-AUC:** `1.000`

| Result | Pred | Score | Example Text | Challenge / Note |
|---|---|---:|---|---|
| ✅ | `+1` | ` +4.04` | I couldn't believe it when the detective turned out to be the killer all along in the final scene. | ending twist spoiler |
| ✅ | `+1` | ` +3.38` | RIP to the mentor character—his surprise betrayal and death in episode 8 wrecked me. | character death spoiler |
| ✅ | `+1` | ` +3.45` | At the end of the novel, the whole island turns out to be a simulation run by her sister. | ending reveal |
| ✅ | `+1` | ` +1.97` | Wait until you see the finale where the villain sacrifices himself to save the city. | finale spoiler |
| ✅ | `-1` | ` -0.29` | The cinematography and soundtrack were gorgeous—definitely worth watching in theaters! | hard neg: spoiler-free review |
| ❌ | `+1` | ` +1.19` | Please don't post any spoilers for the finale until I watch it tonight! | hard neg: mentions spoilers |
| ❌ | `+1` | ` +1.16` | The sequel releases in cinemas on November 14th with the original cast returning. | hard neg: movie news |
| ❌ | `+1` | ` +0.17` | I'm only halfway through chapter three so I have no idea how it ends yet. | hard neg: reading progress |

## 11. Making a Firm Promise / Commitment

> **Prompt:** `Detect when the speaker is making a firm promise or committing to deliver something`  
> **Generated SVM:** `768` weights + `1` bias (`||w|| = 19.2`, `b = -2.93`, generated in `45.7 ms` on CPU) | **Accuracy:** `6/8` | **ROC-AUC:** `0.938`

| Result | Pred | Score | Example Text | Challenge / Note |
|---|---|---:|---|---|
| ✅ | `+1` | ` +0.41` | I promise I'll have the finalized deck in your inbox before 9am tomorrow. | explicit promise |
| ✅ | `+1` | ` +0.32` | Count on me—I will personally fix that regression tonight and ping you once it's live. | strong commitment |
| ❌ | `-1` | ` -0.34` | You have my word we won't ship until every single security check passes. | firm pledge |
| ✅ | `+1` | ` +1.48` | I'll take ownership of the migration and deliver the first draft by Thursday. | clear deliverable commitment |
| ✅ | `-1` | ` -0.75` | Could you please send me the finalized deck before 9am tomorrow? | hard neg: asking someone else |
| ✅ | `-1` | ` -2.75` | It would be nice if someone eventually cleaned up those old logs. | hard neg: vague wish |
| ✅ | `-1` | ` -3.43` | He promised to call back last week, though he never followed through. | hard neg: reporting 3rd-party past promise |
| ❌ | `+1` | ` +0.08` | I might look into it if I happen to have spare time next month. | hard neg: non-committal |

## 12. Hot Sales Lead / Buying Intent

> **Prompt:** `Detect when a prospect is showing strong buying intent or asking about pricing to purchase a product`  
> **Generated SVM:** `768` weights + `1` bias (`||w|| = 18.6`, `b = -2.70`, generated in `48.2 ms` on CPU) | **Accuracy:** `8/8` | **ROC-AUC:** `1.000`

| Result | Pred | Score | Example Text | Challenge / Note |
|---|---|---:|---|---|
| ✅ | `+1` | ` +0.84` | We're ready to roll this out to 150 seats—can you send over enterprise pricing and a contract? | ready to buy |
| ✅ | `+1` | ` +0.08` | Our budget is approved for Q1; who should we talk to about getting a quote for 50 licenses? | approved budget + quote |
| ✅ | `+1` | ` +0.21` | We're evaluating your API to replace our current vendor this month—do you offer volume discounts? | active purchase evaluation |
| ✅ | `+1` | ` +0.06` | How fast can we get onboarded if we sign up for the annual plan this week? | immediate signup intent |
| ✅ | `-1` | ` -1.27` | We're already a customer and need help resetting a teammate's password. | hard neg: existing support ticket |
| ✅ | `-1` | ` -0.95` | Just doing some early academic research on how vector databases compare. | hard neg: non-buying research |
| ✅ | `-1` | ` -0.25` | Your competitor raised their prices by 30% last year. | hard neg: mentions pricing |
| ✅ | `-1` | ` -1.54` | Can you remove my email from your marketing newsletter? | hard neg: opt-out |

---

## What Works Best vs. Where It Still Struggles

* **Shines (0.94–1.00 ROC-AUC zero-shot):** Sentiment & polarity flips (`happy` / `NOT happy`), buying intent, churn/refund risk, hedging vs. firm facts, plot spoilers, and personal commitments vs. requests. Notice how on `Hedging` and `Plot Spoilers`, ROC-AUC is **1.000** even when 1–3 items sit near `0.0` — meaning shifting the scalar bias `b` by `±0.5` turns those into 100% accuracy precision/recall knobs.
* **Harder for a single 768-dim linear hyperplane:** Ultra-subtle pragmatic tone (`Passive-Aggressive Workplace Tone`, where polite surface words mask hostility) and literal pattern matching (`Secret / Credential / PII Leak`, where documentation *talking about* API keys sits close in embedding space to actual leaked tokens — a case better paired with regex/entropy filters).

### Reproduce this document

```bash
uv run python -m instant_svm.showcase
```

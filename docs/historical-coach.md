# Design: an AI public speaking coach that speaks like history

Working draft. Companion to `design.md`: where the rehearsal partner co-writes
with you, this concept coaches you to *deliver* like a particular historical
figure.

**MVP status:** implemented as `src/speechart/coach.py` + `app/coach_app.py`
(Churchill / King / Lincoln; tests in `tests/test_coach.py`). Sections 1-3 and
6-8 below are scored; sections 4-5 are tracked via the attempt log
(`sessions/coach/`) but not yet surfaced as full product analytics. Success is measured across five dimensions — general speaking skill,
historical authenticity, communication effectiveness, learning over time, and
the experience itself.

The key distinction: the coach should not simply measure whether someone
*sounds* like Winston Churchill, Martin Luther King Jr., or Abraham Lincoln.
It should also measure whether they reproduce the figure's rhetorical
techniques, persuasive power, delivery, and communication style.

## 1. Speaking performance metrics

General public speaking ability, regardless of which figure is being emulated.

| Metric | What to measure | Example |
| --- | --- | --- |
| Speaking pace | Words per minute | 130–160 WPM |
| Vocal variety | Changes in pitch, tone and volume | Avoiding a monotonous voice |
| Articulation | Clarity of pronunciation | How clearly words are spoken |
| Fluency | Filler words, pauses, repetitions | Number of "um", "uh", "like" |
| Pausing | Strategic use of silence | Pauses before important statements |
| Confidence | Vocal stability and delivery | Hesitation and vocal uncertainty |
| Intonation | Variation in pitch and emphasis | Emphasising important words |
| Energy | Vocal expressiveness and engagement | Dynamic versus flat delivery |

Potential KPIs: filler words per minute; speaking pace deviation from target;
percentage of clearly articulated words; vocal variety score (0–100);
strategic pause frequency; speech fluency score (0–100).

## 2. Historical authenticity metrics

The core differentiator. How closely the user replicates the speaking
characteristics of the chosen figure.

What distinguishes the figures:

- **Winston Churchill** — forceful and authoritative delivery; dramatic pauses;
  memorable rhetorical contrasts; strong, deliberate phrasing.
- **Martin Luther King Jr.** — rhythmic and expressive delivery; repetition and
  anaphora; emotional crescendos; metaphors and vivid imagery.
- **Abraham Lincoln** — concise and thoughtful language; logical argumentation;
  moral framing; memorable contrasts and parallelism.

| Metric | What it evaluates |
| --- | --- |
| Vocabulary similarity | Use of characteristic vocabulary |
| Sentence structure | Similarity in sentence length and construction |
| Rhetorical devices | Use of repetition, metaphors, contrasts and analogies |
| Speech rhythm | Similarity in cadence and pacing |
| Vocal characteristics | Pitch, tone, intensity and expressiveness |
| Emotional delivery | Ability to convey the figure's characteristic emotional style |
| Persuasive techniques | Rhetorical strategies associated with the figure |
| Historical language | Appropriate use of the figure's historical linguistic register |

Potential KPIs: rhetorical style similarity (0–100); vocabulary and linguistic
similarity (0–100); vocal delivery similarity (0–100); rhetorical device usage
rate; historical authenticity score (0–100).

Important: distinguish *historical authenticity* from *voice similarity*.
Someone can use Churchill's rhetorical techniques without sounding exactly
like Churchill.

## 3. Communication effectiveness metrics

Speaking like a historical figure is one thing; being a compelling speaker is
another.

| Metric | What it evaluates |
| --- | --- |
| Message clarity | Is the main message understandable? |
| Persuasiveness | Does the argument convince the audience? |
| Storytelling | Does the speaker create a compelling narrative? |
| Emotional impact | Does the speech evoke an emotional response? |
| Audience engagement | Does the speech maintain attention? |
| Logical coherence | Are arguments structured logically? |
| Memorability | Are key messages memorable? |
| Call-to-action effectiveness | Does the speech inspire action? |

Potential KPIs: clarity, argument structure, persuasiveness, storytelling, and
audience engagement scores (each 0–100). Evaluated through AI analysis, human
evaluation, and audience feedback.

## 4. Learning and improvement metrics

The coach should demonstrate that users are getting better — this drives
repeated use.

| Metric | What it measures |
| --- | --- |
| Score improvement | Improvement between first and latest attempts |
| Skill development | Progress in individual speaking competencies |
| Feedback implementation | Whether users apply AI recommendations |
| Practice frequency | Number of speaking sessions |
| Time to competency | Time required to reach a target skill level |
| Retention | Whether improvements persist over time |
| Adaptability | Ability to apply techniques to different speeches |

Potential KPIs: average improvement per user; percentage of AI recommendations
implemented; practice sessions per week; improvement after 5, 10 and 20
sessions; percentage of users reaching their target proficiency.

## 5. User experience and engagement metrics

Whether people actually want to use the product.

| Metric | What it measures |
| --- | --- |
| Session completion | Percentage of started sessions completed |
| Session frequency | How often users practise |
| Retention | Users returning after 7, 30 and 90 days |
| Practice duration | Average minutes spent practising |
| Feedback satisfaction | Satisfaction with AI feedback |
| Perceived improvement | Whether users feel more confident |
| Historical figure selection | Which historical figures attract users |

## 6. Recommended scoring framework

Combine the metrics into one overall score while keeping the individual
dimensions visible.

### Example dashboard: Historical Speaking Performance

**OVERALL PERFORMANCE: 82/100** — Good performance

| Dimension | Score |
| --- | --- |
| Speaking delivery | 85/100 |
| Historical authenticity | 78/100 |
| Rhetorical techniques | 92/100 |
| Communication effectiveness | 80/100 |
| Emotional expression | 75/100 |

**What went well:** strong use of rhetorical repetition and persuasive
language.

**What to improve:** introduce more deliberate pauses and greater vocal
variation to strengthen emotional impact.

**Next practice objective:** deliver the next speech using three deliberate
rhetorical pauses and a stronger emotional crescendo.

(Illustrative scores, not actual speech analysis.)

### Suggested initial weighting

| Dimension | Weight |
| --- | --- |
| Speaking performance | 25% |
| Historical authenticity | 30% |
| Communication effectiveness | 25% |
| Learning and improvement | 15% |
| User experience | 5% |
| **Total** | **100%** |

User experience should be tracked separately in product analytics rather than
feeding into the user's speech performance score.

## 7. How to measure these technically

| Technology | Purpose |
| --- | --- |
| Speech-to-text (ASR) | Transcribe speech and analyse vocabulary |
| NLP / LLM | Analyse sentence structure, rhetoric and argumentation |
| Audio analysis | Analyse pitch, pace, pauses, volume and vocal variation |
| Prosody analysis | Evaluate rhythm, intonation and emphasis |
| Reference speech database | Compare users against historical speeches |
| AI evaluation model | Generate structured scores and feedback |
| User analytics | Track progress over time |

Key design decision: build a **reference profile for every historical figure**
from verified speeches, recordings where available, and historical
scholarship. Compare the user against that profile rather than relying on an
LLM's general impression of what the figure sounded like.

Some figures have no surviving recordings; there, vocal similarity cannot be
reliably measured, but rhetorical and linguistic authenticity still can. This
maps onto signals the pipeline already extracts (`delivery.py`, `transcribe.py`,
`tagging.py`): pace, pitch, pauses, fillers and devices are all measurable
today.

## 8. The 10 metrics to prioritise for an MVP

| Priority | Metric | Measurement |
| --- | --- | --- |
| 1 | Speaking pace | Words per minute |
| 2 | Vocal variety | Pitch and intensity variation |
| 3 | Fluency | Filler words and repetitions |
| 4 | Articulation | Pronunciation clarity |
| 5 | Rhetorical device usage | Frequency and quality |
| 6 | Vocabulary similarity | Linguistic comparison |
| 7 | Sentence structure similarity | Linguistic comparison |
| 8 | Emotional expression | Audio and contextual analysis |
| 9 | Persuasiveness | AI and human evaluation |
| 10 | Historical style similarity | Combined reference-based score |

Biggest recommendation: build the product around three separate scores —

- **Sound like them:** vocal delivery, rhythm, pace, intonation.
- **Speak like them:** vocabulary, sentence structure, rhetorical techniques.
- **Move people like them:** persuasiveness, emotional impact, storytelling.

This is a more compelling proposition than a conventional AI speech coach, and
it gives users a clear learning journey: they are not just imitating a
historical figure, they are becoming a more effective speaker by studying
history's greatest orators.

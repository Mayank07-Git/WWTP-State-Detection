# The AI part: complete document

State: 25 December 2026. Code: this folder. The code and this text were written with the AI assistant Claude.

## 1. Summary

We built four AI parts and tested them on the professor's data. Each one is compared with the SOM, the method
from his PhD, or with a simple method.

| Part | Question | Our result | Compared with |
|---|---|---|---|
| 1. Early warning | Is an ammonium peak coming? | **66 %** of 44 peaks caught 30 min or more before | SOM 30 % |
| 2. Autoencoder | Is something wrong? | **91 %** of 888 faulty cycles found | SOM 84 % |
| 3. Plant model | What if we aerate differently? | NH4 error over a day **0.20 mg/L** | "like yesterday" 0.36 mg/L |
| 4. Plant states | Which state is the plant in? | repeatable **0.69** (1 = perfect) | SOM 0.33 |

**Still missing:** the controller, which means one aeration rule for each state (see section 10).

```mermaid
flowchart LR
  A[43 raw files] --> B[combine_data]
  B --> C[clean_data]
  C --> D[cycle_table]
  C --> E[1 Early warning]
  C --> G[3 Plant model]
  D --> F[2 Autoencoder]
  D --> H[4 Plant states]
  E --> I[Controller: not built yet]
  G --> I
  H --> I
```

## 2. What the case study asks for, and where we are

| The case study asks for | Status | Where |
|---|---|---|
| Clean real plant data and make features from it | done | `clean_data.py`, `cycle_table.py` |
| Learn the normal process of this plant, without labels | done | `ai_autoencoder.py` |
| Find the operating states with K-Means and DBSCAN | done | `ai_states.py` |
| Autoencoder with PyTorch | half: it works, but with scikit-learn | `ai_autoencoder.py` |
| Control strategies that adapt to the state | **missing** | next step |
| A Python pipeline with tests | done, 17 tests | `ai/tests/` |

## 3. What does the professor mean by "AI"?

A SOM is already a simple neural network. It answers one question: **which state is the plant in now?**
So "use AI" must mean more than one more map of states. His own material points to four things:

| Where we see it | What it asks for |
|---|---|
| His whiteboard: Zulauf(t), Zulauf(t-1) ... Zulauf(t-10), dZulauf/dt, "High Load State" | **Look ahead** |
| Case study text: "autoencoders", learn the normal process | **Learn what is normal**, notice when it is not |
| Case study text: detect and cluster the operating states | **Find the states** |
| Title: "Automated Synthesis of State-Based Controllers" (his thesis needed a hand-built simulation) | **Ask "what if?"** |

In one sentence: **SOM says where we are now. AI also says what comes next, what is wrong, and what we could do differently.**

This is our reading. He has not confirmed it yet (questions in section 11).

## 4. Words you need

| Word | Simple meaning |
|---|---|
| Cycle | One time air on plus one time air off. It is one row in our table. |
| Peak | Tank NH4 goes above 2 mg/L. This is our own limit, not the legal one. |
| SOM | A map of 81 small groups (neurons). Similar cycles land close together. |
| Ward | A method that joins the 81 neurons into a few states. |
| PCA | Mixes many similar numbers into a few new ones, the **PCA scores**. |
| K-means | Puts each cycle into the group with the nearest centre, and moves the centres until nothing changes. |
| DBSCAN | Looks for dense islands of dots. It decides the number of groups by itself. |
| Neural network | Many small calculations in layers. It learns from examples. |
| Autoencoder | A neural network that must copy its input through a very narrow middle. |
| False alarm | A warning, but no peak follows. |
| Lane-day | One day in one of the two tanks. |

## 5. The data

* One value per minute, 14 months (August 2025 to September 2026), two aeration lanes.
* 10,003 cycles, of which 9,001 are good.
* The inflow is only known until March 2026. So parts 1 and 3 use August to March. Parts 2 and 4 use all 14 months.
* **Fair test:** a model is always judged on data it has never seen.

## 6. The four parts

### Part 1: Early warning (`ai_early_warning.py`)

**How it works:** every 10 minutes a neural network looks at the last 2 hours of inflow, air, O2, NH4 and NO3.
It answers: "Will tank NH4 go above 2 mg/L in the next 2 hours?"

**Test:** November to March. For each month it learned only from the months before. There were 44 real peaks.
Every method was allowed at most 2 false alarms per week.

| Method | Peaks caught 30 min or more before | Typical warning time | Score (AP, 1 = perfect) |
|---|---|---|---|
| Alarm on tank NH4 | 7 % | 30 min | 0.21 |
| SOM | 30 % | 80 min | 0.22 |
| SOM on PCA scores | 30 % | 80 min | 0.22 |
| Simple linear model | 66 % | 70 min | 0.39 |
| **Neural network** | **66 %** | **90 min** | **0.43** |

**Good to know:** it does not need the expensive NH4 probe in the inflow. With the probe it was not better (55 %).

**Limits**
* The simple linear model catches as many peaks. The big step is *looking ahead*, not the network itself.
* 44 peaks is not many. The alarm level was chosen on the test months, in the same way for all methods.

### Part 2: Autoencoder (`ai_autoencoder.py`)

**How it works:** the network copies an aeration cycle through a middle of only 4 numbers. It learned from 4,778
normal cycles. A normal cycle is copied well. A strange cycle is copied badly, and that is the alarm.
Nobody told it what a fault is.

**Test:** in summer 2026 the phase signal was swapped (it said "on" when the air was off) in 888 cycles.
Every method may give a false alarm on 2 % of the normal cycles.

| Fault | Autoencoder | PCA | SOM | SOM on PCA scores |
|---|---|---|---|---|
| Swapped phase signal (888 cycles) | **91 %** | 91 % | 84 % | 84 % |
| Impossible values (80 cycles) | 12 % | 20 % | 11 % | 12 % |

**Limits**
* PCA is as good here, and the autoencoder is weak on small faults. For those, our cleaning rules are better.
* False alarms rise to 8 % in August and 11 % in September 2026. The plant changes slowly, so the model must learn again.

### Part 3: Learned plant model (`ai_plant_model.py`)

**How it works:** the network learned from August to January how NH4, NO3 and the air flow react when the air is on or
off for 30 minutes. It feeds its own answer back in 48 times, and that makes one simulated day.

**Test:** whole days in February and March. It got the inflow with its NH4 load, the temperature and the on/off times, but NH4 and
NO3 only for the start of the day.

| Average error over a day | Plant model | "Like yesterday" |
|---|---|---|
| NH4 | **0.20 mg/L** | 0.36 mg/L |
| NO3 | **0.69 mg/L** | 1.35 mg/L |

**What if?** On 28 lane-days the air ran nonstop. What if it had run in cycles? All three rows are simulated.

| Schedule | Air per day | Saved | NH4 | Total N (NH4 + NO3) |
|---|---|---|---|---|
| Nonstop, as it ran | 41,065 m3 | | 0.2 | 5.5 |
| 90 min on, 60 min off | 34,871 m3 | **15 %** | 0.8 | 5.3 |
| 60 min on, 60 min off | 28,885 m3 | **30 %** | 0.9 | 4.7 |

NH4 goes up, but only to the level of the plant's own normal days (0.9). Total nitrogen even goes down.

**Limits**
* This is a simulation, not a measurement. The saving is air, not kWh.
* The model makes high NH4 values too small (1.6 instead of 1.9 mg/L on normal days).
* Between about 33 % and 75 % air-on time it cannot yet say reliably how NH4 changes. It is **not ready to control a plant**.

### Part 4: Plant states (`ai_states.py`)

**How it works:** every cycle is described by 12 numbers. Many say nearly the same (a longer cycle also has more air).
PCA mixes them into scores. The first two scores keep 59 % of the information:

* **Score 1** is high with much air, much NH4 and much NO3: *how much work there is*.
* **Score 2** is high when NH4 is high although the cycle is short: *the load is winning against the air*.

**Test:** we look for 4 states in five ways, 40 times with random halves of the weeks.
**Repeatable:** do both halves find the same states? **Useful:** does the state tell how high NH4 will be in the next cycle?
(1 = perfect, 0 = nothing)

| Method | Repeatable | Useful |
|---|---|---|
| SOM directly (the professor's way, with Ward) | 0.33 | 0.28 |
| SOM on 2 PCA scores | 0.38 | 0.33 |
| SOM on 4 PCA scores | 0.33 | 0.29 |
| K-means directly | 0.62 | 0.34 |
| **K-means on 2 PCA scores** | **0.69** | **0.35** |

PCA helps the SOM only a little, and only with 2 scores. The big step is K-means instead of SOM with Ward.

**The four states of the best method**

| State | Share | What we see | Next cycle above 2 mg/L NH4 |
|---|---|---|---|
| 1 Calm | 38 % | short cycles, little air, NH4 up to 0.9 | 2 % |
| 2 Normal | 33 % | longer cycles, NH4 up to 1.2 | 6 % |
| 3 Very long cycles | 3 % | more than 3 hours, mostly January to April, cold water | 27 % |
| 4 **High load** | 26 % | NH4 up to 2.2 although the air is on | **40 %** |

**Limits**
* With most settings DBSCAN finds one big cloud (94 %) and the very long cycles (2 %). So the states have no sharp borders.
* The states also show the *settings* of the controller. From May 2026 the plant runs longer cycles, and state 1 nearly disappears.
* In a separate check (not in the script) K-means got the 4 numbers of the autoencoder. That was worse than PCA (0.56 repeatable, 0.21 useful).

## 7. Did AI beat the SOM?

| Task | Winner | Honest comment |
|---|---|---|
| Early warning | AI, clearly | a simple linear model is as good as the network |
| Finding faults | AI, a little | PCA is as good as the autoencoder |
| "What if?" | AI | a SOM alone cannot answer this question |
| Finding states | K-means on PCA scores, clearly | this is classic machine learning, not deep learning |

## 8. Problems we had, and how we solved them

| Problem | Reason | Solution |
|---|---|---|
| The plant model said "more air = more NH4" | The blower runs at full power *because* NH4 is high. Cause and effect were swapped. | Give it the on/off switch, let it predict the air |
| Simulated days drifted away from reality | It had learned only single steps | Let it run freely and learn from its own mistakes |
| The first fault table looked too good | The autoencoder also gave more false alarms | The same false-alarm rate for all methods |
| "SOM on PCA scores is clearly better" was not true | It depended on the random start | 40 repeats with new random starts |

## 9. Run it and compare

All scripts ran on the full data in Claude's workspace. They have **not run on another computer yet**. This is the check.

The data steps must have run once (`combine_data.py`, `clean_data.py`, `cycle_table.py`). Then, one line at a time:

```
python -m pip install --user -r requirements.txt -r ai/requirements.txt
python ai/ai_early_warning.py
python ai/ai_autoencoder.py
python ai/ai_plant_model.py
python ai/ai_states.py
python -m pytest ai
```

Each script opens a picture. Close it to continue. Small differences are normal, because the computers calculate a little differently.
"Fine if" is our own estimate from runs with other random starts.

| Script | Number to look at | Claude's run | Fine if | Your run |
|---|---|---|---|---|
| early warning | peaks caught, neural network | 66 % | 60 to 72 % | |
| early warning | peaks caught, SOM | 30 % | 22 to 37 % | |
| autoencoder | swapped phase, autoencoder | 91 % | 87 to 95 % | |
| autoencoder | swapped phase, SOM | 84 % | 82 to 86 % | |
| plant model | NH4 error of the plant model | 0.20 | 0.17 to 0.23 | |
| plant model | saved with 90 on / 60 off | 15 % | 13 to 19 % | |
| plant model | saved with 60 on / 60 off | 30 % | 28 to 33 % | |
| states | repeatable, K-means on 2 PCA scores | 0.69 | 0.64 to 0.74 | |
| states | repeatable, SOM directly | 0.33 | 0.28 to 0.38 | |
| states | next peak after state 4 | 40 % | 38 to 42 % | |
| pytest | tests passed | 17 | 17 | |

Pictures go to `data/figures`, tables to `data/processed`. Nothing from `data/` goes to GitHub.

## 10. The next move

| Option | Why | Problem | Order |
|---|---|---|---|
| **A. Controller:** one aeration rule per state, tested with the plant model | It is the title of the case study, and it is missing | The plant model is only reliable for schedules the plant has really run | **1st** |
| B. AI page in the GUI: state now, warning, "what if" | Easy to show in the final demo | Needs A to be complete | 2nd |
| C. Autoencoder in PyTorch | The case study names it | Probably the same result, only another tool | 3rd, or 1st if the professor insists |
| D. Report and presentation | Needed for the final demo, about 12 February 2027 | Best when A to C are fixed | last |

A first idea for the rules (**not tested yet**):

| State | Idea |
|---|---|
| 1 Calm | shorter air-on time, save air |
| 2 Normal | keep the normal cycle |
| 3 Very long cycles | try normal cycles instead |
| 4 High load | start the air earlier, use the early warning |

## 11. Questions for the professor

1. By "AI", do you mean a forecast, a learned plant model, or a controller that decides by itself?
2. Must it be PyTorch, or is scikit-learn fine?
3. Can the plant run short tests with other on/off times? The plant model needs them to learn cause and effect.
4. Why did the plant aerate nonstop on some days in winter?

# Foundation Models for Weather and Climate

In 2022 a neural network trained on forty years of past weather matched the best physics-based
forecast model on standard scores for the first time. By 2025 the European Centre for
Medium-Range Weather Forecasts (ECMWF) and the US National Oceanic and Atmospheric Administration
(NOAA) were running such models operationally, and in 2026 the same models were adapted to
atmospheric chemistry. A 10-day global forecast that takes a physics model about an hour on a
supercomputer takes these networks about a minute on one graphics processing unit (GPU).

This unit covers how the models work, how they are scored, and where they fail. It uses most
of the course: loss functions (Week 4), validation (Week 6), convolutional networks (Week 11)
and the autoregressive rollout (Week 12). In the
[tutorial](../../tutorials/week14-foundation-models-tutorial.ipynb) you run one of the models,
Pangu-Weather, yourself. The score and heat wave figures on this page are our own calculations
from the public [WeatherBench 2](https://sites.research.google/weatherbench/) archive
(Rasp et al. 2024), and the tutorial repeats some of them.

![ML weather models, 2022 to 2026](images/timeline.png)
*Research models at the date of their first preprint (circles) and forecasts run by weather centers (squares).*

## How a weather forecast is made

An operational forecast has two halves.

1. **Analysis.** Data assimilation combines tens of millions of observations (satellites, weather
   balloons, aircraft, surface stations) with a short forecast from the previous cycle. The result
   is a complete gridded estimate of the atmosphere now, called the analysis.
2. **Forecast.** A physics model steps the analysis forward by solving the equations of motion
   on a grid, with approximate formulas (parameterizations) for clouds, rain and turbulence.
   ECMWF's model, the Integrated Forecasting System (IFS), has a grid spacing of about 9 km.

![Where the learned model sits in the forecast chain](images/pipeline.png)

The machine learning (ML) models replace only the forecast step. They still start from an
analysis that a physics model and its data assimilation produced.

## Deterministic forecasts and their two-week limit

The forecast just described is **deterministic**: one analysis in, one forecast out. The model
divides the atmosphere into grid boxes (about 9 km wide in 137 layers at ECMWF) and steps the
equations of motion, heat and moisture forward a few minutes at a time.

Such a forecast cannot be extended indefinitely. The atmosphere is **chaotic**: two starting
states that differ by a small amount drift apart until they have nothing in common. Lorenz (1963)
showed this with a model of three variables.

![Error growth in the Lorenz model and in ECMWF's forecast](images/chaos.png)
*Left: two runs of the Lorenz (1963) model started 0.001 apart. Center: the distance between
pairs of runs for three starting errors, averaged over 500 pairs. Right: the RMSE of ECMWF's
500 hPa height forecast in 2022, our calculation from WeatherBench 2.*

Three points follow from the figure.

- **Errors grow exponentially, then saturate.** In the Lorenz model the error doubles every
  0.75 time units until it is as large as the difference between two
  random states. In ECMWF's forecasts for 2022 the error in 500 hPa height was
  4 m at one day, 8 m at two,
  14 m at three and 31 m at five, and it reached
  the error of climatology at day 10.
- **A better start buys a fixed gain.** Making the starting error 100 times smaller does not make
  the forecast 100 times longer. It adds about 5 time units, each time.
- **The small scales cannot be fixed.** The atmosphere has motions at every scale, and errors grow
  faster at smaller scales. Individual clouds cannot all be observed, so the small scales go wrong
  within hours and their error spreads to the weather systems. Lorenz (1969) estimated that this
  limits forecasts of day-to-day weather to about two weeks, whatever the quality of the
  observations. Zhang et al. (2019) reached the same figure with ECMWF's model: forecasts are
  useful to about 10 days today, and an analysis ten times more accurate would add up to 5 days.

The neural networks below are deterministic forecasts too, and they start from the same imperfect
analysis, so the limit applies to them. It is the reason single forecasts become smooth at long
lead times and the reason for ensembles, both discussed below. The limit is for the weather on a
given day. Slow averages controlled by the ocean, such as El Niño, can be forecast months ahead.
Whether better starting states found with a neural network can push the limit further is an
open question (Vonich and Hakim 2025).

## The training data: ERA5

All of the models below were trained on ERA5 (Hersbach et al. 2020), ECMWF's reanalysis.

A **reanalysis** is a best estimate of the whole atmosphere at every hour of the past. Nobody
measured that. Observations are scattered in space and time, and most of the atmosphere at any
moment is not observed. A reanalysis fills the gaps by fitting a weather model to the
observations of each date, with the same data assimilation that produces the daily analysis.
ERA5 uses a method called 4D-Var, in 12-hour windows.

![One variable at one place through three assimilation windows](images/assim.png)
*A sketch of the assimilation cycle, with made-up numbers.*

In each window:

1. Start from a short forecast carried over from the previous window (dashed line). This is the
   best guess before the new data are used.
2. Compare it with every observation that falls in the window (dots), each with its error.
3. Adjust the state at the start of the window (arrow) until the model's path fits both the
   observations and the short forecast, each weighted by its expected error. This is a
   minimization of a loss function, solved with its gradient, much like training a network. What
   is adjusted is the starting state of the atmosphere and not the weights.
4. The adjusted path is the analysis (solid line). Its end starts the forecast for the next
   window.

Because the model's equations link the variables, one observation corrects more than itself: a
wind measurement changes the temperature and pressure around it. The model also carries
information forward in time, from places observed yesterday to places not observed today.

Why redo the past, when an analysis was made every day at the time? The operational system is
upgraded regularly, and each upgrade puts a jump in its archive. A reanalysis runs one fixed
version of the model and the assimilation over the whole record, so the record is consistent in
time. ERA5 uses ECMWF's 2016 version. It is hourly, about 31 km, with 137 levels in the vertical,
from 1940 to the present, and a ten-member ensemble at lower resolution estimates its
uncertainty. The ML models use a reduced version: a 0.25° grid (721 × 1,440 points), 13 or 37
pressure levels, and usually the years from 1979 on.

ERA5 is model output constrained by observations. Where observations are dense it is close to
the truth. Where they are sparse (the Southern Ocean, the poles, the years before satellites)
most of what is in it comes from the model. A network trained to reproduce ERA5 can be no
closer to the real atmosphere than ERA5 is.

## Forecasting as supervised learning

The input is the state of the atmosphere at one time and the target is the state 6 hours later.
Both come from ERA5, so every pair of consecutive states is a training sample and no labeling is
needed. The years 1979 to 2017 give about 57,000 six-hourly states. Each one is large: for
Pangu-Weather, 69 maps of about a million points each.

![The autoregressive rollout](images/rollout.png)

The loss is the mean absolute error or the mean squared error (MSE) between the predicted and the
true state. No equations of motion are imposed. To forecast 10 days the network is applied to its
own output 40 times, which is the **autoregressive rollout** from the
[RNN notes](../DeepLearning/rnn.ipynb). As always with time series, the split is by time: the
models train through 2017 and are tested on later years.

## What a transformer is

Three of the four models below are transformers (Vaswani et al. 2017), the architecture that is
also behind large language models. It has three parts.

![Tokens, attention and the transformer block](images/tokens.png)
*Our drawing. The attention weights shown are an illustration.*

- **Tokens.** A transformer works on a list of vectors, and each vector is called a token. A
  language model splits a sentence into pieces of words and looks up a vector for each piece. A
  weather model cuts the map into small patches (for example 4 × 4 grid points), flattens every
  variable in the patch into one list, and passes it through a dense layer. The result is one
  token per patch.
- **Attention.** Each token is compared with every other token, which gives a score for each
  pair. A softmax turns the scores into weights that sum to one, and the token is updated with
  the weighted average of the other tokens. The weights are computed from the tokens themselves,
  so they change with the input. A convolution uses the same fixed weights everywhere and sees
  only its neighbors.
- **Blocks.** A transformer block is attention followed by a small dense network applied to each
  token, both with skip connections. The same number of tokens comes out as went in, so blocks
  can be stacked (Pangu-Weather has 16). After the last block a dense layer turns each token back
  into a patch of the map.

Attention by itself does not know where a token is, so the network is also given each token's
position. Unlike a recurrent network, a transformer does not step through a sequence: every
token is updated at once.

On a global map the number of tokens is the difficulty. The 0.25° grid with 4 × 4 patches gives
about 65,000 tokens for one layer of the atmosphere, and Pangu-Weather has about 520,000.
Comparing every pair is too expensive, so attention is computed only inside windows, and the
windows shift from one block to the next so that information crosses their edges. This is the
Swin transformer (Liu et al. 2021).

![Patches, windows and shifted windows](images/patches.png)

## Three models

### Pangu-Weather: a 3D transformer

Pangu-Weather (Bi et al. 2023, Huawei) is a transformer of this kind.

Pangu-Weather's patches are three-dimensional (2 pressure levels × 4 × 4 grid points), so the
levels exchange information. It has 16 transformer layers and about 64 million weights, and was
trained on ERA5 from 1979 to 2017 with the mean absolute error. Four separate networks forecast
1, 3, 6 and 24 hours ahead, and a long forecast uses the longest step available, which limits how
much error builds up. On 2018 its 5-day error in 500 hPa geopotential was 296.7 m² s⁻² against
333.7 for the IFS. One 24-hour step takes 1.4 seconds on a GPU.

### GraphCast: message passing on a mesh

GraphCast (Lam et al. 2023, Google DeepMind) is a **graph neural network**. A latitude-longitude
grid crowds its points near the poles, so GraphCast computes on a mesh that covers the sphere
evenly: an icosahedron refined six times, with 40,962 nodes. An encoder passes the gridded data
to the mesh. A processor does 16 rounds of **message passing**, in which every node updates
itself from its neighbors. A decoder passes the result back to the grid. The edges of all seven
refinement levels are kept, so one round moves information both to the next node and across an
ocean.

![Icosahedral meshes at three levels of refinement](images/mesh.png)

GraphCast has 36.7 million weights, takes two input states 6 hours apart, and was trained with
the MSE on rollouts of up to 3 days. It beat the IFS high-resolution forecast (HRES) on 90% of
1,380 combinations of variable, level and lead time for 2018. NOAA's and Canada's operational ML
models are built on it.

### Aurora: a foundation model

A **foundation model** is one "trained on broad data at scale" that is "adaptable to a wide range
of downstream tasks" (Bommasani et al. 2021). It is pretrained once, at great cost, and then
**fine-tuned**: the same weights are trained further on a small data set for each new task. Large
language models are the familiar example. By this definition Pangu-Weather and GraphCast are not
foundation models. Each is trained on one data set for one task. Two models that do fit the
definition are Aurora and Prithvi WxC.

Aurora (Bodnar et al. 2025, Microsoft) was pretrained on more than a million hours of data
from ten sources: reanalyses, operational forecasts and analyses, ensembles and climate
simulations. A flexible encoder accepts any set of variables, pressure levels and grid spacing.
The processor is a 3D Swin transformer with 48 layers and 1.3 billion weights, about 20 times
Pangu-Weather.

![Aurora: pretrain once, fine-tune many times](images/aurora_arch.png)

Fine-tuning has two stages. First all the weights are trained on the new task for forecasts of
one or two steps. Then the model is trained for long rollouts with **low-rank adaptation (LoRA)**:
the pretrained weight matrix $W$ of each attention layer is frozen and a small correction $BA$ is
learned, where $B$ and $A$ are thin matrices, so only a small fraction of the weights is trained.
The authors report that the same pretrained model, fine-tuned by a small team in 4 to 8 weeks per
task, matched or beat the operational system for weather at 0.1°, ocean waves, tropical cyclone
tracks and air pollution.

### Prithvi WxC: a foundation model trained by masking

Prithvi WxC (Schmude et al. 2024, NASA and IBM) makes different choices from Aurora at almost
every step.

![Prithvi WxC: masked pretraining, then fine-tuning](images/prithvi_arch.png)

- **One data set.** It was pretrained on MERRA-2, NASA's reanalysis, from 1980 to 2019, at
  0.5° × 0.625° with 160 input fields (20 at the surface and 10 on each of 14 levels).
- **A masking task.** The network is given two states with half of the patches hidden and must
  return the complete state 0, 6, 12 or 24 hours later. With a target of 0 hours the task is to
  fill in the holes. With 24 hours it is to forecast from incomplete data. This is the masked
  training used for language and image models.
- **A larger network.** A transformer with 2.3 billion weights that alternates attention inside
  windows with attention across windows. Pretraining took 100,000 steps on 64 GPUs.
- **Fine-tuning for tasks other than forecasting.** The authors fine-tuned it to downscale 2 m
  temperature to a grid 6 or 12 times finer, and to predict the momentum fluxes of gravity waves,
  which a climate model cannot resolve and must parameterize (see also Gupta et al. 2025). A 2026
  follow-up, Prithvi-Precip (Pfreundschuh et al. 2026), builds a precipitation forecaster on it
  with satellite precipitation estimates.

As a weather forecaster it is not the leader. The authors report that it does well at 6 and
12 hours and falls behind Pangu-Weather after about 66 hours, in a comparison that is uneven
because it is scored on MERRA-2 at 0.5° and the others on ERA5 at 0.25°. For Atlantic hurricane
tracks it beat FourCastNet. The weights and code are open.

So the two foundation models make opposite bets. Aurora uses many data sets, a forecasting task,
and fine-tuning to forecast new things. Prithvi WxC uses one data set, a masking task, and
fine-tuning for problems that are not forecasts.

### The four models side by side

| | Pangu-Weather | GraphCast | Aurora | Prithvi WxC |
|---|---|---|---|---|
| Architecture | 3D Swin transformer | Graph network on a mesh | Flexible encoder and 3D Swin transformer | Transformer with attention inside and across windows |
| Weights | about 64 million | 36.7 million | 1.3 billion | 2.3 billion |
| Training data | ERA5, 1979 to 2017 | ERA5, 1979 to 2017 | Ten data sets, then fine-tuning | MERRA-2, 1980 to 2019, then fine-tuning |
| Training task | Forecast, mean absolute error | Forecast, MSE over rollouts | Forecast, mean absolute error | Fill in hidden patches and forecast |
| Uses | Weather | Weather | Weather, waves, cyclones, air pollution | Downscaling, parameterization, weather, precipitation |

## How the models are scored

The standard score is the root-mean-square error (RMSE) over the globe, weighted by the area of
each grid box, as a function of lead time. Two baselines need no model: **climatology** (the
long-term average for that date) and **persistence** (no change from the starting state).

![RMSE against lead time for 2022](images/scores.png)
*RMSE of 500 hPa height and 2 m temperature for forecasts through 2022, on a 1.5° grid. Our
calculation from the WeatherBench 2 archive.*

| RMSE of 500 hPa height (m) | 1 day | 3 days | 5 days | 7 days | 10 days |
|---|---|---|---|---|---|
| IFS HRES | 4 | 14 | 31 | 53 | 83 |
| Pangu-Weather | 4 | 14 | 30 | 51 | 80 |
| Aurora | 4 | 12 | 27 | 45 | 68 |
| WeatherNext 2, mean of 64 | 3 | 11 | 24 | 40 | 60 |
| Persistence | 62 | 98 | 107 | 111 | 114 |
| Climatology | 83 | 83 | 83 | 83 | 83 |

Every model beats persistence at all lead times. The physics model's error reaches that of
climatology at 10 days, which is the practical limit of a single forecast. Pangu-Weather, trained
through 2017, is about as good as the physics model in 2022. Aurora is better, and the mean of an
ensemble is better still.

Two details matter when you read a score like this.

- **Which analysis is the truth.** Each model is scored against the analysis it starts from: ERA5
  for Pangu-Weather, ECMWF's operational analysis for the others. Scoring the IFS against ERA5
  would count the difference between the two analyses as forecast error.
- **Which year.** 2022 is after the training data of Pangu-Weather and of Aurora. For the
  WeatherNext 2 forecasts in the archive, the training period is not documented, so they are shown
  as an illustration and not as a clean test.

## Smoothing and the loss function

Suppose two futures are possible from today's state: a storm that passes north of a city or
south of it. A network trained on the MSE is rewarded for forecasting the average of the two, a
weaker and broader storm in between. That forecast has a lower expected error than either sharp
alternative, and it is a state the atmosphere never visits. The longer the lead time, the wider
the range of possible futures and the smoother the forecast.

![Variance kept at small scales, and amplitude against lead time](images/blur.png)
*Left and center: variance of 10 m wind speed at each wavelength, relative to ERA5. Right:
amplitude of 500 hPa height anomalies relative to ERA5. Our calculation from WeatherBench 2.*

At wavelengths of 150 to 500 km, Pangu-Weather keeps 57% of
ERA5's wind variance one day ahead and 50% at five days. The
physics model has more small-scale variance than ERA5, because it runs at 9 km and ERA5 at 31 km.
Aurora, fine-tuned for long rollouts, loses amplitude at all scales by day 10
(75% of ERA5's at 500 hPa), about as much as the ensemble mean
(72%). So part of a low RMSE at long lead times is
smoothing, and RMSE alone cannot rank forecasts.

## Ensembles

The remedy is to forecast many possible futures instead of one. Weather centers have long run
**ensembles** of about 50 physics forecasts from slightly different starting states. Their
spread measures the uncertainty.

- **GenCast** (Price et al. 2024) is a diffusion model: each 12-hour step starts from random
  noise and is refined in 20 steps, given the two previous states. Different noise gives a
  different, equally sharp forecast. See the extra unit on
  [generative models](../AdvancedTopics/gansdiffusion.ipynb).
- **FGN**, released as WeatherNext 2 (Alet et al. 2025), gives the network a random 32-number
  input that changes its internal layers, so each member takes one pass. ECMWF's operational
  ensemble model, AIFS ENS, is trained in the same way.

These are trained on the **continuous ranked probability score (CRPS)**. For ensemble members
$X$ and $X'$ and truth $y$,

$$
\text{CRPS} = \mathbb{E}|X - y| - \tfrac{1}{2}\,\mathbb{E}|X - X'| .
$$

The first term rewards members that are close to the truth. The second rewards spread, so
collapsing every member onto the smooth average no longer gives the best score. For a single
forecast the second term is zero and the CRPS is the mean absolute error.

## A case study: the UK heat wave of 19 July 2022

On 19 July 2022 the United Kingdom recorded 40.3 °C at Coningsby, the first time it passed 40 °C.
The year is after the training data of Pangu-Weather and Aurora.

![2 m temperature at 12 UTC on 19 July 2022](images/heat_maps.png)
*ERA5, ECMWF's operational analysis, and forecasts started 3 and 7 days ahead. The dashed line is
35 °C. The box (50.5 to 54° N, 2.5° W to 1.8° E) is used for the numbers below.*

Three days ahead all three models have the pattern. The highest temperature in the box is
36.9 °C for the IFS, 37.9 for Aurora and 35.4 for Pangu-Weather, against
39.7 in ERA5. Seven days ahead the IFS still has 37.3 °C, while Aurora
has 33.5 and Pangu-Weather 31.6. The networks move toward a smoother, less extreme
forecast as the lead time grows. Note also that the two analyses disagree with each other by more
than a degree: the truth is itself uncertain.

![Highest temperature in the box against lead time](images/heat_lead.png)

An ensemble behaves differently. Seven days ahead, the 64 members of WeatherNext 2 range from
27.3 to 39.8 °C, and 40 of them pass 35 °C. Each
member is a sharp forecast, and together they say that an extreme is possible and that it is not
certain.

![The 64 members of WeatherNext 2](images/heat_ens.png)

One event says nothing about average skill. Systematic studies agree with it, though:

- For record-breaking heat, cold and wind in 2018 and 2020, the IFS beat GraphCast, Pangu-Weather
  and FuXi. The networks forecast records too rarely and too weakly, more so for larger records
  (Zhang et al. 2026).
- FourCastNet retrained without any Category 3 to 5 tropical cyclones could not forecast a
  Category 5 storm (Sun et al. 2025).
- Tropical cyclone **tracks**, which depend on the large-scale flow, are a strength: Aurora's
  tracks beat the official forecasts of several centers for 2022 and 2023.

A network interpolates among the states it has seen, and a record is by definition outside them.

## Atmospheric chemistry

Machine learning has entered atmospheric chemistry modeling in three ways, which differ in how
much of the model is replaced.

![Three approaches to ML in atmospheric chemistry](images/chem_modes.png)

**A. Replace the chemistry solver.** A chemical transport model spends 50 to 90% of its time
solving the stiff equations of gas-phase chemistry in every grid box. Keller and Evans (2019)
replaced that solver in GEOS-Chem with random forests, and Kelp et al. (2022) ran a neural
network solver stably for a year, about five times faster than the standard one. The model keeps
its transport, emissions and mass balance. The difficulty is the same as in any rollout: the
learned step is applied to its own output, and small errors grow.

**B. Learn the whole forecast step.** Aurora's air pollution model is Aurora fine-tuned on the
analyses of the Copernicus Atmosphere Monitoring Service (CAMS), the IFS with chemistry and
aerosols added. It forecasts CO, NO, NO₂, SO₂, ozone and particulate matter at 0.4° for 5 days,
and matches or beats CAMS's own forecasts on 74% of targets at a small fraction of the cost.
Chemistry is harder than weather: concentrations span orders of magnitude, sources are local and
human-made, and only about five years of analyses exist. The pretrained model already
represented the winds that move the pollution, which is the case for a foundation model. ECMWF's
experimental AIFS-COMPO (Harder et al. 2026) follows the same recipe.

**C. Fine-tune on a chemistry model.** Two 2026 preprints fine-tune Aurora on the output of a
chemistry model. Weber and Kelp (2026) emulate the UKCA chemistry-climate model: 23 of 27 fields
with R² above 0.85, about 100 times faster, stable for 50 simulated years. Kim et al. (2026)
emulate GEOS-Chem together with the weather, to study the hydroxyl radical (OH), and run a year
in 12 minutes on one GPU. These are fast copies of one model, biases included, for the many runs
that are otherwise unaffordable. See the [emulation notes](../Emulation/emulation.md).

The limits so far are specific to chemistry:

- Aurora's air pollution model can produce combinations of species that the chemistry does not
  allow, and wildfire plumes fade toward background values (Hu et al. 2026).
- Nothing enforces conservation of mass.
- Models trained on analyses with fixed emission maps have no input for a change in emissions, so
  they cannot answer the policy question of what happens if emissions are cut.
- Most evaluation is against the analysis the model was trained on, not against monitors.

## Climate emulators

Climate changes the problem. A 100-year simulation is about 146,000 six-hour steps, a projection
for 2100 cannot be tested against observations, and a warmer climate is outside the training
data. The requirements become stability over centuries, conservation of mass and energy, and the
right response to forcing.

- **NeuralGCM** (Kochkov et al. 2024) keeps a physics solver for the large-scale flow and learns
  the rest, trained end to end.
- **ACE2** (Watt-Meyer et al. 2025) is fully learned at 1°, conserves dry air mass and moisture by
  construction, and simulates about 1,500 years per day on one GPU.
- **SamudrACE** (Duncan et al. 2026) couples ACE2 to a learned ocean and sea ice.

These are emulators of existing models or of the observed record. Their value today is speed.
Whether they can be trusted for a climate warmer than any in their training data is an open
question.

## What is operational

As of December 2026, ECMWF runs AIFS Single and the 51-member AIFS ENS operationally (since
February and July 2025). NOAA's AIGFS and AIGEFS (December 2025) and Canada's GEML (May 2026) are
built on GraphCast. All of them run next to the physics models, which still produce the analysis.
Models that go from raw observations to a forecast with no analysis, such as Aardvark Weather
(Allen et al. 2025), are an active research area.

## Limits to keep in mind

1. **The target is a reanalysis.** The models learn a physics model's estimate of the atmosphere
   and start from a physics model's analysis.
2. **A mean-error loss smooths.** Single forecasts lose small scales and extremes with lead time.
3. **They interpolate.** Records, unseen storm intensities and a warmer climate are outside the
   training data.
4. **Nothing enforces physics** unless it is built in.
5. **Few variables.** Most models output about ten fields, and rainfall is weak.
6. **Scores depend on choices:** the analysis used as truth, the resolution, the years, and
   whether smoothness is rewarded.

The same checklist applies to any model you train: the target, the loss, the test cases and the
baseline.

## Using a pretrained model

Training these models takes weeks on many GPUs. Running them takes minutes, and the weights of
most are public. Pangu-Weather's are a single 1.1 GB file that runs on a laptop CPU in about
30 seconds per forecast day. The
[tutorial](../../tutorials/week14-foundation-models-tutorial.ipynb) does that, and then scores
Pangu-Weather, Aurora and the IFS on a year of forecasts.

## References

- Alet, F., et al. (2025). Skillful joint probabilistic weather forecasting from marginals. arXiv:2506.10772.
- Allen, A., Markou, S., et al. (2025). End-to-end data-driven weather prediction. *Nature* 641. <https://doi.org/10.1038/s41586-025-08897-0>
- Bi, K., et al. (2023). Accurate medium-range global weather forecasting with 3D neural networks. *Nature* 619, 533–538. <https://doi.org/10.1038/s41586-023-06185-3>
- Bodnar, C., et al. (2025). A foundation model for the Earth system. *Nature* 641. <https://doi.org/10.1038/s41586-025-09005-y>
- Bommasani, R., et al. (2021). On the opportunities and risks of foundation models. arXiv:2108.07258.
- Duncan, J., et al. (2026). SamudrACE. arXiv:2509.12490.
- Harder, Flemming, Alexe, Mertes, Raoult and Chantry (2026). AIFS-COMPO. arXiv:2604.03300.
- Gupta, A., et al. (2025). Finetuning AI foundation models to develop subgrid-scale parameterizations: a case study on atmospheric gravity waves. arXiv:2509.03816.
- Hersbach, H., et al. (2020). The ERA5 global reanalysis. *Q. J. R. Meteorol. Soc.* 146, 1999–2049. <https://doi.org/10.1002/qj.3803>
- Hu, Higuera-Mendieta, Sturm and Kelp (2026). Toward mechanistic interpretability of an AI foundation model fine-tuned for atmospheric chemistry. arXiv:2607.20778.
- Keller, C. A., and Evans, M. J. (2019). Application of random forest regression to the calculation of gas-phase chemistry within the GEOS-Chem chemistry model v10. *Geosci. Model Dev.* 12, 1209–1225. <https://doi.org/10.5194/gmd-12-1209-2019>
- Kelp, M. M., et al. (2022). An online-learned neural network chemical solver for stable long-term global simulations of atmospheric chemistry. *J. Adv. Model. Earth Syst.* 14, e2021MS002926.
- Kim, Mei, Ivatt, Murray and Turner (2026). Enabling joint chemical and meteorological data assimilation with an atmospheric foundation model. arXiv:2611.24020.
- Kochkov, D., et al. (2024). Neural general circulation models for weather and climate. *Nature* 632. <https://doi.org/10.1038/s41586-024-07744-y>
- Lam, R., et al. (2023). Learning skillful medium-range global weather forecasting. *Science* 382, 1416–1421. <https://doi.org/10.1126/science.adi2336>
- Pfreundschuh, S., et al. (2026). Prithvi-Precip: integrating satellite observations into an atmospheric AI foundation model for precipitation forecasting. arXiv:2608.03959.
- Liu, Z., et al. (2021). Swin transformer: hierarchical vision transformer using shifted windows. *ICCV 2021*.
- Lorenz, E. N. (1963). Deterministic nonperiodic flow. *J. Atmos. Sci.* 20, 130–141.
- Lorenz, E. N. (1969). The predictability of a flow which possesses many scales of motion. *Tellus* 21, 289–307.
- Price, I., et al. (2024). Probabilistic weather forecasting with machine learning. *Nature* 637. <https://doi.org/10.1038/s41586-024-08252-9>
- Rasp, S., et al. (2024). WeatherBench 2: a benchmark for the next generation of data-driven global weather models. *J. Adv. Model. Earth Syst.* 16, e2023MS004019.
- Schmude, J., et al. (2024). Prithvi WxC: foundation model for weather and climate. arXiv:2409.13598.
- Sun, Y. Q., et al. (2025). Can AI weather models predict out-of-distribution gray swan tropical cyclones? *Proc. Natl. Acad. Sci.* <https://doi.org/10.1073/pnas.2420914122>
- Vaswani, A., et al. (2017). Attention is all you need. *NeurIPS 2017*.
- Vonich, P. T., and Hakim, G. J. (2025). Testing the limit of atmospheric predictability with a machine learning weather model. arXiv:2504.20238.
- Watt-Meyer, O., et al. (2025). ACE2. *npj Clim. Atmos. Sci.* 8, 205. arXiv:2411.11268.
- Weber and Kelp (2026). Atmospheric chemistry-climate modeling with an AI foundation model. arXiv:2610.22555.
- Zhang, F., et al. (2019). What is the predictability limit of midlatitude weather? *J. Atmos. Sci.* 76, 1077–1091. <https://doi.org/10.1175/JAS-D-18-0269.1>
- Zhang, Fischer, Zscheischler and Engelke (2026). Physics-based models outperform AI weather forecasts of record-breaking extremes. *Science Advances*. <https://doi.org/10.1126/sciadv.aec1433>

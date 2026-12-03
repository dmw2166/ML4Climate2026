# AI and Climate: Impacts and Ethics

So far this course has asked how to build a model and how to tell whether it works. This
week asks two different questions. What does artificial intelligence (AI) cost the climate,
and the communities that live next to its infrastructure? And what responsibilities come
with building machine learning (ML) models that people will act on?

There is little code this week. Most of the class is discussion, and it centers on one
paper, the main reading below.

## Main reading

Guidi, G., Dominici, F., Squartini, T., Sprinkle, C., Gilmour, J., Butler, K., Bell, E.,
Delaney, S., and Bargagli-Stoffi, F. J. (2026). Assessing the carbon emissions and energy
consumption of US hyperscale data centres. *Nature Sustainability*.
<https://doi.org/10.1038/s41893-026-01985-7>

If the link asks you to sign in, go through the Columbia University Libraries. The authors'
code and their state-level results are public on
[GitHub](https://github.com/gianguidi/hyperscale-emissions).

The New York Times covered the study the day it came out, 16 November 2026, in an
[interactive article](https://www.nytimes.com/interactive/2026/11/16/climate/ai-data-center-pollution-carbon-emissions.html?unlocked_article_code=1.VFE.OajS.CrRvS1QcNdK1).
The link is a shared one, so it should open without a subscription.

Hyperscale data centers are the largest class of data centers, run by the big cloud and AI
companies or leased to them. The ones in this study average about 40 megawatts (MW) of power
capacity each. Peer-reviewed estimates of their emissions are few, and the main earlier one
used data from 2018. This paper, led by biostatisticians and environmental health researchers at
the Harvard T.H. Chan School of Public Health, makes a new estimate for May 2024 to April
2025.

### What the authors did

1. **Find the data centers.** They started from a list of 675 US hyperscale data centers
   from a commercial data center information provider. They kept the 403 whose location, building
   footprint, and operating status they could check, by matching addresses to
   OpenStreetMap building outlines and by looking at satellite and aerial images of each
   site by hand.
2. **Estimate each center's electricity use.** Electricity in a year is the center's power
   capacity × 8,760 hours × *u*. Here *u* is the average fraction of its capacity that a
   center actually draws. Nobody measures *u* across the fleet, so the authors report four
   scenarios, from *u* = 0.48 to 0.70, with 0.58 as the central one.
3. **Match each center to power plants.** Each center sits inside a balancing authority, the
   grid operator that matches supply and demand in its region. The authors split each
   center's electricity among all the power plants in its balancing authority, in proportion
   to how much each plant generated in a year. Plant data come from the Environmental
   Protection Agency's eGRID database for 2023 (8,802 plants in 23 balancing authorities).
4. **Add up the CO₂.** Each plant's share of the electricity times that plant's emissions
   per kilowatt-hour gives the carbon dioxide (CO₂) attributed to the data centers.

You can check the headline number yourself: 403 centers × 39.9 MW on average × 8,760 hours ×
0.58 ≈ 82 terawatt-hours (TWh), the paper's central estimate.

### Where machine learning comes in

Six of the 403 centers had no reported power capacity. To fill them in, the authors trained a
gradient-boosted regression tree (Week 5) that predicts capacity from building floor area,
climate category, and balancing authority. They validated it two ways, the point of Week 6:

| How the test set was chosen | R² |
| --- | --- |
| A random 85/15 split | 0.81 |
| Hold out one balancing authority at a time | 0.67 |
| Hold out one state at a time | 0.61 |
| Hold out one climate category at a time | 0.28 |

A random split puts facilities from the same region in both training and test sets. Holding
out a whole region tests the model on a place it has never seen, and the score drops. The
authors treat the climate result as the strictest test and use the model only to fill the
six missing values, not as a general predictor of data center capacity.

### What they found

- The 403 centers used 68 to 99 TWh of electricity in the year, depending on the scenario,
  or 1.5 to 2.2% of all US electricity use. The central estimate is 82 TWh, about 1.8%.
  Indiana, Michigan, and Tennessee each use about 100 TWh a year.
- That electricity is attributed 21 to 31 million metric tons (Mt) of CO₂, with 25.7 Mt in
  the central scenario. This is two to three times an earlier estimate of 10.5 Mt of
  greenhouse gases for 2018.
- About 54% of the electricity came from fossil fuels (38% natural gas and 15% coal), 21%
  from nuclear, and 25% from renewables.
- Weighted by data center use, the grid emitted about 314 grams of CO₂ per kilowatt-hour,
  slightly cleaner than the US average of 348. But about 23% of the electricity use is in
  regions dirtier than average.
- Location matters most. Multiply electricity by carbon intensity to get CO₂:

| State | Data centers | Electricity (TWh) | Grid carbon intensity (g CO₂ per kWh) | CO₂ (Mt) |
| --- | --- | --- | --- | --- |
| Virginia | 142 | 21.4 | 325 | 7.0 |
| Oregon | 56 | 11.1 | 119 | 1.3 |
| Ohio | 38 | 8.8 | 325 | 2.9 |
| Iowa | 26 | 7.2 | 445 | 3.2 |
| Wyoming | 2 | 1.2 | 848 | 1.0 |

### What the paper cannot tell us

The authors list these limitations themselves.

- **AI or not.** Companies do not disclose what runs inside each building, so the study
  cannot separate AI from other computing.
- **Coverage.** The totals are for the 403 validated centers, not all US hyperscale data
  centers. The 272 records the authors could not validate are left out, and so is
  everything built after April 2025.
- **The load coefficient.** *u* is a scenario, not a measurement, and could push the totals
  either up or down.
- **Averages, not actual plants.** The method uses each region's annual average mix of power
  plants. It does not follow which plant serves a center hour by hour, and cooling loads
  peak on hot afternoons, when the mix can differ. It may also miss power generated on site:
  dedicated gas or backup generators that are not in EPA's plant data would make the
  estimates too low.
- **Average versus marginal.** Deciding where to build a new center calls for the emissions
  of the plants that would respond to the new demand, which can differ from the average.
- **Company accounting.** Renewable energy contracts and certificates that companies buy to
  report lower emissions are outside the scope.
- **Restricted data.** The facility list is commercial and cannot be released. One author
  works for the company that supplied it, which the paper discloses.

### Questions on the main reading

1. **Finding the data centers.** The authors checked each site by hand in satellite and
   aerial imagery, looking for large uniform buildings, cooling equipment, and electrical
   substations. They say this step is not fully automated. How would you automate it with a
   convolutional network from Week 11? What would it get wrong, and how would you validate
   it?
2. **The dropped facilities.** The authors kept only the 403 of 675 listed facilities they
   could validate. Does that make the totals too low, too high, or uncertain in an unknown
   direction? Would you have made the same choice?
3. **Random versus grouped validation.** The capacity model scores R² = 0.81 on a random
   split and 0.28 when a whole climate category is held out. Why the gap? Which number tells
   you how the model would do on a new data center in a new region?
4. **The unmeasured coefficient.** Every electricity and CO₂ number in the paper scales with
   *u*, which nobody outside the companies can measure. Should companies have to report
   their electricity use? Who would you want to see it?
5. **Siting.** Oregon used about half as much electricity for these centers as Virginia but
   was attributed less than a fifth of the CO₂. Should grid carbon intensity decide where new
   data centers go? Why do the authors say that decision needs marginal rather than average
   emissions? The [carbon-cost notebook](../../tutorials/week14-carbon-cost-tutorial.ipynb)
   makes the same point for countries.
6. **Which emissions count.** The paper counts the grid's average mix and leaves out the
   renewable energy contracts that companies use to report lower emissions, sometimes zero.
   This is called market-based accounting. Which number would you put in a paper? Which
   would you write into a law?
7. **AI or not.** The study cannot separate AI from other computing in the same buildings.
   Does that weaken what it says about AI? Does it matter for policy?
8. **Trusting restricted data.** The facility list cannot be released, but the code and the
   state-level totals are public. Is that enough for you to trust the result? What would you
   want to see?
9. **Health.** The lead authors work in environmental health, but the paper stops at
   electricity and CO₂. What would you add to estimate the effects on health? Think about
   the nitrogen oxides and fine particles from the power plants, and where the wind carries
   them.

## Other suggested reading

1. International Energy Agency (2026). *Key Questions on Energy and AI*. World Energy Outlook
   Special Report, executive summary.
   <https://www.iea.org/reports/key-questions-on-energy-and-ai/executive-summary>.
   The most recent global numbers. Data center electricity use grew 17% in 2025, to about
   485 TWh, and use by data centers built for AI grew 50%. The IEA projects about 950 TWh by
   2030, around 3% of the world's electricity. The energy used per AI task is falling fast,
   but new uses such as video generation and AI agents can take hundreds or thousands of
   times more energy per request than a simple text query.
2. Alpine, W., Geldner, N., Alpine, H., and Chepeliev, M. G. (2026). AI-driven productivity
   gains enable more CO₂ emissions than they avoid in a global energy–economy model. *npj
   Climate Action*, 5, 71. <https://doi.org/10.1038/s44168-026-00411-0>. Open access.
   AI makes both fossil fuel and renewable energy production more productive. In a global
   economic model, the authors find that when both adopt AI at the same rate, net CO₂ emissions rise by
   0.47 to 1.8 gigatonnes a year, 1.2 to 4.8% of 2024 energy-related emissions. For AI to
   cut emissions on balance, its gains for renewables would have to be 4 to 5 times its
   gains for fossil fuels. The authors say the results show the direction and rough size of
   the effect, not a forecast. Two of the authors work for the Enabled Emissions Campaign, a
   group that works on AI's role in fossil fuel production. Read it critically.
3. Gupta et al. (2026). MAUSAM: an observations-focused assessment of global AI weather
   prediction models during the South Asian monsoon. *Journal of Advances in Modeling Earth
   Systems*. <https://doi.org/10.1029/2025MS005568>.
   Most AI weather models are scored against ERA5, the reanalysis they were trained on. This
   paper scores seven of them against rain gauges and weather stations over South Asia
   instead. The models show real skill but miss finer-scale features and underpredict
   extreme rain.

## Background: three ways AI affects the climate

Kaack et al. (2022) sort the effects of ML on emissions into three groups.

**Computing.** The electricity, water, and hardware used to train and run models. The
International Energy Agency (IEA) estimates that data centers used about 485 TWh of
electricity in 2025 and projects about 950 TWh by 2030, with AI the fastest-growing part
(IEA 2026). In the United States, a Lawrence Berkeley National Laboratory report put all
data centers at 176 TWh in 2023, 4.4% of electricity use, and projected 6.7 to 12% by 2028
(Shehabi et al. 2024). The main reading measures this group for the largest US data
centers. When the electricity comes from burning gas or coal, part of the cost is local:
nitrogen oxides and fine particles in the air near the power source, on top of the CO₂ added
to the global atmosphere. Slow grid connections are pushing US developers to build gas
generators on site, and the IEA expects 15 to 27 gigawatts of on-site gas to power data
centers by 2030, mostly in the United States.

**Applications.** What the models are used for. The methods in this course can cut
emissions, for example by forecasting solar and wind output so that a grid can use more of
it. The same methods can raise emissions, for example by finding and producing oil and gas
more cheaply. Alpine et al. (2026) estimate that the second effect is larger than the first.

**System-level effects.** How AI changes behavior and demand once it is everywhere. When
each query gets cheaper, people make more queries, and total use can grow even as each query
becomes more efficient. This is the rebound effect, also called Jevons' paradox (Luccioni et
al. 2025).

A fourth topic is closer to our own work: the ethics of building ML models for climate and
environmental science. Who collected the training data, and where? Where will the model be
wrong, and who will that affect? Would anyone notice?

## A case to discuss: gas turbines on the Tennessee–Mississippi line

In 2024 Elon Musk's AI company, xAI, built Colossus, a large AI data center in South
Memphis, Tennessee, and powered it with natural gas turbines on site. Residents and the
Southern Environmental Law Center said the turbines ran without the required air permits
([Inside Climate News, 17 July 2025](https://insideclimatenews.org/news/17072025/elon-musk-xai-data-center-gas-turbines-memphis/)).
For its second data center, Colossus 2, the company set up a fleet of gas turbines just
across the state line in Southaven, Mississippi. They began running in late 2025, and
Mississippi permitted 41 of them in March 2026. Two 2026 studies measured the pollution from
space. Both are preprints, not yet peer reviewed.

- Gauld, K. D., Varon, D. J., Balasus, N., and Cusworth, D. H. (2026). Quantifying AI data
  center nitrogen oxide (NOx) emissions from space. arXiv:2608.22153.
  <https://arxiv.org/abs/2608.22153>.
  The authors used nitrogen dioxide (NO₂) observed by TEMPO, a NASA instrument that scans
  North America every daylight hour from geostationary orbit. They calibrated their method
  against the continuous emissions monitors at US power plants. They estimate that the
  turbines emitted 870 ± 165 kg of NOx per hour after February 2026, about 19 times the
  roughly 47 kg per hour expected under the permit. Emissions at the permitted level would
  have been too small for the satellite to detect.
- Qiang, W. W., Huang, B., Liu, X., and Lee, H. F. (2026). Temporary gas turbines powering a
  US AI data center created a cross-state air pollution hotspot. arXiv:2611.06115.
  <https://arxiv.org/abs/2611.06115>.
  Using two satellites, the authors find that NO₂ columns over the area rose by about half
  as the turbine fleet grew, the most unusual increase among 656 US urban locations since
  2020. About 116,000 people live in the hotspot, mostly Black, and two-thirds of them live
  in Tennessee, not Mississippi. The hotspot has no regulatory NO₂ monitor. The authors
  estimate about four premature deaths a year, valued at $49 million, more than 80% of it
  outside Mississippi, and nearly all of it from turbines without selective catalytic
  reduction, the standard control for NOx.

Questions for this case:

1. The main reading assigns each data center the average emissions of its regional grid,
   and warns that dedicated generators missing from EPA's plant data would make its
   estimates too low. Would these turbines be counted?
2. Mississippi permitted the turbines, but most of the people breathing the pollution live
   in Tennessee. Who should regulate them?
3. A satellite caught what no ground monitor did. What does that say about where monitors
   are placed? Should satellite estimates be used to enforce permits, and how certain would
   they need to be?

## Wider discussion questions

1. The IEA (2026) finds that the energy used per AI task has been falling by at least a
   factor of ten a year, and Google reports that its median Gemini text prompt used 0.24
   watt-hours in May 2025 (Elsworth et al. 2025). Yet data center electricity use grew 17%
   in 2025 and is projected to double by 2030. How can both be true? Which number should a
   policymaker look at, and which should you look at when you decide whether to use an AI
   tool?
2. AI weather models are trained on ERA5, the fifth reanalysis from the European Centre for
   Medium-Range Weather Forecasts. A reanalysis blends observations with a weather model,
   and where observations are sparse, much of it comes from the model. What can a single
   global skill score hide? Gupta et al. (2026) checked seven models against rain gauges
   instead. How would you check a model for a region you care about?
3. The convolutional networks that find methane plumes in satellite images (Week 11) can
   also help find oil and gas, and Alpine et al. (2026) estimate that AI's help to fossil
   fuel producers outweighs its help to renewables. Is a climate scientist responsible for
   how others use their methods? Does it matter whether the code is open?
4. Messeri and Crockett (2024) warn that AI tools can give scientists an "illusion of
   understanding". Hao et al. (2026) find that scientists who use AI publish more and are
   cited more, but that AI narrows the range of topics science studies. Where in your final
   project could either happen? What check would catch it?
5. Of the three groups above, computing, applications, and system-level effects, which do
   you think matters most for the climate? What evidence would change your mind?

## Further reading

### Energy, water, and air

- Shehabi, A., et al. (2024). *2024 United States Data Center Energy Usage Report*. Lawrence
  Berkeley National Laboratory, LBNL-2001637.
  <https://eta-publications.lbl.gov/publications/2024-lbnl-data-center-energy-usage-report>
- Siddik, M. A. B., Shehabi, A., and Marston, L. (2021). The environmental footprint of data
  centers in the United States. *Environmental Research Letters*, 16, 064017. The 2018
  estimate that the main reading updates.
- Xiao, T., Fuso Nerini, F., Matthews, H. D., Tavoni, M., and You, F. (2025). Environmental
  impact and net-zero pathways for sustainable artificial intelligence servers in the USA.
  *Nature Sustainability*, 8, 1541. Projections for AI servers specifically.
- de Vries-Gao, A. (2026). The carbon and water footprints of data centers and what this
  could mean for artificial intelligence. *Patterns*, 7(1).
  <https://www.ncbi.nlm.nih.gov/pmc/articles/PMC12827721/>. Estimates that AI systems
  emitted 32.6 to 79.7 million metric tons of CO₂ worldwide in 2025, argues that their
  water use is underestimated, and calls for data center operators to report energy,
  carbon, and water, with AI separated from other uses.
- Aczel, M., Chamanara, S., Matin, M., Farsi, A., Marwala, T., and Madani, K. (2026).
  *Environmental Cost of AI's Energy Use: Carbon, Water and Land Footprints*. United Nations
  University Institute for Water, Environment and Health.
  <https://doi.org/10.53328/INR26RMA002>. Adds water and land to carbon, and makes the point
  that low-carbon electricity is not automatically low-water or low-land.
- Elsworth, C., et al. (2025). Measuring the environmental impact of delivering AI at Google
  scale. arXiv:2508.15734. <https://arxiv.org/abs/2508.15734>. Google's own measurement of
  energy, carbon, and water per prompt. It has not been independently verified.
- Li, P., Yang, J., Islam, M. A., and Ren, S. (2025). Making AI less "thirsty": uncovering
  and addressing the secret water footprint of AI models. *Communications of the ACM*,
  68(7), 54–61. Preprint: <https://arxiv.org/abs/2304.03271>
- Han, Y., Wu, Z., Li, P., Wierman, A., and Ren, S. (2026). Health-informed computing:
  estimating and addressing the public health impact of data centers. Accepted by
  *Communications of the ACM*. Preprint: <https://arxiv.org/abs/2412.06288>. Models the air
  pollution from data centers and the power plants and backup generators that serve them,
  and projects more than $20 billion a year in US public health costs by 2028. In the most
  affected counties, the cost per household can reach about seven times the national
  average.

### Efficiency and rebound

- Luccioni, A. S., Strubell, E., and Crawford, K. (2025). From efficiency gains to rebound
  effects: the problem of Jevons' paradox in AI's polarized environmental debate.
  *Proceedings of the 2025 ACM Conference on Fairness, Accountability, and Transparency
  (FAccT '25)*. Preprint: <https://arxiv.org/abs/2501.16548>

### Bias and data gaps in Earth science

- McGovern, A., Bostrom, A., McGraw, M., Chase, R. J., Gagne, D. J., Ebert-Uphoff, I.,
  Musgrave, K. D., and Schumacher, A. (2024). Identifying and categorizing bias in AI/ML for
  Earth sciences. *Bulletin of the American Meteorological Society*, 105(3), E567–E583.
  <https://doi.org/10.1175/BAMS-D-23-0196.1>
- Mozaffari, A., et al. (2026). The rise of AI in weather and climate information and its
  impact on global inequality. arXiv:2603.05710. <https://arxiv.org/abs/2603.05710>. A
  preprint, not yet peer reviewed.

### Trust, understanding, and documentation

- Hao, Q., Xu, F., Li, Y., and Evans, J. (2026). Artificial intelligence tools expand
  scientists' impact but contract science's focus. *Nature*, 649, 1237. Preprint:
  <https://arxiv.org/abs/2412.07727>. Across 41.3 million papers in the natural sciences,
  scientists who used AI published about 3 times as many papers and received about 5 times
  as many citations. But AI use narrowed the range of topics studied by 4.6% and reduced
  engagement between scientists by 22%.
- Messeri, L., and Crockett, M. J. (2024). Artificial intelligence and illusions of
  understanding in scientific research. *Nature*, 627, 49–58.
  <https://doi.org/10.1038/s41586-024-07146-0>
- Mitchell, M., et al. (2019). Model cards for model reporting. *Proceedings of the
  Conference on Fairness, Accountability, and Transparency*, 220–229.
  <https://doi.org/10.1145/3287560.3287596>
- Gebru, T., et al. (2021). Datasheets for datasets. *Communications of the ACM*, 64(12),
  86–92. <https://doi.org/10.1145/3458723>

### The wider view

- Kaack, L. H., Donti, P. L., Strubell, E., Kamiya, G., Creutzig, F., and Rolnick, D.
  (2022). Aligning artificial intelligence with climate change mitigation. *Nature Climate
  Change*, 12, 518–527. <https://doi.org/10.1038/s41558-022-01377-7>. The three-group
  framework used in the background section.
- Rolnick, D., et al. (2022). Tackling climate change with machine learning. *ACM Computing
  Surveys*, 55(2), 1–96. <https://doi.org/10.1145/3485128>

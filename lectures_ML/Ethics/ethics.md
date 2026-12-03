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

1. Kaack, L. H., Donti, P. L., Strubell, E., Kamiya, G., Creutzig, F., and Rolnick, D.
   (2022). Aligning artificial intelligence with climate change mitigation. *Nature Climate
   Change*, 12, 518–527. <https://doi.org/10.1038/s41558-022-01377-7>.
   A framework for the different ways ML changes emissions, from the electricity it uses to
   what people and companies do with it.
2. McGovern, A., Ebert-Uphoff, I., Gagne, D. J., and Bostrom, A. (2022). Why we need to
   focus on developing ethical, responsible, and trustworthy artificial intelligence
   approaches for environmental science. *Environmental Data Science*, 1, e6.
   <https://doi.org/10.1017/eds.2022.5>.
   Written for environmental scientists by researchers who build ML models for weather and
   climate. It argues that data from instruments do not make a model free of bias. Open
   access.
3. International Energy Agency (2025). *Energy and AI*, executive summary.
   <https://www.iea.org/reports/energy-and-ai/executive-summary>.
   The reference numbers for how much electricity data centers use worldwide, and how fast
   that is growing.

## Background: three ways AI affects the climate

Kaack et al. (2022) sort the effects of ML on emissions into three groups.

**Computing.** The electricity, water, and hardware used to train and run models. The
International Energy Agency (IEA) estimates that data centers used about 415 TWh of
electricity in 2024, about 1.5% of the world total. In its base case that roughly doubles to
about 945 TWh by 2030, and AI is the largest driver of the growth. In the United States, a
Lawrence Berkeley National Laboratory report put all data centers at 176 TWh in 2023, 4.4%
of electricity use, and projected 6.7 to 12% by 2028 (Shehabi et al. 2024). When that
electricity comes from burning gas or coal, part of the cost is local: nitrogen oxides and
fine particles in the air near the power source, on top of the CO₂ added to the global
atmosphere. The main reading measures this group for the largest US data centers.

**Applications.** What the models are used for. The methods in this course can cut
emissions, for example by forecasting solar and wind output so that a grid can use more of
it. The same methods can raise emissions, for example by finding oil and gas faster, or by
targeting advertising that sells more goods.

**System-level effects.** How AI changes behavior and demand once it is everywhere. When
each query gets cheaper, people make more queries, and total use can grow even as each query
becomes more efficient. This is the rebound effect, also called Jevons' paradox (Luccioni et
al. 2025).

A fourth topic is closer to our own work: the ethics of building ML models for climate and
environmental science. Who collected the training data, and where? Where will the model be
wrong, and who will that affect? Would anyone notice?

## A case to discuss: a data center's power plant in Memphis

In 2024 the company xAI built Colossus, a large AI data center in South Memphis, Tennessee,
and powered it with natural gas turbines on site. Residents and the Southern Environmental
Law Center say the company ran at least 35 turbines without the required air permits, and
the Law Center estimated that the turbines could emit more than 2,000 tons of smog-forming
nitrogen oxides. The company and the Greater Memphis Chamber argued that the turbines were
legal and temporary, and county regulators permitted 15 of them in July 2025. Nitrogen
oxides are a precursor of ground-level ozone and of fine particles. Boxtown, the nearest
residential neighborhood, is majority Black and already hosts other industrial sources.

Read: Inside Climate News, 17 July 2025, "In South Memphis, Elon Musk's Colossus operated gas
turbines without appropriate permits, residents and activists claim."
<https://insideclimatenews.org/news/17072025/elon-musk-xai-data-center-gas-turbines-memphis/>

The main reading assigns each data center the average emissions of its regional grid, and
its limitations section warns that dedicated generators missing from EPA's plant data would
make its estimates too low. Would turbines like these be counted? Whose emissions are they:
the company's, the users', or the grid's?

## Wider discussion questions

1. Google reports that its median Gemini text prompt used 0.24 watt-hours of energy in May
   2025 (Elsworth et al. 2025). The IEA projects that data center electricity use will
   double by 2030. How can both be true? Which number should a policymaker look at, and
   which should you look at when you decide whether to use an AI tool?
2. AI weather models are trained on ERA5, the fifth reanalysis from the European Centre for
   Medium-Range Weather Forecasts. A reanalysis blends observations with a weather model,
   and where observations are sparse, much of it comes from the model. What can a single
   global skill score hide? How would you check a model for a region you care about?
3. The convolutional networks that find methane plumes in satellite images (Week 11) can
   also help find oil and gas. Is a climate scientist responsible for how others use their
   methods? Does it matter whether the code is open?
4. Messeri and Crockett (2024) warn that AI tools can give scientists an "illusion of
   understanding". Where in your final project could that happen? What check would catch
   it?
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
- de Vries, A. (2023). The growing energy footprint of artificial intelligence. *Joule*,
  7(10), 2191–2194. <https://doi.org/10.1016/j.joule.2023.09.004>
- Elsworth, C., et al. (2025). Measuring the environmental impact of delivering AI at Google
  scale. arXiv:2508.15734. <https://arxiv.org/abs/2508.15734>. Google's own measurement of
  energy, carbon, and water per prompt. It has not been independently verified.
- Li, P., Yang, J., Islam, M. A., and Ren, S. (2025). Making AI less "thirsty": uncovering
  and addressing the secret water footprint of AI models. *Communications of the ACM*,
  68(7), 54–61. Preprint: <https://arxiv.org/abs/2304.03271>
- Han, Y., Wu, Z., Li, P., Wierman, A., and Ren, S. (2024). The unpaid toll: quantifying the
  public health impact of AI. arXiv:2412.06288. <https://arxiv.org/abs/2412.06288>. Air
  pollution from the power plants and backup generators that serve data centers, and who
  breathes it. The reading closest to air quality research.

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

- Messeri, L., and Crockett, M. J. (2024). Artificial intelligence and illusions of
  understanding in scientific research. *Nature*, 627, 49–58.
  <https://doi.org/10.1038/s41586-024-07146-0>
- Mitchell, M., et al. (2019). Model cards for model reporting. *Proceedings of the
  Conference on Fairness, Accountability, and Transparency*, 220–229.
  <https://doi.org/10.1145/3287560.3287596>
- Gebru, T., et al. (2021). Datasheets for datasets. *Communications of the ACM*, 64(12),
  86–92. <https://doi.org/10.1145/3458723>

### The wider view

- Rolnick, D., et al. (2022). Tackling climate change with machine learning. *ACM Computing
  Surveys*, 55(2), 1–96. <https://doi.org/10.1145/3485128>

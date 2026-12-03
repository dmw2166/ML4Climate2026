# AI and Climate: Impacts and Ethics

So far this course has asked how to build a model and how to tell whether it works. This
week asks two different questions. What does artificial intelligence (AI) cost the climate,
and the communities that live next to its infrastructure? And what responsibilities come
with building machine learning (ML) models that people will act on?

There is little code this week. Most of the class is discussion, so do the required reading
before Monday.

## Plan for class

| Part | Length | What we do |
| --- | --- | --- |
| 1 | 45 min | Live coding: [the carbon cost of a model](../../tutorials/week14-carbon-cost-tutorial.ipynb). Arithmetic on real data, no model fitting |
| 2 | 60 min | Discussion of the readings and the case below, in small groups and then all together |
| 3 | 30 min | Drafting a model card for your final project |

## Required reading

1. Kaack, L. H., Donti, P. L., Strubell, E., Kamiya, G., Creutzig, F., and Rolnick, D.
   (2022). Aligning artificial intelligence with climate change mitigation. *Nature Climate
   Change*, 12, 518–527. <https://doi.org/10.1038/s41558-022-01377-7>.
   The framework for the week: the different ways ML changes emissions, from the
   electricity it uses to what people and companies do with it.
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

Kaack et al. (2022) sort the effects of ML on emissions into three groups. The same groups
organize this week.

**Computing.** The electricity, water, and hardware used to train and run models. The
International Energy Agency (IEA) estimates that data centers used about 415 terawatt-hours
(TWh) of electricity in 2024, about 1.5% of the world total. In its base case that roughly
doubles to about 945 TWh by 2030, and AI is the largest driver of the growth. In the United
States, a Lawrence Berkeley National Laboratory report put data centers at 4.4% of
electricity use in 2023 and projected 6.7 to 12% by 2028 (Shehabi et al. 2024). When that
electricity comes from burning gas or coal, part of the cost is local: nitrogen oxides and
fine particles in the air near the power source, on top of the carbon dioxide (CO₂) added to
the global atmosphere.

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

The emissions from this site would appear in no estimate of the carbon footprint of a
trained model. Whose emissions are they: the company's, the users', or the grid's?

## Discussion questions

1. Google reports that its median Gemini text prompt used 0.24 watt-hours of energy in May
   2025 (Elsworth et al. 2025). The IEA projects that data center electricity use will
   double by 2030. How can both be true? Which number should a policymaker look at, and
   which should you look at when you decide whether to use an AI tool?
2. The same training run emits more than ten times as much CO₂ on some grids as on others
   (see the notebook). Who should decide where a data center goes? Besides carbon, what
   should they weigh: local air quality, water, electricity prices for the neighbors?
3. Companies often report the emissions of their AI as zero because they buy renewable
   energy contracts that match their electricity use. This is called market-based
   accounting. Is it a fair way to count? What would you want reported instead?
4. A city trains a model to map fine particulate matter (PM2.5) from low-cost sensors.
   deSouza and Kinney (2021) found that such sensors in the United States sit mostly in
   wealthier, whiter, and more educated neighborhoods. Where will the model be most
   accurate, where least, and who lives there? What would you change?
5. AI weather models are trained on ERA5, the fifth reanalysis from the European Centre for
   Medium-Range Weather Forecasts. A reanalysis blends observations with a weather model,
   and where observations are sparse, much of it comes from the model. What can a single
   global skill score hide? How would you check a model for a region you care about?
6. The convolutional networks that find methane plumes in satellite images (Week 11) can
   also help find oil and gas. Is a climate scientist responsible for how others use their
   methods? Does it matter whether the code is open?
7. Messeri and Crockett (2024) warn that AI tools can give scientists an "illusion of
   understanding". Where in your final project could that happen? What check would catch
   it?
8. Of the three groups above, computing, applications, and system-level effects, which do
   you think matters most for the climate? What evidence would change your mind?

## In class: a model card for your final project

A model card (Mitchell et al. 2019) is a short document that goes with a trained model and
says what it is for, how it was tested, and where it fails. Draft one for your final project
model, about a page long, under these headings:

- **Intended use.** The question the model answers, and for whom.
- **Not intended for.** Uses someone might try that the model does not support, such as a
  different region, season, or climate.
- **Training data.** Where it comes from, what period it covers, and where it is thin or
  missing.
- **Evaluation.** Your validation scheme, your baseline, and both scores.
- **Where it fails.** The conditions under which its errors are largest.
- **If someone acted on it.** Who could be affected by a wrong prediction, and how.
- **Computing cost.** Roughly how long training took, and on what hardware.

Most of this belongs in the limitations section of your paper. See item 6 under "What your
analysis must include" on the [course home page](../../intro.md).

## Further reading

### Energy, water, and air

- Shehabi, A., et al. (2024). *2024 United States Data Center Energy Usage Report*. Lawrence
  Berkeley National Laboratory, LBNL-2001637.
  <https://eta-publications.lbl.gov/publications/2024-lbnl-data-center-energy-usage-report>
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
- deSouza, P., and Kinney, P. L. (2021). On the distribution of low-cost PM2.5 sensors in
  the US: demographic and air quality associations. *Journal of Exposure Science &
  Environmental Epidemiology*, 31(3), 514–524. <https://doi.org/10.1038/s41370-021-00328-2>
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
